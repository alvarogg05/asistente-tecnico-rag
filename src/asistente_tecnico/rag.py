"""Servicio RAG: recuperacion, expansion de contexto y generacion."""

from __future__ import annotations

import re
from typing import Any

import chromadb

from .config import Settings
from .llm import EmbeddingClient, GenerationClient, make_embedding_client, make_generation_client
from .prompts import SYSTEM_INSTRUCTIONS
from .schemas import AskResponse, DebugInfo, SourceInfo


Chunk = dict[str, Any]


class RagService:
    """Orquesta el pipeline de pregunta -> recuperacion -> prompt -> respuesta."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.init_error: str | None = None
        self.chroma_client: chromadb.ClientAPI | None = None
        self.collection: chromadb.Collection | None = None
        self._embedding_client: EmbeddingClient | None = None
        self._generation_client: GenerationClient | None = None
        self._load_collection()

    def _load_collection(self) -> None:
        try:
            self.chroma_client = chromadb.PersistentClient(path=str(self.settings.chroma_path))
            self.collection = self.chroma_client.get_collection(self.settings.collection_name)
        except Exception as exc:
            self.init_error = str(exc)
            self.collection = None

    @property
    def embedding_client(self) -> EmbeddingClient:
        if self._embedding_client is None:
            self._embedding_client = make_embedding_client(self.settings)
        return self._embedding_client

    @property
    def generation_client(self) -> GenerationClient:
        if self._generation_client is None:
            self._generation_client = make_generation_client(self.settings)
        return self._generation_client

    def health(self) -> dict[str, Any]:
        if self.collection is None:
            return {
                "status": "degraded",
                "reason": self.init_error or "Coleccion no encontrada",
            }
        try:
            return {
                "status": "ok",
                "chunks_indexed": self.collection.count(),
                "collection": self.settings.collection_name,
                "embedding_provider": self.settings.embedding_provider,
                "generation_provider": self.settings.generation_provider,
            }
        except Exception as exc:
            return {"status": "degraded", "reason": str(exc)}

    def list_sources(self) -> list[str]:
        collection = self._require_collection()
        result = collection.get(include=["metadatas"])
        return sorted({metadata.get("source_file", "?") for metadata in result["metadatas"]})

    def query_chunks(self, question: str, top_k: int, source_file: str | None = None) -> list[Chunk]:
        query_vector = self.embedding_client.embed([question])[0]
        return self._retrieve_chunks(query_vector, top_k, source_file)

    def ask(
        self,
        question: str,
        top_k: int,
        source_file: str | None = None,
        debug: bool = False,
    ) -> AskResponse:
        raw_chunks = self.query_chunks(question, top_k, source_file)
        if not raw_chunks:
            return AskResponse(answer="No consta en los documentos proporcionados.", sources=[])

        context_chunks = self._select_context_chunks(raw_chunks, question)
        context_chunks = self._expand_with_neighbors(context_chunks)
        prompt = self._build_prompt(question, context_chunks)
        answer = self.generation_client.generate(prompt)

        debug_info = None
        if debug:
            debug_info = DebugInfo(
                context_chunks_used=[
                    {
                        "chunk_id": chunk["id"],
                        "source_file": chunk["source_file"],
                        "pages": f"{chunk['page_start']}-{chunk['page_end']}",
                        "section": chunk["section_title"],
                        "distance": chunk.get("distance"),
                        "text_preview": chunk["text"][:200],
                    }
                    for chunk in context_chunks
                ],
                prompt_chars=len(prompt),
            )

        return AskResponse(
            answer=answer,
            sources=self._build_sources(context_chunks),
            debug=debug_info,
        )

    def _require_collection(self) -> chromadb.Collection:
        if self.collection is None:
            raise RuntimeError("Coleccion no disponible. Ejecuta primero la indexacion.")
        return self.collection

    def _retrieve_chunks(
        self,
        query_vector: list[float],
        top_k: int,
        source_filter: str | None = None,
    ) -> list[Chunk]:
        collection = self._require_collection()
        where = {"source_file": source_filter} if source_filter else None
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        chunks: list[Chunk] = []
        for chunk_id, document, metadata, distance in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append(
                {
                    "id": chunk_id,
                    "text": document,
                    "source_file": metadata.get("source_file", "?"),
                    "page_start": metadata.get("page_start", 0),
                    "page_end": metadata.get("page_end", 0),
                    "section_title": metadata.get("section_title", "NONE"),
                    "token_count": metadata.get("token_count", 0),
                    "distance": float(distance),
                }
            )

        chunks.sort(key=lambda chunk: chunk["distance"])
        return chunks

    def _select_context_chunks(self, chunks: list[Chunk], query: str) -> list[Chunk]:
        seen: set[str] = set()
        unique_chunks: list[Chunk] = []
        for chunk in chunks:
            if chunk["id"] in seen:
                continue
            seen.add(chunk["id"])
            unique_chunks.append(chunk)

        query_lower = query.lower()
        boost_keywords_query = (
            "talla",
            "tallas",
            "medida",
            "medidas",
            "dimension",
            "resistencia",
            "desgarro",
            "traccion",
            "grosor",
            "espesor",
            "alargamiento",
            "rotura",
        )
        boost_keywords_chunk = (
            "talla",
            "dimension principal",
            "resistencia",
            "desgarro",
            "traccion",
            "grosor",
            "espesor",
            "minimo",
            "maximo",
            "n/mm",
        )
        needs_boost = any(keyword in query_lower for keyword in boost_keywords_query)
        if not needs_boost:
            return unique_chunks[: self.settings.max_context_chunks]

        boosted: list[Chunk] = []
        rest: list[Chunk] = []
        for chunk in unique_chunks:
            section_lower = (chunk["section_title"] or "").lower()
            text_lower = chunk["text"][:800].lower()
            if any(keyword in section_lower or keyword in text_lower for keyword in boost_keywords_chunk):
                boosted.append(chunk)
            else:
                rest.append(chunk)
        return (boosted + rest)[: self.settings.max_context_chunks]

    def _expand_with_neighbors(self, selected: list[Chunk]) -> list[Chunk]:
        if not selected:
            return selected

        collection = self._require_collection()
        source_files = {chunk["source_file"] for chunk in selected}
        id_map: dict[str, dict[int, str]] = {}

        for source_file in source_files:
            result = collection.get(where={"source_file": source_file}, include=[])
            id_map[source_file] = {
                chunk_number: chunk_id
                for chunk_id in result["ids"]
                if (chunk_number := _parse_chunk_number(chunk_id)) is not None
            }

        already_have = {chunk["id"] for chunk in selected}
        neighbor_ids: list[str] = []
        for chunk in selected:
            chunk_number = _parse_chunk_number(chunk["id"])
            if chunk_number is None:
                continue

            candidates = id_map.get(chunk["source_file"], {})
            for delta in (-1, 1):
                neighbor_id = candidates.get(chunk_number + delta)
                if neighbor_id is not None and neighbor_id not in already_have:
                    neighbor_ids.append(neighbor_id)
                    already_have.add(neighbor_id)

        if not neighbor_ids:
            return selected

        result = collection.get(ids=neighbor_ids, include=["documents", "metadatas"])
        neighbors: list[Chunk] = []
        for chunk_id, document, metadata in zip(
            result["ids"],
            result["documents"],
            result["metadatas"],
        ):
            neighbors.append(
                {
                    "id": chunk_id,
                    "text": document,
                    "source_file": metadata.get("source_file", "?"),
                    "page_start": metadata.get("page_start", 0),
                    "page_end": metadata.get("page_end", 0),
                    "section_title": metadata.get("section_title", "NONE"),
                    "token_count": metadata.get("token_count", 0),
                    "distance": None,
                }
            )

        expanded = selected + neighbors
        expanded.sort(key=lambda chunk: (chunk["source_file"], _parse_chunk_number(chunk["id"]) or 0))
        return expanded[: self.settings.max_expanded_chunks]

    def _build_prompt(self, question: str, context_chunks: list[Chunk]) -> str:
        context_blocks: list[str] = []
        for chunk in context_chunks:
            section = chunk["section_title"] if chunk["section_title"] != "NONE" else "-"
            header = (
                f"--- SOURCE: {chunk['source_file']} "
                f"PAGES: {chunk['page_start']}-{chunk['page_end']} "
                f"SECTION: {section} ---"
            )
            text = chunk["text"]
            if len(text) > self.settings.max_chunk_chars:
                text = text[: self.settings.max_chunk_chars] + "\n[...truncado...]"
            context_blocks.append(f"{header}\n{text}")

        context = "\n\n".join(context_blocks)
        return (
            f"{SYSTEM_INSTRUCTIONS}\n"
            f"===== CONTEXTO =====\n"
            f"{context}\n"
            f"===== FIN CONTEXTO =====\n\n"
            f"Pregunta del usuario: {question}\n"
        )

    @staticmethod
    def _build_sources(context_chunks: list[Chunk]) -> list[SourceInfo]:
        sources: list[SourceInfo] = []
        seen: set[tuple[str, int, int]] = set()
        for chunk in context_chunks:
            key = (chunk["source_file"], chunk["page_start"], chunk["page_end"])
            if key in seen:
                continue
            seen.add(key)

            distance = chunk.get("distance")
            similarity = None if distance is None else round(1 / (1 + float(distance)), 4)
            sources.append(
                SourceInfo(
                    source_file=chunk["source_file"],
                    page_start=chunk["page_start"],
                    page_end=chunk["page_end"],
                    section_title=chunk["section_title"] if chunk["section_title"] != "NONE" else "-",
                    distance=None if distance is None else round(float(distance), 4),
                    similarity=similarity,
                )
            )
        return sources


def _parse_chunk_number(chunk_id: str) -> int | None:
    match = re.search(r"::c(\d+)$", chunk_id)
    return int(match.group(1)) if match else None
