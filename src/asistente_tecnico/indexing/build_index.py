"""Indexacion de chunks en Chroma con embeddings configurables."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import chromadb

from ..config import Settings, get_settings
from ..llm import ProviderConfigurationError, make_embedding_client


def load_chunks(chunks_file: Path) -> list[dict]:
    if not chunks_file.exists():
        raise FileNotFoundError(f"No se encontro {chunks_file}. Ejecuta primero el chunking.")

    chunks: list[dict] = []
    with chunks_file.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                chunks.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"Linea {line_number} invalida en {chunks_file}: {exc}")
    return chunks


def _upsert_batch(
    collection: chromadb.Collection,
    chunks: list[dict],
    vectors: list[list[float]],
    settings: Settings,
) -> int:
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []

    for chunk, vector in zip(chunks, vectors):
        ids.append(chunk["chunk_id"])
        documents.append(chunk["text"])
        metadatas.append(
            {
                "source_file": chunk["source_file"],
                "page_start": chunk["page_start"],
                "page_end": chunk["page_end"],
                "section_title": chunk.get("section_title") or "NONE",
                "token_count": chunk["token_count"],
                "embedding_provider": settings.embedding_provider,
                "embedding_model": settings.embedding_model,
            }
        )

    collection.upsert(ids=ids, documents=documents, embeddings=vectors, metadatas=metadatas)
    return len(ids)


def build_index(
    settings: Settings | None = None,
    chunks_file: Path | None = None,
    reset: bool = False,
) -> int:
    settings = settings or get_settings()
    chunks_file = chunks_file or settings.chunks_file
    chunks = load_chunks(chunks_file)
    if not chunks:
        raise ValueError(f"{chunks_file} esta vacio.")

    embedding_client = make_embedding_client(settings)
    chroma_client = chromadb.PersistentClient(path=str(settings.chroma_path))
    if reset:
        try:
            chroma_client.delete_collection(settings.collection_name)
        except Exception:
            pass

    collection = chroma_client.get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    total = len(chunks)
    indexed = 0
    for start in range(0, total, settings.index_batch_size):
        batch = chunks[start : start + settings.index_batch_size]
        texts = [chunk["text"] for chunk in batch]
        vectors = embedding_client.embed(texts)
        if len(vectors) != len(batch):
            raise RuntimeError(
                f"El proveedor devolvio {len(vectors)} embeddings para {len(batch)} textos."
            )

        indexed += _upsert_batch(collection, batch, vectors, settings)
        print(f"Indexados {indexed}/{total} chunks")

    print(
        "Indexacion completada: "
        f"{indexed} chunks en {settings.chroma_path} "
        f"({settings.collection_name}, {settings.embedding_provider}/{settings.embedding_model})"
    )
    return indexed


def main() -> None:
    parser = argparse.ArgumentParser(description="Indexa chunks en Chroma.")
    parser.add_argument("--chunks-file", type=Path, default=None)
    parser.add_argument("--reset", action="store_true", help="Recrea la coleccion antes de indexar.")
    args = parser.parse_args()

    try:
        build_index(chunks_file=args.chunks_file, reset=args.reset)
    except (FileNotFoundError, ValueError, RuntimeError, ProviderConfigurationError) as exc:
        print(exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
