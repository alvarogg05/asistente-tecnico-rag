"""Chunking semantico y por secciones para RAG."""

from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import groupby
from pathlib import Path

from ..config import Settings, get_settings


TOKEN_TARGET = 500
TOKEN_MAX = 700
TOKEN_OVERLAP = 75
MIN_CHUNK_TOKENS = 50

_encoder = None


def _get_encoder():
    """Carga tiktoken si esta disponible; si no, usa un fallback simple."""
    global _encoder
    if _encoder is not None:
        return _encoder
    try:
        import tiktoken

        _encoder = tiktoken.get_encoding("cl100k_base")
    except Exception:
        _encoder = None
    return _encoder


def count_tokens(text: str) -> int:
    encoder = _get_encoder()
    if encoder is not None:
        return len(encoder.encode(text))
    return max(1, len(text) // 4)


def load_pages(pages_file: Path) -> list[dict]:
    if not pages_file.exists():
        raise FileNotFoundError(f"No se encontro {pages_file}. Ejecuta primero la extraccion.")

    pages: list[dict] = []
    with pages_file.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                pages.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"Linea {line_number} invalida en {pages_file}: {exc}")
    return pages


_SECTION_KEYWORDS = re.compile(
    r"^(SECCION|CAPITULO|APARTADO|OBJETO|REQUISITOS|INDICE|ANEXO|APENDICE|"
    r"DISPOSICIONES|NORMATIVA|DEFINICION|CONDICIONES|DESCRIPCION|"
    r"ESPECIFICACIONES|GENERALIDADES|BIBLIOGRAFIA|ALCANCE)\b",
    re.IGNORECASE,
)
_NUMBERED_HEADING = re.compile(r"^[A-Z0-9]{1,3}(?:\.[A-Z0-9]{1,3})*\.?\s+\S")


def _strip_accents_for_detection(text: str) -> str:
    replacements = str.maketrans("ÁÉÍÓÚÜÑáéíóúüñ", "AEIOUUNaeiouun")
    return text.translate(replacements)


def _is_uppercase_heading(line: str) -> bool:
    stripped = line.strip()
    if not (10 <= len(stripped) <= 120):
        return False
    words = stripped.split()
    if len(words) < 2:
        return False
    letters = [char for char in stripped if char.isalpha()]
    if len(letters) < 4:
        return False
    upper_ratio = sum(1 for char in letters if char.isupper()) / len(letters)
    return upper_ratio >= 0.70


def detect_section_title(line: str) -> str | None:
    """Identifica titulos de seccion para conservar contexto documental."""
    stripped = line.strip()
    if not stripped or stripped.count(".") > 5:
        return None

    normalized = _strip_accents_for_detection(stripped)
    if _SECTION_KEYWORDS.match(normalized):
        return stripped
    if _NUMBERED_HEADING.match(stripped):
        return stripped
    if _is_uppercase_heading(stripped):
        return stripped
    return None


def _normalize_text(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


class _Section:
    """Agrupa texto consecutivo bajo un mismo titulo de seccion."""

    __slots__ = ("title", "text", "page_start", "page_end")

    def __init__(self, title: str | None, page: int) -> None:
        self.title = title
        self.text = ""
        self.page_start = page
        self.page_end = page

    def append(self, text: str, page: int) -> None:
        if self.text:
            self.text += "\n"
        self.text += text
        self.page_end = page


def split_pages_into_sections(pages: list[dict]) -> list[_Section]:
    sections: list[_Section] = []
    current: _Section | None = None

    for record in pages:
        page_num = record["page"]
        text = _normalize_text(record.get("text", ""))
        if not text:
            continue

        for line in text.splitlines():
            title = detect_section_title(line)
            if title is not None:
                if current is not None and current.text.strip():
                    sections.append(current)
                current = _Section(title, page_num)
                current.append(line, page_num)
                continue

            if current is None:
                current = _Section(None, page_num)
            current.append(line, page_num)

    if current is not None and current.text.strip():
        sections.append(current)

    return _merge_short_sections(sections)


def _merge_short_sections(sections: list[_Section]) -> list[_Section]:
    merged: list[_Section] = []
    for section in sections:
        section_tokens = count_tokens(section.text)
        if merged and section_tokens < MIN_CHUNK_TOKENS:
            merged[-1].text += "\n" + section.text
            merged[-1].page_end = section.page_end
        elif merged and count_tokens(merged[-1].text) < MIN_CHUNK_TOKENS:
            section.text = merged[-1].text + "\n" + section.text
            section.page_start = min(merged[-1].page_start, section.page_start)
            merged[-1] = section
        else:
            merged.append(section)
    return merged


def _split_with_langchain(text: str) -> list[str] | None:
    """Usa LangChain para dividir secciones largas con solapamiento controlado."""
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except Exception:
        return None

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=TOKEN_TARGET,
        chunk_overlap=TOKEN_OVERLAP,
        separators=["\n\n", "\n", ". ", "; ", ", ", " "],
    )
    chunks = [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]
    return chunks or None


def _find_split_point(text: str, max_chars: int) -> int:
    if len(text) <= max_chars:
        return len(text)

    window = text[:max_chars]
    for separator in ("\n\n", "\n", " "):
        position = window.rfind(separator)
        if position > max_chars // 3:
            return position + len(separator)
    return max_chars


def _split_locally(text: str, total_tokens: int) -> list[str]:
    chars_per_token = len(text) / max(1, total_tokens)
    target_chars = int(TOKEN_TARGET * chars_per_token)
    overlap_chars = int(TOKEN_OVERLAP * chars_per_token)

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = _find_split_point(text[start:], target_chars) + start
        chunk_text = text[start:end].strip()
        if not chunk_text:
            break

        while count_tokens(chunk_text) > TOKEN_MAX and end > start + 1:
            end = _find_split_point(text[start:], int((end - start) * 0.8)) + start
            chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append(chunk_text)

        if end >= len(text):
            break
        start = max(start + 1, end - overlap_chars)
    return chunks


def split_section_into_chunks(
    section: _Section,
    source_file: str,
    chunk_index_start: int,
) -> tuple[list[dict], int]:
    text = section.text.strip()
    if not text:
        return [], chunk_index_start

    total_tokens = count_tokens(text)
    if total_tokens <= TOKEN_MAX:
        return [
            _make_chunk(source_file, section.page_start, section.page_end, section.title, text, chunk_index_start)
        ], chunk_index_start + 1

    text_chunks = _split_with_langchain(text) or _split_locally(text, total_tokens)
    chunks: list[dict] = []
    index = chunk_index_start
    for chunk_text in text_chunks:
        chunks.append(
            _make_chunk(
                source_file=source_file,
                page_start=section.page_start,
                page_end=section.page_end,
                section_title=section.title,
                text=chunk_text,
                index=index,
            )
        )
        index += 1
    return chunks, index


def _make_chunk(
    source_file: str,
    page_start: int,
    page_end: int,
    section_title: str | None,
    text: str,
    index: int,
) -> dict:
    section_label = section_title if section_title else "NONE"
    header = f"[SOURCE={source_file} PAGES={page_start}-{page_end} SECTION={section_label}]"
    full_text = f"{header}\n{text}"
    return {
        "chunk_id": f"{source_file}::p{page_start}-{page_end}::c{index}",
        "source_file": source_file,
        "page_start": page_start,
        "page_end": page_end,
        "section_title": section_title or "NONE",
        "text": full_text,
        "token_count": count_tokens(full_text),
    }


def chunk_all(
    settings: Settings | None = None,
    pages_file: Path | None = None,
    chunks_file: Path | None = None,
) -> Path:
    settings = settings or get_settings()
    pages_file = pages_file or settings.pages_file
    chunks_file = chunks_file or settings.chunks_file
    pages = load_pages(pages_file)
    if not pages:
        raise ValueError(f"{pages_file} esta vacio.")

    pages.sort(key=lambda page: (page["source_file"], page["page"]))
    all_chunks: list[dict] = []

    for source_file, group in groupby(pages, key=lambda page: page["source_file"]):
        pdf_pages = list(group)
        print(f"Chunking {source_file} ({len(pdf_pages)} paginas)")
        index = 0
        for section in split_pages_into_sections(pdf_pages):
            chunks, index = split_section_into_chunks(section, source_file, index)
            for position, chunk in enumerate(chunks):
                is_last_in_section = position == len(chunks) - 1
                if chunk["token_count"] < MIN_CHUNK_TOKENS and not is_last_in_section:
                    continue
                all_chunks.append(chunk)

    chunks_file.parent.mkdir(parents=True, exist_ok=True)
    with chunks_file.open("w", encoding="utf-8") as file:
        for chunk in all_chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"Guardado {chunks_file} ({len(all_chunks)} chunks)")
    return chunks_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera chunks RAG desde pages.jsonl.")
    parser.add_argument("--pages-file", type=Path, default=None)
    parser.add_argument("--chunks-file", type=Path, default=None)
    args = parser.parse_args()

    try:
        chunk_all(pages_file=args.pages_file, chunks_file=args.chunks_file)
    except (FileNotFoundError, ValueError) as exc:
        print(exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
