"""Extraccion limpia de texto desde PDFs."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pdfplumber

from ..config import Settings, get_settings


FREQ_THRESHOLD = 0.30
NOISE_CHAR_LIMIT = 80
_SPACED_LETTERS_RE = re.compile(r"(?<!\S)(\S(?:\s\S){2,})(?!\S)")


def _collapse_spaced_letters(text: str) -> str:
    """Convierte textos tipo 'P U B L I C O' en 'PUBLICO'."""

    def _replace(match: re.Match) -> str:
        return match.group(0).replace(" ", "")

    return _SPACED_LETTERS_RE.sub(_replace, text)


def _normalize_line(line: str) -> str:
    line = line.strip()
    return re.sub(r"[ \t]+", " ", line)


def clean_basic(text: str) -> str:
    """Aplica limpieza basica antes de detectar encabezados repetidos."""
    text = text.replace("\x00", " ")
    text = _collapse_spaced_letters(text)
    lines = [_normalize_line(line) for line in text.splitlines()]
    return "\n".join(lines).strip()


def remove_frequent_lines(text: str, frequent_lines: set[str]) -> str:
    """Elimina encabezados y pies detectados como repetitivos."""
    clean_lines: list[str] = []
    for line in text.splitlines():
        key = _normalize_line(line)
        if key and key in frequent_lines:
            continue
        clean_lines.append(line)
    return "\n".join(clean_lines)


def collapse_blank_lines(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def detect_frequent_lines(pages_raw: list[str], threshold: float = FREQ_THRESHOLD) -> set[str]:
    """Detecta lineas que aparecen en muchas paginas del mismo PDF."""
    if not pages_raw:
        return set()

    line_page_count: Counter[str] = Counter()
    for page_text in pages_raw:
        unique_lines = {
            key
            for line in page_text.splitlines()
            if (key := _normalize_line(line))
        }
        for key in unique_lines:
            line_page_count[key] += 1

    min_appearances = max(2, int(len(pages_raw) * threshold))
    return {line for line, count in line_page_count.items() if count >= min_appearances}


def extract_all(
    settings: Settings | None = None,
    pdfs_dir: Path | None = None,
    out_file: Path | None = None,
) -> Path:
    """Extrae texto pagina a pagina y lo guarda como JSONL."""
    settings = settings or get_settings()
    pdfs_dir = pdfs_dir or settings.pdfs_dir
    out_file = out_file or settings.pages_file
    pdf_files = sorted(pdfs_dir.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No se encontraron PDFs en {pdfs_dir}.")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for pdf_path in pdf_files:
        try:
            with pdfplumber.open(pdf_path) as pdf:
                print(f"Extrayendo {pdf_path.name} ({len(pdf.pages)} paginas)")
                raw_pages: list[tuple[int, str]] = []
                for page_num, page in enumerate(pdf.pages, start=1):
                    raw_text = page.extract_text() or ""
                    raw_pages.append((page_num, clean_basic(raw_text)))

                frequent_lines = detect_frequent_lines([text for _, text in raw_pages])
                if frequent_lines:
                    print(f"  {len(frequent_lines)} lineas repetitivas eliminadas")

                for page_num, text in raw_pages:
                    text = collapse_blank_lines(remove_frequent_lines(text, frequent_lines))
                    if not text:
                        continue
                    records.append(
                        {
                            "source_file": pdf_path.name,
                            "page": page_num,
                            "text": text,
                            "char_count": len(text),
                            "is_likely_noise": len(text) < NOISE_CHAR_LIMIT,
                        }
                    )
        except Exception as exc:
            print(f"Error procesando {pdf_path.name}: {exc}")

    with out_file.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Guardado {out_file} ({len(records)} paginas)")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Extrae texto limpio de PDFs a JSONL.")
    parser.add_argument("--pdfs-dir", type=Path, default=None)
    parser.add_argument("--out-file", type=Path, default=None)
    args = parser.parse_args()

    try:
        extract_all(pdfs_dir=args.pdfs_dir, out_file=args.out_file)
    except FileNotFoundError as exc:
        print(exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
