"""Busqueda literal en el texto extraido de PDFs."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from ..config import get_settings


MAX_RESULTS = 10
CONTEXT_BEFORE = 80
CONTEXT_AFTER = 200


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


def build_snippet(text: str, query_lower: str) -> str:
    text_lower = text.lower()
    position = text_lower.find(query_lower)
    if position == -1:
        return ""

    start = max(0, position - CONTEXT_BEFORE)
    end = min(len(text), position + len(query_lower) + CONTEXT_AFTER)
    snippet = text[start:end].replace("\n", " ").replace("\r", " ")
    snippet = re.sub(r"  +", " ", snippet).strip()
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{snippet}{suffix}"


def count_occurrences(text_lower: str, query_lower: str) -> int:
    count = 0
    start = 0
    while True:
        index = text_lower.find(query_lower, start)
        if index == -1:
            break
        count += 1
        start = index + 1
    return count


def search(query: str, pages: list[dict], pdf_filter: str = "") -> list[tuple[int, int, dict]]:
    query_lower = query.lower()
    pdf_filter_lower = pdf_filter.lower().strip()
    results: list[tuple[int, int, dict]] = []

    for page in pages:
        if pdf_filter_lower and pdf_filter_lower not in page["source_file"].lower():
            continue

        text = page.get("text", "")
        text_lower = text.lower()
        if query_lower not in text_lower:
            continue

        occurrences = count_occurrences(text_lower, query_lower)
        results.append((occurrences, page.get("page", 0), page))

    results.sort(key=lambda item: (-item[0], item[1]))
    return results


def print_results(query: str, results: list[tuple[int, int, dict]]) -> None:
    if not results:
        print(f"Sin resultados para {query!r}.")
        return

    for occurrences, _, page in results[:MAX_RESULTS]:
        snippet = build_snippet(page["text"], query.lower())
        noise = " [ruido]" if page.get("is_likely_noise", False) else ""
        print(f"{page['source_file']} pag. {page['page']} ocurrencias={occurrences}{noise}")
        print(f"  {snippet}\n")

    if len(results) > MAX_RESULTS:
        print(f"Mostrando {MAX_RESULTS} de {len(results)} resultados.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Busca texto literal en pages.jsonl.")
    parser.add_argument("query", nargs="?", default=None)
    parser.add_argument("--pages-file", type=Path, default=None)
    parser.add_argument("--pdf", default="")
    args = parser.parse_args()

    settings = get_settings()
    pages_file = args.pages_file or settings.pages_file
    try:
        pages = load_pages(pages_file)
    except FileNotFoundError as exc:
        print(exc)
        sys.exit(1)

    if args.query:
        print_results(args.query, search(args.query, pages, args.pdf))
        return

    while True:
        try:
            query = input("Buscar: ").strip()
            if not query:
                continue
            pdf_filter = input("PDF (enter para todos): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSaliendo.")
            break
        print_results(query, search(query, pages, pdf_filter))


if __name__ == "__main__":
    main()
