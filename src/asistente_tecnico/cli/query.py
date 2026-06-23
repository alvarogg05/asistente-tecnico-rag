"""Consulta semantica del indice sin generacion LLM."""

from __future__ import annotations

import argparse
import sys

from ..config import get_settings
from ..llm import ProviderConfigurationError
from ..rag import RagService


SNIPPET_LEN = 300


def _snippet(text: str, max_len: int = SNIPPET_LEN) -> str:
    value = text.replace("\n", " ").replace("\r", " ")
    return value[:max_len] + "..." if len(value) > max_len else value


def main() -> None:
    parser = argparse.ArgumentParser(description="Consulta los chunks mas similares.")
    parser.add_argument("question", nargs="?", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--source-file", default=None)
    args = parser.parse_args()

    settings = get_settings()
    service = RagService(settings)
    if service.health()["status"] != "ok":
        print("Indice no disponible. Ejecuta primero build_index.py.")
        sys.exit(1)

    while True:
        try:
            question = args.question or input("Pregunta: ").strip()
            if not question:
                continue
            chunks = service.query_chunks(question, args.top_k, args.source_file)
        except (EOFError, KeyboardInterrupt):
            print("\nSaliendo.")
            break
        except ProviderConfigurationError as exc:
            print(exc)
            sys.exit(1)
        except Exception as exc:
            print(f"Error: {exc}")
            continue

        if not chunks:
            print("Sin resultados.")
        for index, chunk in enumerate(chunks, start=1):
            distance = chunk["distance"]
            similarity = 1 / (1 + distance)
            print("-" * 72)
            print(f"#{index} similarity={similarity:.4f} distance={distance:.4f}")
            print(
                f"{chunk['source_file']} paginas {chunk['page_start']}-{chunk['page_end']} "
                f"seccion={chunk['section_title']}"
            )
            print(_snippet(chunk["text"]))
        print("-" * 72)

        if args.question:
            break


if __name__ == "__main__":
    main()
