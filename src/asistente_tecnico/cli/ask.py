"""Cliente interactivo de preguntas RAG."""

from __future__ import annotations

import argparse
import sys

from ..config import get_settings
from ..llm import ProviderConfigurationError
from ..rag import RagService


def _read_top_k(default: int) -> int:
    raw_value = input(f"Top K (default {default}): ").strip()
    if not raw_value:
        return default
    try:
        return max(1, int(raw_value))
    except ValueError:
        return default


def main() -> None:
    parser = argparse.ArgumentParser(description="Pregunta al sistema RAG desde consola.")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    service = RagService(settings)
    health = service.health()
    if health["status"] != "ok":
        print(f"Indice no disponible: {health.get('reason', 'sin detalle')}")
        sys.exit(1)

    print(f"Indice cargado: {health['chunks_indexed']} chunks en {settings.collection_name}")
    print("Pulsa Ctrl+C para salir.\n")

    while True:
        try:
            question = input("Pregunta: ").strip()
            if not question:
                continue
            top_k = _read_top_k(settings.default_top_k)
            source_file = input("Filtrar por PDF (enter para todos): ").strip() or None
            response = service.ask(question, top_k=top_k, source_file=source_file, debug=args.debug)
        except (EOFError, KeyboardInterrupt):
            print("\nSaliendo.")
            break
        except ProviderConfigurationError as exc:
            print(exc)
            sys.exit(1)
        except Exception as exc:
            print(f"Error: {exc}")
            continue

        print("\nRespuesta:")
        print(response.answer)
        print()


if __name__ == "__main__":
    main()
