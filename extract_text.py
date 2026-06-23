"""Wrapper compatible para extraer texto desde la raiz del proyecto."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from asistente_tecnico.indexing.extract_text import main  # noqa: E402


if __name__ == "__main__":
    main()
