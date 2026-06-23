"""Configuracion central del proyecto.

Todas las credenciales y rutas variables se leen desde variables de entorno
para que el repositorio pueda publicarse sin exponer secretos ni datos privados.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dependencia opcional en ejecuciones minimas
    load_dotenv = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env")


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _env_int(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError:
        return default


def _env_path(name: str, default: Path) -> Path:
    raw_value = os.getenv(name)
    path = Path(raw_value).expanduser() if raw_value else default
    return path if path.is_absolute() else PROJECT_ROOT / path


def _env_list(name: str, default: str = "*") -> list[str]:
    raw_value = os.getenv(name, default)
    return [item.strip() for item in raw_value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    """Parametros de ejecucion del sistema RAG."""

    project_root: Path = PROJECT_ROOT
    pdfs_dir: Path = field(default_factory=lambda: _env_path("PDFS_DIR", PROJECT_ROOT / "pdfs"))
    out_dir: Path = field(default_factory=lambda: _env_path("OUT_DIR", PROJECT_ROOT / "out"))
    chroma_path: Path = field(
        default_factory=lambda: _env_path("CHROMA_PATH", PROJECT_ROOT / "vector_store")
    )
    collection_name: str = field(
        default_factory=lambda: _env_str("COLLECTION_NAME", "asistente_tecnico_chunks")
    )

    embedding_provider: str = field(
        default_factory=lambda: _env_str("EMBEDDING_PROVIDER", "gemini").lower()
    )
    generation_provider: str = field(
        default_factory=lambda: _env_str("GENERATION_PROVIDER", "gemini").lower()
    )
    gemini_api_key: str | None = field(default_factory=lambda: os.getenv("GEMINI_API_KEY"))
    openai_api_key: str | None = field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))
    gemini_embedding_model: str = field(
        default_factory=lambda: _env_str("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    )
    gemini_generation_model: str = field(
        default_factory=lambda: _env_str("GEMINI_GENERATION_MODEL", "gemini-2.5-flash")
    )
    openai_embedding_model: str = field(
        default_factory=lambda: _env_str("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )
    openai_generation_model: str = field(
        default_factory=lambda: _env_str("OPENAI_GENERATION_MODEL", "gpt-4o-mini")
    )

    default_top_k: int = field(default_factory=lambda: _env_int("DEFAULT_TOP_K", 15))
    max_context_chunks: int = field(default_factory=lambda: _env_int("MAX_CONTEXT_CHUNKS", 8))
    max_expanded_chunks: int = field(default_factory=lambda: _env_int("MAX_EXPANDED_CHUNKS", 14))
    max_chunk_chars: int = field(default_factory=lambda: _env_int("MAX_CHUNK_CHARS", 2500))
    max_retries: int = field(default_factory=lambda: _env_int("MAX_RETRIES", 3))
    retry_base_sleep: int = field(default_factory=lambda: _env_int("RETRY_BASE_SLEEP", 2))
    index_batch_size: int = field(default_factory=lambda: _env_int("INDEX_BATCH_SIZE", 32))

    api_host: str = field(default_factory=lambda: _env_str("API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: _env_int("API_PORT", 8000))
    cors_origins: list[str] = field(default_factory=lambda: _env_list("CORS_ORIGINS", "*"))

    @property
    def pages_file(self) -> Path:
        return self.out_dir / "pages.jsonl"

    @property
    def chunks_file(self) -> Path:
        return self.out_dir / "chunks.jsonl"

    @property
    def embedding_model(self) -> str:
        if self.embedding_provider == "openai":
            return self.openai_embedding_model
        return self.gemini_embedding_model

    @property
    def generation_model(self) -> str:
        if self.generation_provider == "openai":
            return self.openai_generation_model
        return self.gemini_generation_model


def get_settings() -> Settings:
    return Settings()
