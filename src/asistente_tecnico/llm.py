"""Clientes de modelos para embeddings y generacion."""

from __future__ import annotations

import time
from typing import Callable, Protocol, TypeVar

from .config import Settings


T = TypeVar("T")


class ProviderConfigurationError(RuntimeError):
    """Error de configuracion de proveedor o credenciales."""


class EmbeddingClient(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Genera embeddings para una lista de textos."""


class GenerationClient(Protocol):
    def generate(self, prompt: str) -> str:
        """Genera una respuesta a partir de un prompt completo."""


def _run_with_retries(action: Callable[[], T], settings: Settings) -> T:
    last_error: Exception | None = None
    for attempt in range(1, settings.max_retries + 1):
        try:
            return action()
        except Exception as exc:  # pragma: no cover - depende de APIs externas
            last_error = exc
            if attempt < settings.max_retries:
                time.sleep(settings.retry_base_sleep * attempt)
    assert last_error is not None
    raise last_error


class GeminiEmbeddingClient:
    def __init__(self, settings: Settings) -> None:
        if not settings.gemini_api_key:
            raise ProviderConfigurationError("Define GEMINI_API_KEY en tu entorno o en .env.")
        from google import genai

        self._settings = settings
        self._model = settings.gemini_embedding_model
        self._client = genai.Client(api_key=settings.gemini_api_key)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        def _request():
            return self._client.models.embed_content(model=self._model, contents=texts)

        response = _run_with_retries(_request, self._settings)
        return [[float(value) for value in embedding.values] for embedding in response.embeddings]


class GeminiGenerationClient:
    def __init__(self, settings: Settings) -> None:
        if not settings.gemini_api_key:
            raise ProviderConfigurationError("Define GEMINI_API_KEY en tu entorno o en .env.")
        from google import genai

        self._settings = settings
        self._model = settings.gemini_generation_model
        self._client = genai.Client(api_key=settings.gemini_api_key)

    def generate(self, prompt: str) -> str:
        def _request():
            return self._client.models.generate_content(model=self._model, contents=[prompt])

        response = _run_with_retries(_request, self._settings)
        return response.text or ""


class OpenAIEmbeddingClient:
    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key:
            raise ProviderConfigurationError("Define OPENAI_API_KEY en tu entorno o en .env.")
        from openai import OpenAI

        self._settings = settings
        self._model = settings.openai_embedding_model
        self._client = OpenAI(api_key=settings.openai_api_key)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        def _request():
            return self._client.embeddings.create(model=self._model, input=texts)

        response = _run_with_retries(_request, self._settings)
        ordered = sorted(response.data, key=lambda item: item.index)
        return [[float(value) for value in item.embedding] for item in ordered]


class OpenAIGenerationClient:
    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key:
            raise ProviderConfigurationError("Define OPENAI_API_KEY en tu entorno o en .env.")
        from openai import OpenAI

        self._settings = settings
        self._model = settings.openai_generation_model
        self._client = OpenAI(api_key=settings.openai_api_key)

    def generate(self, prompt: str) -> str:
        def _request():
            return self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )

        response = _run_with_retries(_request, self._settings)
        return response.choices[0].message.content or ""


def make_embedding_client(settings: Settings) -> EmbeddingClient:
    if settings.embedding_provider == "gemini":
        return GeminiEmbeddingClient(settings)
    if settings.embedding_provider == "openai":
        return OpenAIEmbeddingClient(settings)
    raise ProviderConfigurationError(
        "EMBEDDING_PROVIDER debe ser 'gemini' u 'openai'. "
        f"Valor recibido: {settings.embedding_provider!r}."
    )


def make_generation_client(settings: Settings) -> GenerationClient:
    if settings.generation_provider == "gemini":
        return GeminiGenerationClient(settings)
    if settings.generation_provider == "openai":
        return OpenAIGenerationClient(settings)
    raise ProviderConfigurationError(
        "GENERATION_PROVIDER debe ser 'gemini' u 'openai'. "
        f"Valor recibido: {settings.generation_provider!r}."
    )
