"""API FastAPI para el asistente tecnico RAG."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import get_settings
from .llm import ProviderConfigurationError
from .rag import RagService
from .schemas import AskRequest, AskResponse


WEB_DIR = Path(__file__).with_name("web")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.settings = get_settings()
    app.state.rag = RagService(app.state.settings)
    yield


settings = get_settings()
app = FastAPI(
    title="Asistente Tecnico RAG",
    description="Chatbot RAG para consultas verificadas sobre documentacion privada.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


def _service() -> RagService:
    return app.state.rag


@app.get("/health")
async def health() -> dict:
    return _service().health()


@app.get("/sources")
async def sources() -> dict[str, list[str]]:
    try:
        return {"sources": _service().list_sources()}
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest) -> AskResponse:
    try:
        return _service().ask(
            question=request.question,
            top_k=request.top_k,
            source_file=request.source_file,
            debug=request.debug,
        )
    except ProviderConfigurationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Error generando la respuesta: {exc}") from exc


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


def main() -> None:
    local_settings = get_settings()
    uvicorn.run(
        "asistente_tecnico.api:app",
        host=local_settings.api_host,
        port=local_settings.api_port,
        reload=True,
    )


if __name__ == "__main__":
    main()
