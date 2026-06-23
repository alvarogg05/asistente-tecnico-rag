"""Esquemas publicos de la API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=15, ge=1, le=100)
    source_file: str | None = None
    debug: bool = False


class SourceInfo(BaseModel):
    source_file: str
    page_start: int
    page_end: int
    section_title: str
    distance: float | None = None
    similarity: float | None = None


class DebugInfo(BaseModel):
    context_chunks_used: list[dict]
    prompt_chars: int


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceInfo]
    debug: DebugInfo | None = None
