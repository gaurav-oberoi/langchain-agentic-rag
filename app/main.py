"""FastAPI service for the agentic RAG pipeline. The knowledge base is built
once on startup."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .ingest import build_vector_store
from .models import get_embeddings, get_llm
from .rag import agentic_rag

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["store"] = build_vector_store(get_embeddings())
    state["llm"] = get_llm()
    yield
    state.clear()


app = FastAPI(title="langchain-agentic-rag", version="1.0.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    k: int = Field(3, ge=1, le=8)


@app.post("/api/ask")
def ask(req: AskRequest) -> dict:
    return agentic_rag(req.question, state["llm"], state["store"], k=req.k).as_dict()


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}
