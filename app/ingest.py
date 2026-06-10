"""Loads documents, splits them into chunks, and builds an in-memory vector
store. InMemoryVectorStore (from langchain-core) keeps the project dependency
free of any external vector database."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = Path(__file__).parent / "data"


def load_documents(data_dir: Path = DATA_DIR) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(data_dir.glob("*.md")):
        docs.append(Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": path.name}))
    return docs


def split_documents(docs: list[Document], chunk_size: int = 500, overlap: int = 80) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return splitter.split_documents(docs)


def build_vector_store(embeddings: Embeddings, docs: list[Document] | None = None) -> InMemoryVectorStore:
    docs = docs if docs is not None else split_documents(load_documents())
    store = InMemoryVectorStore(embeddings)
    store.add_documents(docs)
    return store
