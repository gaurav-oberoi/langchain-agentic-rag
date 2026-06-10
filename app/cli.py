"""CLI: build the knowledge base and answer a question, showing the agent's steps."""

from __future__ import annotations

import sys

from .ingest import build_vector_store
from .models import get_embeddings, get_llm
from .rag import agentic_rag


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        sys.exit('usage: python -m app.cli "your question"')

    store = build_vector_store(get_embeddings())
    result = agentic_rag(question, get_llm(), store)

    print("Steps:")
    for step in result.steps:
        print(f"  - {step}")
    print(f"\nAnswer:\n{result.answer}\n")
    if result.sources:
        print("Sources:")
        for s in result.sources:
            print(f"  [{s['n']}] {s['source']}")


if __name__ == "__main__":
    main()
