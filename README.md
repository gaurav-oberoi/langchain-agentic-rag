# langchain-agentic-rag

Retrieval-Augmented Generation that doesn't blindly trust the retriever. Built on **LangChain**, it
adds the agentic steps from [Corrective RAG](https://arxiv.org/abs/2401.15884): it rephrases your
question, **grades** each retrieved chunk for relevance, and if nothing useful comes back it
**rewrites the query and tries again** before answering — with citations. Runs fully offline on local
[Ollama](https://ollama.com).

![langchain](https://img.shields.io/badge/LangChain-RAG-1c3c3c) ![local](https://img.shields.io/badge/LLM-local%20%2F%20Ollama-38bdf8)

```
$ python -m app.cli "What is Nimbus's refund policy?"
Steps:
  - expanded into 4 queries
  - retrieved 4 unique chunks
  - 0 chunks passed relevance grading
  - no relevant chunks — rewrote query to: 'What is the refund policy for Nimbus products?'
  - 1 chunks relevant after rewrite
Answer:
  Nimbus offers a 30-day money-back guarantee on all paid plans... [1]
Sources:
  [1] nimbus_pricing.md
```

## Why "agentic" RAG

Plain RAG = embed → similarity search → stuff into prompt. It fails quietly when the retriever
returns plausible-but-irrelevant chunks. This pipeline ([`app/rag.py`](app/rag.py)) adds three
self-correcting steps:

1. **Multi-query expansion** — the question is rephrased several ways and retrieved for each, so one
   awkward phrasing doesn't tank recall.
2. **Document grading** — an LLM judges every retrieved chunk; irrelevant ones are dropped before
   they can pollute the answer.
3. **Corrective query rewrite** — if grading leaves nothing, the question is rewritten and retrieval
   runs again. Only if *that* fails does it honestly say "I don't have enough information."

The answer is generated strictly from the surviving chunks and cites them by number.

## How the AI works (no paid dependency)

- **Embeddings:** `nomic-embed-text` via Ollama (local).
- **Reasoning/grading:** `ChatOllama`. Grading and rewriting need a capable model — **qwen2.5:7b is
  the default** here; smaller models grade unreliably.
- **Vector store:** LangChain's `InMemoryVectorStore` — no external vector DB.

Everything is behind LangChain interfaces (`BaseChatModel`, `Embeddings`, `VectorStore`), so you can
swap in any provider.

## Run

```bash
ollama pull qwen2.5:7b && ollama pull nomic-embed-text && ollama serve
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m app.cli "How does Nimbus keep my data secure?"   # CLI (shows agent steps)
uvicorn app.main:app --reload                              # API at :8000
```

The bundled knowledge base ([`app/data/`](app/data/)) is a small fictional SaaS company — swap in
your own `.md` files.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The 7 tests use LangChain's `FakeListChatModel` and `DeterministicFakeEmbedding`, sequencing responses
to drive every path — multi-query, grading, the **corrective rewrite**, and the graceful give-up — so
the agent logic is verified with no Ollama and no network.

## Docker

```bash
docker build -t langchain-agentic-rag .
docker run --rm -p 8000:8000 --network host \
  -e OLLAMA_BASE_URL=http://localhost:11434 langchain-agentic-rag
```

## License

MIT
