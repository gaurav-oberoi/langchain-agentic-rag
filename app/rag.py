"""Agentic (corrective) RAG pipeline built on LangChain.

Plain similarity search returns whatever is closest — including off-topic
chunks for a vague question. This pipeline adds three agentic steps:

1. **Multi-query expansion** — rephrase the question several ways and retrieve
   for each, so a single awkward phrasing doesn't sink recall.
2. **Document grading** — an LLM judges each retrieved chunk for relevance and
   drops the ones that don't actually help (Corrective RAG).
3. **Query rewriting** — if nothing relevant survives grading, rewrite the
   question and retrieve once more before giving up.

Only then is an answer generated, grounded in the surviving chunks and citing
its sources.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStore

_MULTIQUERY_PROMPT = ChatPromptTemplate.from_template(
    "Generate {n} different search queries that rephrase the user's question to improve "
    "document retrieval. One query per line, no numbering.\n\nQuestion: {question}"
)

_GRADE_PROMPT = ChatPromptTemplate.from_template(
    "Decide whether a document could help answer a question.\n"
    "Question: {question}\n\nDocument: {document}\n\n"
    "Answer 'yes' if the document contains ANY information relevant to the question, even "
    "partially. Answer 'no' ONLY if it is clearly about an unrelated topic. "
    "Respond with a single word: yes or no."
)

_REWRITE_PROMPT = ChatPromptTemplate.from_template(
    "The search for this question returned nothing useful. Rewrite it into a clearer, "
    "more retrievable question. Output only the rewritten question.\n\nQuestion: {question}"
)

_ANSWER_PROMPT = ChatPromptTemplate.from_template(
    "Answer the question using ONLY the context passages. Cite sources with their bracket "
    "numbers like [1]. If the context does not contain the answer, say you don't know.\n\n"
    "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
)


@dataclass
class RagResult:
    question: str
    answer: str
    sources: list[dict] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"question": self.question, "answer": self.answer, "sources": self.sources, "steps": self.steps}


def expand_queries(llm: BaseChatModel, question: str, n: int = 3) -> list[str]:
    raw = (_MULTIQUERY_PROMPT | llm | StrOutputParser()).invoke({"question": question, "n": n})
    queries = [line.strip(" -*\t") for line in raw.splitlines() if line.strip()]
    # Always include the original question.
    return [question, *[q for q in queries if q and q != question]]


def retrieve(store: VectorStore, queries: list[str], k: int = 3) -> list[Document]:
    seen: set[str] = set()
    docs: list[Document] = []
    for query in queries:
        for doc in store.similarity_search(query, k=k):
            key = doc.page_content
            if key not in seen:
                seen.add(key)
                docs.append(doc)
    return docs


def grade_documents(llm: BaseChatModel, question: str, docs: list[Document]) -> list[Document]:
    grader = _GRADE_PROMPT | llm | StrOutputParser()
    relevant: list[Document] = []
    for doc in docs:
        verdict = grader.invoke({"question": question, "document": doc.page_content}).strip().lower()
        if verdict.startswith("yes"):
            relevant.append(doc)
    return relevant


def rewrite_query(llm: BaseChatModel, question: str) -> str:
    return (_REWRITE_PROMPT | llm | StrOutputParser()).invoke({"question": question}).strip()


def _format_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{i + 1}] (source: {d.metadata.get('source', '?')})\n{d.page_content}"
        for i, d in enumerate(docs)
    )


def _sources(docs: list[Document]) -> list[dict]:
    return [
        {
            "n": i + 1,
            "source": d.metadata.get("source", "?"),
            "snippet": d.page_content[:200] + ("…" if len(d.page_content) > 200 else ""),
        }
        for i, d in enumerate(docs)
    ]


def generate_answer(llm: BaseChatModel, question: str, docs: list[Document]) -> str:
    return (_ANSWER_PROMPT | llm | StrOutputParser()).invoke(
        {"question": question, "context": _format_context(docs)}
    ).strip()


def agentic_rag(question: str, llm: BaseChatModel, store: VectorStore, k: int = 5) -> RagResult:
    steps: list[str] = []

    queries = expand_queries(llm, question)
    steps.append(f"expanded into {len(queries)} queries")

    docs = retrieve(store, queries, k=k)
    steps.append(f"retrieved {len(docs)} unique chunks")

    relevant = grade_documents(llm, question, docs)
    steps.append(f"{len(relevant)} chunks passed relevance grading")

    if not relevant:
        # Corrective step: rewrite the question and try once more.
        rewritten = rewrite_query(llm, question)
        steps.append(f"no relevant chunks — rewrote query to: {rewritten!r}")
        docs = retrieve(store, [rewritten], k=k)
        relevant = grade_documents(llm, rewritten, docs)
        steps.append(f"{len(relevant)} chunks relevant after rewrite")

    if not relevant:
        return RagResult(question, "I don't have enough information to answer that.", [], steps)

    answer = generate_answer(llm, question, relevant)
    return RagResult(question, answer, _sources(relevant), steps)
