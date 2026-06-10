"""Deterministic tests for the agentic RAG pipeline using a fake chat model and
fake embeddings — no Ollama, no network.

The fake chat model returns canned responses in call order, so each test
sequences responses to match the pipeline's LLM calls:
multi-query -> grade(per doc) -> [rewrite -> grade] -> answer.
"""

from langchain_core.documents import Document
from langchain_core.embeddings.fake import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore

from app.rag import (
    agentic_rag,
    expand_queries,
    generate_answer,
    grade_documents,
    retrieve,
)

EMB = DeterministicFakeEmbedding(size=64)


def store_with(*texts: str) -> InMemoryVectorStore:
    store = InMemoryVectorStore(EMB)
    store.add_documents([Document(page_content=t, metadata={"source": f"doc{i}.md"}) for i, t in enumerate(texts)])
    return store


def test_expand_queries_includes_original():
    llm = FakeListChatModel(responses=["alternate phrasing one\nalternate phrasing two"])
    queries = expand_queries(llm, "what is the refund policy")
    assert queries[0] == "what is the refund policy"
    assert "alternate phrasing one" in queries
    assert len(queries) == 3


def test_retrieve_dedupes_across_queries():
    store = store_with("refunds are within 30 days", "data is encrypted with AES-256")
    docs = retrieve(store, ["refund", "refund policy", "refund"], k=2)
    contents = [d.page_content for d in docs]
    assert len(contents) == len(set(contents))  # no duplicates


def test_grade_documents_filters_irrelevant():
    llm = FakeListChatModel(responses=["yes", "no"])
    docs = [Document(page_content="relevant"), Document(page_content="irrelevant")]
    kept = grade_documents(llm, "q", docs)
    assert len(kept) == 1
    assert kept[0].page_content == "relevant"


def test_generate_answer_uses_context():
    llm = FakeListChatModel(responses=["Refunds are within 30 days [1]."])
    docs = [Document(page_content="30-day money-back guarantee", metadata={"source": "pricing.md"})]
    answer = generate_answer(llm, "refund policy?", docs)
    assert "[1]" in answer


def test_agentic_rag_happy_path():
    store = store_with("Nimbus offers a 30-day money-back guarantee on paid plans.")
    # multi-query (no extras), grade -> yes, answer
    llm = FakeListChatModel(responses=["", "yes", "There is a 30-day money-back guarantee [1]."])
    result = agentic_rag("what is the refund policy?", llm, store, k=1)
    assert "[1]" in result.answer
    assert len(result.sources) == 1
    assert any("passed relevance" in s for s in result.steps)


def test_agentic_rag_corrects_when_first_pass_finds_nothing():
    store = store_with("Nimbus offers a 30-day money-back guarantee on paid plans.")
    # multi-query, grade -> no, rewrite, grade -> yes, answer
    llm = FakeListChatModel(responses=["", "no", "money back guarantee details", "yes", "Yes, 30 days [1]."])
    result = agentic_rag("can I get my money back?", llm, store, k=1)
    assert "[1]" in result.answer
    assert any("rewrote query" in s for s in result.steps)


def test_agentic_rag_gives_up_gracefully():
    store = store_with("Unrelated content about security certifications.")
    # multi-query, grade -> no, rewrite, grade -> no  => give up
    llm = FakeListChatModel(responses=["", "no", "rewritten question", "no"])
    result = agentic_rag("what is the meaning of life?", llm, store, k=1)
    assert "don't have enough information" in result.answer.lower()
    assert result.sources == []
