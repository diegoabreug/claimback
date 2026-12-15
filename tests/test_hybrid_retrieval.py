"""Vector and hybrid retrievers, tested with a fake embedder so no model is needed."""

from __future__ import annotations

import pytest

from claimback import config
from claimback.retrieve import Chunk, HybridRetriever, Retriever, VectorRetriever

CHUNKS = [
    Chunk("a.md", "Appeal deadlines", "You have 180 days to file an internal appeal."),
    Chunk("b.md", "Surprise bills", "The No Surprises Act protects emergency care."),
    Chunk("c.md", "Medical necessity", "Ask your doctor for a letter of medical necessity."),
]
VOCAB = ["deadline", "surprise", "necessity"]


class FakeEmbedder:
    """Bag-of-keywords vectors over VOCAB: enough to check the ranking logic."""

    model = "fake"

    def __init__(self):
        self.document_calls = 0

    def _vec(self, text: str) -> list[float]:
        text = text.lower()
        return [float(word in text) + 0.01 for word in VOCAB]

    def embed_documents(self, texts):
        self.document_calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def test_vector_retriever_ranks_by_cosine_similarity():
    r = VectorRetriever(FakeEmbedder(), CHUNKS)
    top = r.search("what is the deadline", k=3)
    assert top[0].heading == "Appeal deadlines"
    assert [p.id for p in top] == ["S1", "S2", "S3"]
    assert top[0].score > top[1].score


def test_hybrid_fuses_both_rankings():
    lexical, vector = Retriever(CHUNKS), VectorRetriever(FakeEmbedder(), CHUNKS)
    hybrid = HybridRetriever(lexical, vector)
    # Only the vector side matches "necessity"; only BM25 matches "letter".
    top = hybrid.search("necessity letter", k=3)
    assert top[0].heading == "Medical necessity"
    # Every section is still ranked: RRF keeps the vector-only results.
    assert len(hybrid.search("deadline", k=10)) == len(CHUNKS)


def test_hybrid_refuses_retrievers_over_different_chunks():
    with pytest.raises(ValueError):
        HybridRetriever(Retriever(CHUNKS), VectorRetriever(FakeEmbedder(), CHUNKS[:2]))


def test_make_retriever_defaults_to_bm25_and_rejects_unknown(monkeypatch):
    monkeypatch.delenv("CLAIMBACK_RETRIEVER", raising=False)
    assert config.make_retriever().name == "bm25"
    monkeypatch.setenv("CLAIMBACK_RETRIEVER", "magic")
    with pytest.raises(ValueError):
        config.make_retriever()


def test_make_retriever_builds_vector_retrievers_once(monkeypatch):
    fake = FakeEmbedder()
    monkeypatch.setattr("claimback.local.OllamaEmbedder", lambda: fake)
    config._build_retriever.cache_clear()
    try:
        hybrid = config.make_retriever("hybrid")
        assert hybrid.name == "hybrid"
        assert config.make_retriever("hybrid") is hybrid
        assert fake.document_calls == 1
    finally:
        config._build_retriever.cache_clear()
