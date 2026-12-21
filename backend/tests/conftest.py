"""Offline test doubles: no model downloads, no network, no API keys."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.bootstrap import seed_samples
from app.config import Settings
from app.retrieval.knowledge_base import KnowledgeBase
from app.services.rag import RagService
from app.text import content_tokens, tokenize

SAMPLE_DIR = Path(__file__).parent.parent / "sample_docs"


class HashEmbeddings(Embeddings):
    """Bag-of-words hashing embeddings: deterministic, and similar texts get similar vectors."""

    dim = 256

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(self.dim)
        for tok in tokenize(text):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = np.linalg.norm(v)
        return (v / norm if norm else v).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class OverlapReranker:
    """Scores a passage by the share of query content words it contains."""

    def rerank(self, query: str, docs: list[Document], top_n: int) -> list[Document]:
        words = content_tokens(query)
        scored = []
        for doc in docs:
            score = len(words & content_tokens(doc.page_content)) / len(words) if words else 0.0
            scored.append(Document(page_content=doc.page_content, metadata={**doc.metadata, "rerank_score": score}))
        return sorted(scored, key=lambda d: d.metadata["rerank_score"], reverse=True)[:top_n]


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        static_dir=tmp_path / "no-static",
        seed_samples=False,
        chat_rate_per_minute=100,
        max_user_documents=2,
        max_upload_mb=1,
    )


@pytest.fixture
def make_service(settings):
    def factory(responses: list[str] | None = None, *, seed: bool = True) -> RagService:
        kb = KnowledgeBase(HashEmbeddings(), str(settings.data_dir / "chroma"), fused_k=10)
        llm = FakeListChatModel(responses=responses) if responses else None
        service = RagService(kb, OverlapReranker(), llm, settings)
        if seed:
            seed_samples(service, SAMPLE_DIR)
        return service

    return factory
