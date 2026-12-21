"""Wiring: build the real service from settings and seed the sample documents."""

import logging
from pathlib import Path

from langchain_community.embeddings import FastEmbedEmbeddings

from app.config import Settings
from app.generation.llm import build_llm
from app.ingestion.loaders import SUPPORTED_EXTENSIONS
from app.retrieval.knowledge_base import KnowledgeBase
from app.retrieval.reranker import FlashrankReranker
from app.services.rag import RagService

logger = logging.getLogger(__name__)


def build_service(settings: Settings, *, with_llm: bool = True) -> RagService:
    cache = settings.model_cache_dir
    embeddings = FastEmbedEmbeddings(
        model_name=settings.embedding_model, cache_dir=f"{cache}/fastembed" if cache else None
    )
    kb = KnowledgeBase(
        embeddings,
        str(settings.data_dir / "chroma"),
        dense_k=settings.dense_k,
        sparse_k=settings.sparse_k,
        fused_k=settings.fused_k,
    )
    reranker = FlashrankReranker(settings.rerank_model, cache_dir=f"{cache}/flashrank" if cache else None)
    service = RagService(kb, reranker, build_llm(settings) if with_llm else None, settings)

    if settings.seed_samples:
        seed_samples(service, settings.sample_docs_dir)
    return service


def seed_samples(service: RagService, directory: Path) -> None:
    """Index the bundled sample documents (idempotent: unchanged files are skipped)."""
    if not directory.is_dir():
        return
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            info = service.ingest(path.name, path.read_bytes(), seeded=True)
            logger.info("Sample document ready: %s (%d chunks)", info.name, info.chunks)
