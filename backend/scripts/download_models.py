"""Download the embedding and reranker models into the image (run once at build time)."""

from fastembed import TextEmbedding
from flashrank import Ranker

from app.config import get_settings

if __name__ == "__main__":
    s = get_settings()
    cache = s.model_cache_dir
    TextEmbedding(model_name=s.embedding_model, cache_dir=f"{cache}/fastembed" if cache else None)
    Ranker(model_name=s.rerank_model, cache_dir=f"{cache}/flashrank" if cache else "/tmp")
    print("Models ready")
