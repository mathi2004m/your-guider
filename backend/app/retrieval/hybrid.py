"""Hybrid retrieval: dense + sparse candidates merged with Reciprocal Rank Fusion."""

from collections import defaultdict

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


def reciprocal_rank_fusion(
    dense: list[Document], sparse: list[Document], *, k: int = 60
) -> list[Document]:
    """Merge two ranked lists. A chunk's score is the sum of 1 / (k + rank) over the lists
    it appears in, so agreement between retrievers is rewarded and raw scores (which are
    not comparable between cosine similarity and BM25) are never mixed.

    Returned copies carry `dense_rank`, `sparse_rank` (1-based, absent if the retriever
    missed the chunk) and `rrf_score` in their metadata for transparency.
    """
    fused: dict[str, Document] = {}
    scores: dict[str, float] = defaultdict(float)

    for rank_key, docs in (("dense_rank", dense), ("sparse_rank", sparse)):
        for rank, doc in enumerate(docs, start=1):
            chunk_id = doc.metadata["chunk_id"]
            scores[chunk_id] += 1.0 / (k + rank)
            entry = fused.setdefault(
                chunk_id, Document(page_content=doc.page_content, metadata=dict(doc.metadata))
            )
            entry.metadata[rank_key] = rank

    for chunk_id, doc in fused.items():
        doc.metadata["rrf_score"] = scores[chunk_id]
    return sorted(fused.values(), key=lambda d: d.metadata["rrf_score"], reverse=True)


class HybridRetriever(BaseRetriever):
    dense: BaseRetriever
    sparse: BaseRetriever
    rrf_k: int = 60
    top_k: int = 15

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        config = {"callbacks": run_manager.get_child()}
        dense_docs = self.dense.invoke(query, config=config)
        sparse_docs = self.sparse.invoke(query, config=config)
        return reciprocal_rank_fusion(dense_docs, sparse_docs, k=self.rrf_k)[: self.top_k]
