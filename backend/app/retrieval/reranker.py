"""Cross-encoder reranking of fused candidates."""

from typing import Protocol

from langchain_core.documents import Document


class Reranker(Protocol):
    def rerank(self, query: str, docs: list[Document], top_n: int) -> list[Document]:
        """Return the `top_n` best docs, best first, each with `metadata['rerank_score']` in [0, 1]."""


class FlashrankReranker:
    """ONNX cross-encoder (MS MARCO MiniLM) via FlashRank: no torch, CPU only, ~35 MB.

    A bi-encoder (the dense retriever) embeds query and passage separately; a
    cross-encoder reads them *together*, which is much more precise but too slow to run
    over the whole corpus, so it only re-scores the fused shortlist.
    """

    def __init__(self, model_name: str, cache_dir: str | None = None, max_length: int = 384) -> None:
        from flashrank import Ranker

        kwargs = {"cache_dir": cache_dir} if cache_dir else {}
        self._ranker = Ranker(model_name=model_name, max_length=max_length, **kwargs)

    def rerank(self, query: str, docs: list[Document], top_n: int) -> list[Document]:
        from flashrank import RerankRequest

        if not docs:
            return []
        passages = [{"id": i, "text": d.page_content} for i, d in enumerate(docs)]
        results = self._ranker.rerank(RerankRequest(query=query, passages=passages))

        reranked: list[Document] = []
        for result in results[:top_n]:
            source = docs[int(result["id"])]
            metadata = {**source.metadata, "rerank_score": float(result["score"])}
            reranked.append(Document(page_content=source.page_content, metadata=metadata))
        return reranked
