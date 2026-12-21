"""Sparse (keyword) retrieval as a LangChain retriever."""

import math

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import PrivateAttr
from rank_bm25 import BM25Okapi

from app.text import tokenize


class _LuceneBM25(BM25Okapi):
    """Okapi BM25 with Lucene's non-negative IDF, log(1 + (N - n + 0.5) / (n + 0.5)).

    The textbook IDF is zero (or negative) for terms found in half or more of the chunks,
    which silently erases keyword matches in small indexes."""

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for word, freq in nd.items():
            self.idf[word] = math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))


class BM25ChunkRetriever(BaseRetriever):
    """Okapi BM25 over an in-memory list of chunks.

    Unlike `langchain_community`'s BM25Retriever this drops zero-score matches, so a
    query with no keyword overlap contributes nothing to rank fusion instead of
    arbitrary "top-k" noise. Exact identifiers (policy numbers, error codes, names)
    are where this beats dense vectors.
    """

    docs: list[Document]
    k: int = 20
    _bm25: _LuceneBM25 | None = PrivateAttr(default=None)

    def model_post_init(self, __context: object) -> None:
        if self.docs:
            self._bm25 = _LuceneBM25([tokenize(d.page_content) for d in self.docs])

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[: self.k]
        return [self.docs[i] for i in ranked if scores[i] > 0]
