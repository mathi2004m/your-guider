"""The document store: ChromaDB for vectors, plus a BM25 index kept in sync with it."""

import threading
from collections import Counter

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.retrieval.bm25 import BM25ChunkRetriever
from app.retrieval.hybrid import HybridRetriever
from app.schemas import DocumentInfo


class KnowledgeBase:
    """Chroma is the single source of truth. The BM25 index is derived from it and rebuilt
    after every write, which is instant at the scale of a company wiki (tens of
    thousands of chunks) and avoids keeping two stores consistent."""

    def __init__(
        self,
        embeddings: Embeddings,
        persist_dir: str,
        *,
        dense_k: int = 20,
        sparse_k: int = 20,
        fused_k: int = 15,
    ) -> None:
        self.embeddings = embeddings
        self._dense_k, self._sparse_k, self._fused_k = dense_k, sparse_k, fused_k
        self._lock = threading.RLock()
        self._store = Chroma(
            collection_name="chunks",
            embedding_function=embeddings,
            persist_directory=persist_dir,
            collection_metadata={"hnsw:space": "cosine"},
        )
        self._retriever: HybridRetriever | None = None
        self._rebuild()

    # -- reads ---------------------------------------------------------------
    def chunks(self) -> list[Document]:
        raw = self._store.get(include=["documents", "metadatas"])
        return [
            Document(page_content=text, metadata=meta)
            for text, meta in zip(raw["documents"], raw["metadatas"], strict=True)
        ]

    def documents(self) -> list[DocumentInfo]:
        raw = self._store.get(include=["metadatas"])
        counts = Counter(m["doc_id"] for m in raw["metadatas"])
        names = {m["doc_id"]: m for m in raw["metadatas"]}
        return sorted(
            (
                DocumentInfo(
                    id=doc_id, name=names[doc_id]["doc_name"], chunks=n, seeded=bool(names[doc_id].get("seeded"))
                )
                for doc_id, n in counts.items()
            ),
            key=lambda d: (not d.seeded, d.name.lower()),
        )

    def has_document(self, doc_id: str) -> bool:
        return bool(self._store.get(where={"doc_id": doc_id}, limit=1)["ids"])

    def search(self, query: str) -> list[Document]:
        retriever = self._retriever
        return retriever.invoke(query) if retriever else []

    # -- writes --------------------------------------------------------------
    def add(self, chunks: list[Document]) -> None:
        with self._lock:
            self._store.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])
            self._rebuild()

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            ids = self._store.get(where={"doc_id": doc_id})["ids"]
            if not ids:
                return False
            self._store.delete(ids=ids)
            self._rebuild()
            return True

    # -- internals -----------------------------------------------------------
    def _rebuild(self) -> None:
        chunks = self.chunks()
        if not chunks:
            self._retriever = None
            return
        self._retriever = HybridRetriever(
            dense=self._store.as_retriever(search_kwargs={"k": self._dense_k}),
            sparse=BM25ChunkRetriever(docs=chunks, k=self._sparse_k),
            top_k=self._fused_k,
        )
