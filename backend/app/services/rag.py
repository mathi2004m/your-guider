"""The RAG pipeline: ingest -> hybrid retrieve -> rerank -> gate -> generate -> verify."""

import hashlib
import logging
import time

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser

from app.config import Settings
from app.generation.citations import verify_answer
from app.generation.prompts import ANSWER_PROMPT, NOT_FOUND, REWRITE_PROMPT, format_context
from app.ingestion.chunking import chunk_body, chunk_documents
from app.ingestion.loaders import IngestError, load_document
from app.retrieval.knowledge_base import KnowledgeBase
from app.retrieval.reranker import Reranker
from app.schemas import ChatResponse, ChatTurn, Citation, DocumentInfo

logger = logging.getLogger(__name__)

SNIPPET_CHARS = 420
HISTORY_TURNS = 6


class QuotaError(IngestError):
    """A limit on the number of user-uploaded documents was reached."""


class ProtectedDocumentError(Exception):
    """Sample documents cannot be deleted."""


class LlmUnavailableError(Exception):
    """No chat model is configured (missing API key)."""


def _snippet(doc: Document) -> str:
    """Readable preview of a chunk: no markdown heading lines, whitespace collapsed."""
    lines = chunk_body(doc).splitlines()
    body = [ln for ln in lines if not ln.lstrip().startswith("#")] or lines
    text = " ".join(" ".join(body).split())
    if len(text) <= SNIPPET_CHARS:
        return text
    return text[:SNIPPET_CHARS].rsplit(" ", 1)[0] + "…"


class RagService:
    def __init__(
        self,
        kb: KnowledgeBase,
        reranker: Reranker,
        llm: BaseChatModel | None,
        settings: Settings,
    ) -> None:
        self._kb = kb
        self._reranker = reranker
        self._settings = settings
        parser = StrOutputParser()
        self._answer_chain = ANSWER_PROMPT | llm | parser if llm else None
        self._rewrite_chain = REWRITE_PROMPT | llm | parser if llm else None

    # -- documents -----------------------------------------------------------
    @property
    def embeddings(self) -> Embeddings:
        return self._kb.embeddings

    @property
    def llm_ready(self) -> bool:
        return self._answer_chain is not None

    def documents(self) -> list[DocumentInfo]:
        return self._kb.documents()

    def stats(self) -> tuple[int, int]:
        docs = self._kb.documents()
        return len(docs), sum(d.chunks for d in docs)

    def ingest(self, filename: str, data: bytes, *, seeded: bool = False) -> DocumentInfo:
        doc_id = hashlib.sha256(data).hexdigest()[:12]
        existing = next((d for d in self._kb.documents() if d.id == doc_id), None)
        if existing:
            return existing

        if not seeded:
            uploads = sum(1 for d in self._kb.documents() if not d.seeded)
            if uploads >= self._settings.max_user_documents:
                raise QuotaError(f"Upload limit reached ({self._settings.max_user_documents} documents). Delete one first.")

        pages = load_document(filename, data)
        chunks = chunk_documents(
            pages,
            doc_id=doc_id,
            doc_name=filename,
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
            extra_metadata={"seeded": seeded},
        )
        if not chunks:
            raise IngestError("The document is too short to index.")
        self._kb.add(chunks)
        return DocumentInfo(id=doc_id, name=filename, chunks=len(chunks), seeded=seeded)

    def delete(self, doc_id: str) -> bool:
        info = next((d for d in self._kb.documents() if d.id == doc_id), None)
        if info is None:
            return False
        if info.seeded:
            raise ProtectedDocumentError(info.name)
        return self._kb.delete(doc_id)

    # -- question answering --------------------------------------------------
    def ask(self, question: str, history: list[ChatTurn] | None = None) -> ChatResponse:
        if self._answer_chain is None:
            raise LlmUnavailableError("No LLM is configured. Set the provider's API key (e.g. GROQ_API_KEY).")

        started = time.perf_counter()
        standalone = self._standalone_question(question, history or [])

        candidates = self._kb.search(standalone)
        ranked = self._reranker.rerank(standalone, candidates, self._settings.rerank_top_n)
        passages = [d for d in ranked if d.metadata["rerank_score"] >= self._settings.min_rerank_score]

        # Gate: nothing relevant retrieved -> refuse without spending an LLM call.
        if not passages:
            return self._respond_not_found(question, standalone, started)

        answer = self._answer_chain.invoke({"context": format_context(passages), "question": standalone}).strip()
        if NOT_FOUND.lower().rstrip(".") in answer.lower():
            return self._respond_not_found(question, standalone, started)

        check = verify_answer(
            answer,
            [d.page_content for d in passages],
            self.embeddings.embed_documents,
            lexical_min=self._settings.lexical_min,
            semantic_min=self._settings.semantic_min,
        )
        citations = [
            Citation(
                id=number,
                doc_id=doc.metadata["doc_id"],
                doc_name=doc.metadata["doc_name"],
                page=doc.metadata.get("page"),
                section=doc.metadata.get("section"),
                snippet=_snippet(doc),
                cited=number in check.cited_ids,
                verified=number in check.verified_ids,
                support=round(check.scores.get(number, 0.0), 2),
                dense_rank=doc.metadata.get("dense_rank"),
                sparse_rank=doc.metadata.get("sparse_rank"),
                rerank_score=round(doc.metadata["rerank_score"], 3),
            )
            for number, doc in enumerate(passages, start=1)
        ]
        return ChatResponse(
            status="answered",
            answer=check.answer,
            grounded=check.grounded,
            citations=citations,
            warnings=check.warnings,
            standalone_question=standalone if standalone != question else None,
            latency_ms=self._elapsed_ms(started),
        )

    # -- helpers -------------------------------------------------------------
    def _standalone_question(self, question: str, history: list[ChatTurn]) -> str:
        if not history or self._rewrite_chain is None:
            return question
        transcript = "\n".join(f"{t.role}: {t.content}" for t in history[-HISTORY_TURNS:])
        try:
            rewritten = self._rewrite_chain.invoke({"history": transcript, "question": question}).strip()
        except Exception:  # a failed rewrite must not fail the request
            logger.exception("Question rewrite failed; using the original question")
            return question
        return rewritten or question

    def _respond_not_found(self, question: str, standalone: str, started: float) -> ChatResponse:
        return ChatResponse(
            status="not_found",
            answer=NOT_FOUND,
            grounded=True,
            citations=[],
            standalone_question=standalone if standalone != question else None,
            latency_ms=self._elapsed_ms(started),
        )

    @staticmethod
    def _elapsed_ms(started: float) -> int:
        return int((time.perf_counter() - started) * 1000)
