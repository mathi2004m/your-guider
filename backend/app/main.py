"""FastAPI application: JSON API under /api, the built React app served from /."""

import logging
import os
from contextlib import asynccontextmanager

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # silence ChromaDB telemetry

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from app.config import Settings, get_settings  # noqa: E402
from app.generation.llm import llm_label  # noqa: E402
from app.ingestion.loaders import IngestError  # noqa: E402
from app.ratelimit import RateLimiter  # noqa: E402
from app.schemas import ChatRequest, ChatResponse, DocumentInfo, HealthResponse  # noqa: E402
from app.services.rag import LlmUnavailableError, ProtectedDocumentError, QuotaError, RagService  # noqa: E402

logger = logging.getLogger("app")


def create_app(settings: Settings | None = None, rag: RagService | None = None) -> FastAPI:
    """App factory. Pass `rag` to inject a service (used by tests); otherwise it is built at startup."""
    settings = settings or get_settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if rag is None:
            from app.bootstrap import build_service

            app.state.rag = build_service(settings)
        else:
            app.state.rag = rag
        yield

    app = FastAPI(title="Hybrid RAG", version="1.0.0", lifespan=lifespan)
    api = APIRouter(prefix="/api")
    chat_limiter = RateLimiter(settings.chat_rate_per_minute)

    def get_rag(request: Request) -> RagService:
        return request.app.state.rag

    @api.get("/health", response_model=HealthResponse)
    def health(service: RagService = Depends(get_rag)) -> HealthResponse:
        docs, chunks = service.stats()
        return HealthResponse(
            status="ok",
            llm=llm_label(settings),
            llm_ready=service.llm_ready,
            documents=docs,
            chunks=chunks,
            uploads_enabled=settings.allow_uploads,
        )

    @api.get("/documents", response_model=list[DocumentInfo])
    def list_documents(service: RagService = Depends(get_rag)) -> list[DocumentInfo]:
        return service.documents()

    @api.post("/documents", response_model=DocumentInfo, status_code=201)
    def upload_document(file: UploadFile, service: RagService = Depends(get_rag)) -> DocumentInfo:
        if not settings.allow_uploads:
            raise HTTPException(403, "Uploads are disabled on this deployment.")
        limit = settings.max_upload_mb * 1024 * 1024
        data = file.file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB.")
        try:
            return service.ingest(file.filename or "upload", data)
        except QuotaError as exc:
            raise HTTPException(409, str(exc)) from exc
        except IngestError as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.delete("/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: str, service: RagService = Depends(get_rag)) -> None:
        if not settings.allow_uploads:
            raise HTTPException(403, "Deleting is disabled on this deployment.")
        try:
            found = service.delete(doc_id)
        except ProtectedDocumentError as exc:
            raise HTTPException(403, "Sample documents cannot be deleted.") from exc
        if not found:
            raise HTTPException(404, "Document not found.")

    @api.post("/chat", response_model=ChatResponse, dependencies=[Depends(chat_limiter)])
    def chat(body: ChatRequest, service: RagService = Depends(get_rag)) -> ChatResponse:
        try:
            return service.ask(body.question, body.history)
        except LlmUnavailableError as exc:
            raise HTTPException(503, str(exc)) from exc
        except Exception as exc:
            logger.exception("Chat request failed")
            raise HTTPException(502, "The language model request failed. Please try again.") from exc

    app.include_router(api)
    if settings.static_dir.is_dir():
        app.mount("/", StaticFiles(directory=settings.static_dir, html=True), name="web")
    return app


app = create_app()
