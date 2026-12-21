"""Turn uploaded bytes into LangChain `Document`s (one per PDF page, one per text file)."""

import io
import re
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PyPdfError

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".txt", ".md"})


class IngestError(ValueError):
    """The file cannot be turned into searchable text."""


def clean_text(text: str) -> str:
    """Repair common PDF extraction artefacts without touching paragraph structure."""
    text = text.replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _load_pdf(data: bytes) -> list[Document]:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise IngestError("Encrypted PDFs are not supported.")
        pages = [
            Document(page_content=clean_text(page.extract_text() or ""), metadata={"page": i + 1})
            for i, page in enumerate(reader.pages)
        ]
    except PyPdfError as exc:
        raise IngestError(f"Could not read PDF: {exc}") from exc

    pages = [p for p in pages if p.page_content]
    if not pages:
        raise IngestError("No extractable text found (is this a scanned PDF?).")
    return pages


def load_document(filename: str, data: bytes) -> list[Document]:
    """Load a supported file. Raises `IngestError` for unsupported or unreadable input."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise IngestError(f"Unsupported file type '{ext}'. Use PDF, Markdown or plain text.")
    if ext == ".pdf":
        return _load_pdf(data)

    text = clean_text(data.decode("utf-8", errors="replace"))
    if not text:
        raise IngestError("The file is empty.")
    return [Document(page_content=text, metadata={"format": ext.lstrip(".")})]
