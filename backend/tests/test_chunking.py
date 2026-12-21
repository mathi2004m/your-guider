from langchain_core.documents import Document

from app.ingestion.chunking import chunk_body, chunk_documents
from app.ingestion.loaders import IngestError, clean_text, load_document

import pytest

MD = Document(
    page_content="# Policy\n\n## Leave\n\nEmployees get 24 days of annual leave each year, accrued monthly.\n\n"
    "## Expenses\n\nClaims must be filed within 30 days of the purchase date with a receipt.",
    metadata={"format": "md"},
)


def _chunk(pages, size=900):
    return chunk_documents(pages, doc_id="abc123", doc_name="policy.md", chunk_size=size, chunk_overlap=0)


def test_markdown_sections_never_mix():
    chunks = _chunk([MD])
    assert {c.metadata["section"] for c in chunks} == {"Policy › Leave", "Policy › Expenses"}
    leave = next(c for c in chunks if "annual leave" in c.page_content)
    assert "Expenses" not in chunk_body(leave) and "30 days" not in leave.page_content


def test_context_header_is_prefixed_and_stripped_for_display():
    chunk = _chunk([MD])[0]
    assert chunk.page_content.startswith("policy.md › Policy")
    assert not chunk_body(chunk).startswith("policy.md")


def test_ids_are_stable_and_sequential():
    ids = [c.metadata["chunk_id"] for c in _chunk([MD])]
    assert ids == [f"abc123:{i}" for i in range(len(ids))]


def test_long_text_is_split_with_page_metadata():
    page = Document(page_content=("Sentence number one about refunds. " * 60), metadata={"page": 7})
    chunks = _chunk([page], size=300)
    assert len(chunks) > 3 and all(c.metadata["page"] == 7 for c in chunks)
    assert all(len(chunk_body(c)) <= 300 for c in chunks)


def test_tiny_fragments_are_dropped():
    assert _chunk([Document(page_content="Too short.", metadata={})]) == []


def test_clean_text_rejoins_hyphenated_words():
    assert clean_text("recon-\nciliation   process") == "reconciliation process"


def test_loader_rejects_bad_input():
    with pytest.raises(IngestError):
        load_document("malware.exe", b"x")
    with pytest.raises(IngestError):
        load_document("empty.txt", b"   ")
    with pytest.raises(IngestError):
        load_document("broken.pdf", b"not a pdf")
