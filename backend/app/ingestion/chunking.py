"""Structure-aware chunking.

Strategy
--------
1. Markdown is first split on headings so a chunk never straddles two sections, and
   the heading path ("Leave › Parental leave") is kept as metadata.
2. Each section / PDF page is then split recursively (paragraph -> line -> sentence
   -> word) to a target size with overlap.
3. Every chunk is prefixed with a one-line *context header* (document › section).
   Both the embedding and the BM25 index see it, so a chunk that only says
   "The limit is 500." still knows what it is a limit *of*.
"""

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

MIN_CHUNK_CHARS = 40
_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]
_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _section_path(metadata: dict) -> str | None:
    parts = [metadata[key] for key in ("h1", "h2", "h3") if metadata.get(key)]
    return " › ".join(parts) or None


def _split_markdown(page: Document) -> list[Document]:
    splitter = MarkdownHeaderTextSplitter(_HEADERS, strip_headers=False)
    sections = splitter.split_text(page.page_content)
    return [
        Document(page_content=s.page_content, metadata={**page.metadata, "section": _section_path(s.metadata)})
        for s in sections
    ]


def chunk_documents(
    pages: list[Document],
    *,
    doc_id: str,
    doc_name: str,
    chunk_size: int,
    chunk_overlap: int,
    extra_metadata: dict | None = None,
) -> list[Document]:
    """Split loaded pages into retrieval chunks with stable ids and rich metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=_SEPARATORS
    )

    sections: list[Document] = []
    for page in pages:
        if page.metadata.get("format") == "md":
            sections.extend(_split_markdown(page))
        else:
            sections.append(page)

    chunks: list[Document] = []
    for piece in splitter.split_documents(sections):
        body = piece.page_content.strip()
        if len(body) < MIN_CHUNK_CHARS:
            continue

        section = piece.metadata.get("section")
        header = f"{doc_name} › {section}" if section else doc_name
        index = len(chunks)

        metadata = {
            "doc_id": doc_id,
            "doc_name": doc_name,
            "chunk_id": f"{doc_id}:{index}",
            "chunk_index": index,
            "header": header,
            **(extra_metadata or {}),
        }
        if section:
            metadata["section"] = section
        if (page_no := piece.metadata.get("page")) is not None:
            metadata["page"] = page_no

        chunks.append(Document(page_content=f"{header}\n{body}", metadata=metadata))
    return chunks


def chunk_body(chunk: Document) -> str:
    """The chunk text without its context header (what we show to users)."""
    header = chunk.metadata.get("header", "")
    text = chunk.page_content
    return text[len(header) + 1 :] if header and text.startswith(header) else text
