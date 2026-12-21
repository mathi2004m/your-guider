from langchain_core.documents import Document

from app.retrieval.bm25 import BM25ChunkRetriever
from app.retrieval.hybrid import reciprocal_rank_fusion


def doc(cid: str, text: str = "x") -> Document:
    return Document(page_content=text, metadata={"chunk_id": cid})


def test_rrf_rewards_agreement_between_retrievers():
    dense = [doc("a"), doc("b"), doc("c")]
    sparse = [doc("c"), doc("b"), doc("d")]
    fused = reciprocal_rank_fusion(dense, sparse)
    order = [d.metadata["chunk_id"] for d in fused]
    assert set(order[:2]) == {"b", "c"}  # present in both lists beats rank-1 in only one
    assert set(order) == {"a", "b", "c", "d"}


def test_rrf_records_rank_provenance_without_mutating_inputs():
    dense, sparse = [doc("a")], [doc("z"), doc("a")]
    fused = {d.metadata["chunk_id"]: d for d in reciprocal_rank_fusion(dense, sparse)}
    assert fused["a"].metadata["dense_rank"] == 1 and fused["a"].metadata["sparse_rank"] == 2
    assert fused["z"].metadata["sparse_rank"] == 1 and "dense_rank" not in fused["z"].metadata
    assert "dense_rank" not in dense[0].metadata


def test_bm25_finds_exact_identifiers_and_ignores_non_matches():
    docs = [doc("1", "Passwords policy POL-4471 requires 14 characters"), doc("2", "Lunch menu for Friday")]
    retriever = BM25ChunkRetriever(docs=docs, k=5)
    hits = retriever.invoke("POL-4471")
    assert [d.metadata["chunk_id"] for d in hits] == ["1"]
    assert retriever.invoke("zebra") == []  # zero-score docs are dropped, not returned as noise


def test_bm25_handles_empty_corpus():
    assert BM25ChunkRetriever(docs=[], k=5).invoke("anything") == []


def test_knowledge_base_hybrid_search_and_delete(make_service):
    service = make_service(["unused"])
    kb = service._kb  # noqa: SLF001 - white-box test
    hits = kb.search("Which error means the payments gateway timed out? ERR-5021")
    assert hits and "ERR-5021" in hits[0].page_content
    assert hits[0].metadata["sparse_rank"] == 1

    docs = kb.documents()
    assert len(docs) == 3 and all(d.seeded for d in docs)
    victim = docs[0]
    assert kb.delete(victim.id) and len(kb.documents()) == 2
    assert not kb.delete(victim.id)
