from app.generation.citations import split_claims, verify_answer
from tests.conftest import HashEmbeddings

PASSAGES = [
    "Employees accrue 1.5 vacation days per month. Unused vacation days carry over up to 10 days.",
    "Expense claims must be submitted within 30 days with a receipt attached.",
]
embed = HashEmbeddings().embed_documents


def check(answer: str):
    return verify_answer(answer, PASSAGES, embed)


def test_faithful_cited_claim_is_verified():
    v = check("Employees accrue 1.5 vacation days per month [1].")
    assert v.grounded and v.verified_ids == {1} and not v.warnings


def test_altered_number_is_caught():
    v = check("Employees accrue 3 vacation days per month [1].")
    assert not v.grounded and v.unsupported == 1 and not v.verified_ids


def test_fabricated_claim_with_real_citation_is_caught():
    v = check("The company provides free lunch every Friday for all staff [1].")
    assert not v.grounded and "could not be verified" in v.warnings[0]


def test_nonexistent_citation_is_removed_and_reported():
    v = check("Employees accrue 1.5 vacation days per month [1][7].")
    assert "[7]" not in v.answer and v.invalid_ids == {7} and v.grounded
    assert any("not provided" in w for w in v.warnings)


def test_uncited_statements_are_flagged_but_do_not_break_grounding():
    v = check("Expense claims must be submitted within 30 days [2]. Most employees find this process easy.")
    assert v.grounded and v.uncited == 1


def test_citation_to_wrong_passage_fails():
    v = check("Expense claims must be submitted within 30 days with a receipt [1].")
    assert not v.grounded


def test_multiple_citations_and_stranded_marker():
    v = check("Claims need a receipt and must be filed within 30 days. [2]")
    assert v.grounded and v.cited_ids == {2}


def test_split_claims_handles_bullets_and_decimals():
    assert split_claims("- Accrues 1.5 days [1]\n- Carry over 10 days [1]") == [
        "Accrues 1.5 days [1]",
        "Carry over 10 days [1]",
    ]


def test_short_fragments_are_ignored():
    v = check("Sure. Employees accrue 1.5 vacation days per month [1].")
    assert v.uncited == 0 and v.grounded
