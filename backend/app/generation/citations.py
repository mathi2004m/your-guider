"""Citation verification: check that what the model *cites* is what the sources *say*.

LLMs fail in three ways when asked to cite: they cite passage numbers that do not exist,
they attach a real number to a claim that passage never made, and they alter details
(figures, limits) while keeping the citation. Each cited statement is therefore checked
against the passages it cites:

* **Numbers** in the statement must appear in the cited text (catches "3 days" vs "5 days").
* **Lexical coverage**: share of the statement's content words present in the cited text.
* **Semantic similarity**: embedding cosine, which accepts faithful paraphrases.

A statement is *supported* when its numbers check out and either score clears its threshold.
This is a fast, deterministic guard, not an entailment proof; an NLI model or LLM judge can
replace `_score_claim` without touching the rest of the pipeline.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from app.text import content_tokens, numbers

CITE_RE = re.compile(r"\[(\d{1,2})\]")
_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
MIN_CLAIM_WORDS = 3  # shorter fragments ("Yes.", headings) are not checked
CONTRIBUTION_MIN = 0.3  # a cited passage must individually contribute at least this much

Embedder = Callable[[list[str]], list[list[float]]]


@dataclass
class ClaimCheck:
    text: str
    cited: list[int]
    supported: bool
    score: float


@dataclass
class Verification:
    answer: str  # with references to non-existent passages removed
    claims: list[ClaimCheck] = field(default_factory=list)
    cited_ids: set[int] = field(default_factory=set)
    verified_ids: set[int] = field(default_factory=set)
    scores: dict[int, float] = field(default_factory=dict)
    invalid_ids: set[int] = field(default_factory=set)

    @property
    def unsupported(self) -> int:
        return sum(1 for c in self.claims if c.cited and not c.supported)

    @property
    def uncited(self) -> int:
        return sum(1 for c in self.claims if not c.cited)

    @property
    def grounded(self) -> bool:
        cited = [c for c in self.claims if c.cited]
        return bool(cited) and all(c.supported for c in cited)

    @property
    def warnings(self) -> list[str]:
        notes = []
        if self.invalid_ids:
            notes.append("Removed references to passages that were not provided.")
        if self.unsupported:
            notes.append(f"{self.unsupported} cited statement(s) could not be verified against the sources.")
        if self.uncited:
            notes.append(f"{self.uncited} statement(s) carry no citation.")
        return notes


def split_claims(text: str) -> list[str]:
    """Split an answer into sentences/bullets; a citation stranded after the full stop
    ("... days. [1]") is re-attached to the sentence before it."""
    claims: list[str] = []
    for part in _SPLIT_RE.split(text):
        part = _BULLET_RE.sub("", part).strip()
        if not part:
            continue
        if claims and not CITE_RE.sub("", part).strip(" .,;"):
            claims[-1] += f" {part}"
        else:
            claims.append(part)
    return claims


def _coverage(claim_words: set[str], source_words: set[str]) -> float:
    return len(claim_words & source_words) / len(claim_words) if claim_words else 1.0


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / denom if denom else 0.0


def verify_answer(
    answer: str,
    passages: list[str],
    embed: Embedder,
    *,
    lexical_min: float = 0.5,
    semantic_min: float = 0.72,
) -> Verification:
    """Verify every cited statement in `answer` against `passages` (1-indexed in the answer)."""
    valid = set(range(1, len(passages) + 1))
    invalid = {int(n) for n in CITE_RE.findall(answer)} - valid
    cleaned = CITE_RE.sub(lambda m: m.group(0) if int(m.group(1)) in valid else "", answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)

    result = Verification(answer=cleaned, invalid_ids=invalid)

    parsed = []
    for text in split_claims(cleaned):
        ids = sorted({int(n) for n in CITE_RE.findall(text)})
        bare = CITE_RE.sub("", text).strip()
        words = content_tokens(bare)
        if len(words) < MIN_CLAIM_WORDS and not numbers(bare):
            continue  # too short to be a checkable claim
        parsed.append((text, bare, ids, words))

    to_embed = [bare for _, bare, ids, _ in parsed if ids]
    cited_passages = sorted({i for _, _, ids, _ in parsed for i in ids})
    vectors: dict[str, np.ndarray] = {}
    if to_embed:
        keys = to_embed + [passages[i - 1] for i in cited_passages]
        for key, vec in zip(keys, embed(keys), strict=True):
            vectors[key] = np.asarray(vec, dtype=float)

    passage_words = {i: content_tokens(passages[i - 1]) for i in cited_passages}
    passage_nums = {i: numbers(passages[i - 1]) for i in cited_passages}

    for text, bare, ids, words in parsed:
        if not ids:
            result.claims.append(ClaimCheck(bare, [], supported=False, score=0.0))
            continue

        union_words = set().union(*(passage_words[i] for i in ids))
        union_nums = set().union(*(passage_nums[i] for i in ids))
        numbers_ok = numbers(bare) <= union_nums
        lexical = _coverage(words, union_words)
        claim_vec = vectors[bare]
        semantic = max(_cosine(claim_vec, vectors[passages[i - 1]]) for i in ids)

        supported = numbers_ok and (lexical >= lexical_min or semantic >= semantic_min)
        result.claims.append(ClaimCheck(bare, ids, supported, round(max(lexical, semantic), 2)))

        for i in ids:
            contribution = max(
                _coverage(words, passage_words[i]), _cosine(claim_vec, vectors[passages[i - 1]])
            )
            result.scores[i] = max(result.scores.get(i, 0.0), contribution if numbers_ok else 0.0)
            if supported and contribution >= CONTRIBUTION_MIN:
                result.verified_ids.add(i)
        result.cited_ids.update(ids)

    return result
