"""Tiny text helpers shared by BM25 retrieval and citation verification."""

import re

_WORD = re.compile(r"[a-z0-9]+")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")

STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being it its this
    that these those there their they them he she we you your our not no so than then too very can will would
    should could may might must do does did have has had which who whom whose what when where why how about into
    over under per also any all each other such only own same both more most some""".split()
)


def stem(token: str) -> str:
    """Very light plural stemming; good enough for lexical overlap checks."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lower-cased, lightly stemmed word tokens (used to build the BM25 index)."""
    return [stem(t) for t in _WORD.findall(text.lower())]


def content_tokens(text: str) -> set[str]:
    """Distinct meaningful words: no stopwords, no bare digits."""
    return {t for t in tokenize(text) if t not in STOPWORDS and not t.isdigit()}


def numbers(text: str) -> set[str]:
    """Numeric literals in the text, normalised (thousands separators removed)."""
    return {n.replace(",", "") for n in _NUMBER.findall(text)}
