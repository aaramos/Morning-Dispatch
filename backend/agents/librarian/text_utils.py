from __future__ import annotations

import re

from backend.agents.librarian.articles import ArticleFetchResult


def keyword_set(text: str) -> set[str]:
    return {word for word in tokens(text) if word not in STOPWORDS and len(word) > 1}


def porter_stem(word: str) -> str:
    """Pure-Python Porter stemmer (Martin Porter, 1980). No external deps."""
    if len(word) <= 2:
        return word
    word = _porter_step1a(word)
    word = _porter_step1b(word)
    word = _porter_step1c(word)
    word = _porter_step2(word)
    word = _porter_step3(word)
    word = _porter_step4(word)
    word = _porter_step5a(word)
    word = _porter_step5b(word)
    return word


def _porter_cons(word: str, i: int) -> bool:
    ch = word[i]
    if ch in "aeiou":
        return False
    if ch == "y":
        return i == 0 or not _porter_cons(word, i - 1)
    return True


def _porter_measure(word: str) -> int:
    """Compute the Porter 'm' measure (number of VC sequences)."""
    n = 0
    i = 0
    L = len(word)
    while i < L:
        if not _porter_cons(word, i):
            i += 1
            while i < L and not _porter_cons(word, i):
                i += 1
            if i < L:
                n += 1
                while i < L and _porter_cons(word, i):
                    i += 1
        else:
            i += 1
    return n


def _porter_has_vowel(word: str) -> bool:
    return any(not _porter_cons(word, i) for i in range(len(word)))


def _porter_ends(word: str, suffix: str) -> bool:
    return word.endswith(suffix)


def _porter_ends_double_cons(word: str) -> bool:
    return len(word) >= 2 and word[-1] == word[-2] and _porter_cons(word, -1)


def _porter_cvc(word: str) -> bool:
    """True if word ends in consonant-vowel-consonant and final c is not w/x/y."""
    if len(word) < 3:
        return False
    if not _porter_cons(word, -1) or _porter_cons(word, -2) or not _porter_cons(word, -3):
        return False
    return word[-1] not in "wxy"


def _porter_replace(word: str, suffix: str, repl: str, measure: int | None = None) -> str:
    if not _porter_ends(word, suffix):
        return word
    stem = word[: -len(suffix)]
    if measure is not None and _porter_measure(stem) <= measure:
        return word
    return stem + repl


def _porter_step1a(word: str) -> str:
    if _porter_ends(word, "sses"):
        return word[:-2]
    if _porter_ends(word, "ies"):
        return word[:-2]
    if _porter_ends(word, "ss"):
        return word
    if _porter_ends(word, "s"):
        return word[:-1]
    return word


def _porter_step1b(word: str) -> str:
    if _porter_ends(word, "eed"):
        stem = word[:-3]
        if _porter_measure(stem) > 0:
            return stem + "ee"
        return word
    if _porter_ends(word, "ed"):
        stem = word[:-2]
        if _porter_has_vowel(stem):
            return _porter_step1b_after(stem)
        return word
    if _porter_ends(word, "ing"):
        stem = word[:-3]
        if _porter_has_vowel(stem):
            return _porter_step1b_after(stem)
        return word
    return word


def _porter_step1b_after(stem: str) -> str:
    if _porter_ends(stem, "at") or _porter_ends(stem, "bl") or _porter_ends(stem, "iz"):
        return stem + "e"
    if _porter_ends_double_cons(stem) and stem[-1] not in "lsz":
        return stem[:-1]
    if _porter_measure(stem) == 1 and _porter_cvc(stem):
        return stem + "e"
    return stem


def _porter_step1c(word: str) -> str:
    if _porter_ends(word, "y") and _porter_has_vowel(word[:-1]):
        return word[:-1] + "i"
    return word


def _porter_step2(word: str) -> str:
    rules = {
        "ational": "ate", "tional": "tion", "enci": "ence", "anci": "ance",
        "izer": "ize", "abli": "able", "alli": "al", "entli": "ent",
        "eli": "e", "ousli": "ous", "ization": "ize", "ation": "ate",
        "ator": "ate", "alism": "al", "iveness": "ive", "fulness": "ful",
        "ousness": "ous", "aliti": "al", "iviti": "ive", "biliti": "ble",
        "logi": "log",
    }
    for suffix, repl in rules.items():
        if _porter_ends(word, suffix):
            stem = word[: -len(suffix)]
            if _porter_measure(stem) > 0:
                return stem + repl
            return word
    return word


def _porter_step3(word: str) -> str:
    rules = {
        "icate": "ic", "ative": "", "alize": "al", "iciti": "ic",
        "ical": "ic", "ful": "", "ness": "",
    }
    for suffix, repl in rules.items():
        if _porter_ends(word, suffix):
            stem = word[: -len(suffix)]
            if _porter_measure(stem) > 0:
                return stem + repl
            return word
    return word


def _porter_step4(word: str) -> str:
    suffixes = (
        "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement",
        "ment", "ent", "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
    )
    for suffix in suffixes:
        if _porter_ends(word, suffix):
            stem = word[: -len(suffix)]
            if _porter_measure(stem) > 1:
                if suffix == "ion" and stem[-1] not in "st":
                    return word
                return stem
            return word
    return word


def _porter_step5a(word: str) -> str:
    if _porter_ends(word, "e"):
        stem = word[:-1]
        m = _porter_measure(stem)
        if m > 1 or (m == 1 and not _porter_cvc(stem)):
            return stem
    return word


def _porter_step5b(word: str) -> str:
    if _porter_measure(word) > 1 and _porter_ends_double_cons(word) and word[-1] == "l":
        return word[:-1]
    return word


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z][a-z0-9']+", text.lower())


def fallback_text(result: ArticleFetchResult) -> str:
    metadata = result.payload.metadata or {}
    return " ".join(
        str(value)
        for value in (
            metadata.get("link_text"),
            metadata.get("title"),
            metadata.get("parent_subject"),
            metadata.get("subject"),
            result.original_url,
        )
        if value
    )


STOPWORDS = {
    "about",
    "after",
    "again",
    "also",
    "and",
    "are",
    "because",
    "been",
    "being",
    "but",
    "can",
    "could",
    "from",
    "had",
    "has",
    "have",
    "how",
    "into",
    "its",
    "more",
    "new",
    "not",
    "now",
    "only",
    "our",
    "out",
    "over",
    "said",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "through",
    "today",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "with",
    "would",
    "you",
    "your",
}
