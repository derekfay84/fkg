# ./core/canonicalize/rules.py
"""
Deterministic proposals for the semantic layer.

Two kinds of output, both as `Proposal`s a judge can accept or overturn:

  same      surface variants of one concept
              - orthographic: dashes, hyphen vs space, possessive 's,
                lemmatizer slips (a shared surface form: 'species' under
                keys 'specie' and 'species')
              - inversions produced by prep_nouns: 'charge of ion' ~ 'ion charge'
              - abbreviations defined in the text: 'Gibbs free energy (G)'
  broader   head-noun hypotheses for a taxonomy skeleton:
              'ionic bond' -> broader 'bond' when 'bond' is itself a concept

Rule decisions for `same` are applied directly; `broader` proposals are
hypotheses (lower confidence) that an LLM judge can confirm or reject.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from core.aggregate import ConceptCandidate, candidate_key
from core.schema import Segment

_DASHES = re.compile(r"[‐-―\-]")
_POSS = re.compile(r"'s\b|'\b")


@dataclass(frozen=True)
class Proposal:
    a: str                     # candidate key
    b: str                     # candidate key
    hypothesis: str            # "same" | "broader"  (broader: a is narrower, b is broader)
    rule: str                  # which rule proposed it
    confidence: float
    evidence: Tuple[str, ...] = ()


def variant_key(key: str) -> str:
    """Collapse orthographic variation: dashes and spaces, possessives."""
    k = _POSS.sub("", key)
    k = _DASHES.sub(" ", k)
    return re.sub(r"\s+", " ", k).strip()


def orthographic_variants(cands: Sequence[ConceptCandidate]) -> List[Proposal]:
    out: List[Proposal] = []
    groups: Dict[str, List[str]] = defaultdict(list)
    for c in cands:
        groups[variant_key(c.key)].append(c.key)
    for vk, keys in groups.items():
        for k in keys[1:]:
            out.append(Proposal(keys[0], k, "same", "orthographic", 0.98, (vk,)))

    by_surface: Dict[str, List[str]] = defaultdict(list)
    for c in cands:
        for s in c.surfaces:
            by_surface[candidate_key(s)].append(c.key)
    for s, keys in by_surface.items():
        keys = sorted(set(keys))
        for k in keys[1:]:
            out.append(Proposal(keys[0], k, "same", "shared-surface", 0.95, (s,)))
    return out


def inversions(cands: Sequence[ConceptCandidate]) -> List[Proposal]:
    keys = {c.key for c in cands}
    out = []
    for k in keys:
        parts = k.split(" of ")
        if len(parts) == 2 and parts[0] and parts[1]:
            inv = f"{parts[1]} {parts[0]}"
            if inv in keys:
                out.append(Proposal(k, inv, "same", "inversion", 0.9, (k, inv)))
    return out


_ABBR = re.compile(r"\(\s*([A-Za-zΔ][A-Za-z0-9Δ°]{0,9})\s*\)")


def _initials_match(words: List[str], abbr: str) -> int:
    """
    Schwartz-Hearst-style short-form match: return how many trailing words
    form the long form, or 0. Letters of the abbreviation must appear in order,
    with the first letter starting a word.
    """
    a = [ch.lower() for ch in abbr if ch.isalnum()]
    if not a:
        return 0
    text = " ".join(words).lower()
    i, j = len(a) - 1, len(text) - 1
    while i >= 0:
        while j >= 0 and (text[j] != a[i] or (i == 0 and j > 0 and text[j - 1].isalnum())):
            j -= 1
        if j < 0:
            return 0
        i, j = i - 1, j - 1
    start = j + 1
    n_words = len(text[start:].split())
    return n_words if 0 < n_words <= min(len(a) + 4, len(words)) else 0


def _looks_abbreviated(abbr: str) -> bool:
    """Short forms carry a capital, digit or symbol ('mL', 'IUPAC', 'E°'), or are very short ('kg', 'cal')."""
    if len(abbr) < 2 and not abbr.isupper():
        return False
    return len(abbr) <= 3 or any(ch.isupper() or ch.isdigit() or not ch.isascii() for ch in abbr)


def abbreviations(cands: Sequence[ConceptCandidate], segments: Iterable[Segment]) -> List[Proposal]:
    keys = {c.key for c in cands}
    seen: Set[Tuple[str, str]] = set()
    out = []
    for seg in segments:
        for m in _ABBR.finditer(seg.text):
            abbr = m.group(1)
            if not _looks_abbreviated(abbr):
                continue
            words = re.findall(r"[\w’'-]+", seg.text[: m.start()])[-12:]
            n = _initials_match(words, abbr)
            if not n:
                continue
            long_key = candidate_key(" ".join(words[-n:]))
            if len(abbr) * 2 > len(long_key):
                continue   # "molecules (moles)" is a gloss, not an abbreviation
            # the candidate key is lemmatized; accept the long form or its last-word-singular
            for lk in (long_key, long_key[:-1] if long_key.endswith("s") else long_key):
                ak = candidate_key(abbr)
                if lk in keys and ak in keys and lk != ak and (lk, ak) not in seen:
                    seen.add((lk, ak))
                    out.append(Proposal(lk, ak, "same", "abbreviation", 0.9, (seg.id,)))
                    break
    return out


def head_hypotheses(cands: Sequence[ConceptCandidate], max_per_head: int = 200) -> List[Proposal]:
    """'ionic bond' -> broader 'bond' when the head noun is itself a candidate."""
    keys = {c.key for c in cands}
    out, per_head = [], defaultdict(int)
    for c in sorted(cands, key=lambda c: -c.freq):
        toks = c.key.split()
        if len(toks) < 2 or " of " in f" {c.key} ":
            continue
        head = toks[-1]
        # prefer the longest proper suffix that is a concept: 'covalent bond' for 'polar covalent bond'
        for i in range(1, len(toks)):
            parent = " ".join(toks[i:])
            if parent in keys:
                if per_head[parent] < max_per_head:
                    per_head[parent] += 1
                    out.append(Proposal(c.key, parent, "broader", "head-noun", 0.6, (head,)))
                break
    return out
