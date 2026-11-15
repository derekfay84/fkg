# ./core/aggregate/candidates.py
"""
Mentions -> domain-local concept candidates.

Groups every mention in one domain by a normalized lemma key and records the
evidence a canonicalizer (deterministic or LLM) will want:

    freq             mentions with this key
    seg_freq         segments containing it
    unit_freq        distinct larger units (e.g. OpenStax modules) containing it
    standalone_freq  mentions not nested inside a longer mention
    extractors       mention counts per extractor; max_agreement over mentions
    term_support     how often an author-tagged reference term has this key
    surfaces         surface forms with counts (label = most common)
    examples         a few (segment_id, start, end) evidence pointers

Filtering is policy-driven and conservative: a candidate is kept when it is
supported by a reference term, or reaches `min_extractor_agreement`. Nothing
here decides that two keys mean the same thing; that is canonicalization.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from core.eval.term_recall import normalize_term
from core.schema import CanonicalizationPolicy, Mention, Segment

_WS = re.compile(r"\s+")
_APOS = str.maketrans({"’": "'", "‘": "'"})
_HAS_ALPHA = re.compile(r"[a-z]")


def candidate_key(text: str) -> str:
    """Normalization shared by mentions and reference terms."""
    return _WS.sub(" ", text.lower().translate(_APOS)).strip()


class ConceptCandidate(BaseModel):
    domain_id: str
    key: str
    label: str
    n_tokens: int
    freq: int
    seg_freq: int
    unit_freq: int
    standalone_freq: int
    max_agreement: int
    extractors: Dict[str, int]
    term_support: int = 0
    surfaces: Dict[str, int] = Field(default_factory=dict)
    examples: List[Tuple[str, int, int]] = Field(default_factory=list)
    kept: bool = True
    drop_reason: Optional[str] = None


def _nested_flags(mentions: Sequence[Mention]) -> List[bool]:
    """True where a mention's span lies strictly inside another mention's span."""
    spans = [(m.start_char, m.end_char) for m in mentions]
    out = []
    for s, e in spans:
        out.append(any(s2 <= s and e <= e2 and (s2, e2) != (s, e) for s2, e2 in spans))
    return out


def aggregate(
    domain_id: str,
    segments: Sequence[Segment],
    mentions: Sequence[Sequence[Mention]],
    policy: CanonicalizationPolicy,
    unit_key: Optional[str] = "module",
    max_examples: int = 5,
) -> List[ConceptCandidate]:
    acc: Dict[str, dict] = defaultdict(lambda: {
        "freq": 0, "segs": set(), "units": set(), "standalone": 0, "agree": 0,
        "extractors": Counter(), "surfaces": Counter(), "examples": [], "tokens": 0,
    })
    term_support: Counter = Counter()

    for seg, ms in zip(segments, mentions):
        unit = seg.locator.get(unit_key) if unit_key else None
        # Key each reference term by the lemma of the mention spanning it, so
        # "ionic bonds" (term) supports the candidate "ionic bond" (lemma key).
        by_span = {(m.start_char, m.end_char): m.lemma for m in ms}
        for t in seg.metadata.get("terms", []):
            text = normalize_term(t["text"])
            lemma = by_span.get((t["start"], t["end"])) or by_span.get((t["start"], t["start"] + len(text)))
            term_support[candidate_key(lemma or text)] += 1
        for m, nested in zip(ms, _nested_flags(ms)):
            key = candidate_key(m.lemma)
            a = acc[key]
            a["freq"] += 1
            a["segs"].add(seg.id)
            if unit is not None:
                a["units"].add(unit)
            a["standalone"] += 0 if nested else 1
            a["agree"] = max(a["agree"], m.agreement)
            a["extractors"].update(m.extractors)
            a["surfaces"][m.surface] += 1
            a["tokens"] = max(a["tokens"], len(m.surface.split()))
            if len(a["examples"]) < max_examples:
                a["examples"].append((seg.id, m.start_char, m.end_char))

    threshold = policy.min_extractor_agreement or 1
    out: List[ConceptCandidate] = []
    for key, a in acc.items():
        c = ConceptCandidate(
            domain_id=domain_id, key=key,
            label=a["surfaces"].most_common(1)[0][0],
            n_tokens=a["tokens"], freq=a["freq"], seg_freq=len(a["segs"]),
            unit_freq=len(a["units"]), standalone_freq=a["standalone"],
            max_agreement=a["agree"], extractors=dict(a["extractors"]),
            term_support=term_support.get(key, 0),
            surfaces=dict(a["surfaces"].most_common(10)), examples=a["examples"],
        )
        if not _HAS_ALPHA.search(key) or len(key) < 2:
            c.kept, c.drop_reason = False, "no-alpha"
        elif c.term_support == 0 and c.max_agreement < threshold:
            c.kept, c.drop_reason = False, f"agreement<{threshold}"
        elif c.term_support == 0 and c.standalone_freq == 0:
            c.kept, c.drop_reason = False, "only-nested"
        out.append(c)

    out.sort(key=lambda c: (-c.freq, c.key))
    return out


def kept(cands: Iterable[ConceptCandidate]) -> List[ConceptCandidate]:
    return [c for c in cands if c.kept]
