# ./core/eval/term_recall.py
"""
Recall of author-tagged terms (e.g. OpenStax <term>) by extracted Mentions.

A term counts as found when some mention in the same segment
  * has exactly the term's span, or
  * has the same lowercased surface or lemma key as the term.

A trailing parenthetical abbreviation is ignored: "joule (J)" -> "joule",
"Equal Justice Initiative (EJI)" -> "Equal Justice Initiative".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple

from core.schema import Mention, Segment

_TRAILING_PAREN = re.compile(r"\s*\([^()]*\)\s*$")
_APOS = str.maketrans({"’": "'", "‘": "'"})


def normalize_term(text: str) -> str:
    return _TRAILING_PAREN.sub("", text).strip()


def _key(s: str) -> str:
    return s.lower().translate(_APOS)


@dataclass
class RecallReport:
    found: int = 0
    total: int = 0
    misses: List[Tuple[str, str]] = field(default_factory=list)  # (segment_id, term text)

    @property
    def recall(self) -> float:
        return self.found / self.total if self.total else 0.0


def term_found(term: Dict, mentions: Sequence[Mention]) -> bool:
    text = normalize_term(term["text"])
    start = term["start"]
    spans = {(m.start_char, m.end_char) for m in mentions}
    if (start, term["end"]) in spans or (start, start + len(text)) in spans:
        return True
    k = _key(text)
    return any(_key(m.surface) == k or _key(m.lemma) == k for m in mentions)


def term_recall(
    segments: Iterable[Segment], mentions: Iterable[Sequence[Mention]]
) -> RecallReport:
    rep = RecallReport()
    for seg, ms in zip(segments, mentions):
        for term in seg.metadata.get("terms", []):
            rep.total += 1
            if term_found(term, ms):
                rep.found += 1
            else:
                rep.misses.append((seg.id, term["text"]))
    return rep
