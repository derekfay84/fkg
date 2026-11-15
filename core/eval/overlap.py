# ./core/eval/overlap.py
"""
Lexical overlap between two domains' candidate sets: the deterministic
baseline any cross-domain crosswalk should beat (or explain).
"""

from __future__ import annotations

from typing import Dict, Iterable, List

from core.aggregate import ConceptCandidate


def key_overlap(a: Iterable[ConceptCandidate], b: Iterable[ConceptCandidate], top: int = 15) -> Dict:
    fa = {c.key: c.freq for c in a}
    fb = {c.key: c.freq for c in b}
    shared = fa.keys() & fb.keys()
    union = fa.keys() | fb.keys()
    weighted = sum(min(fa[k], fb[k]) for k in shared) / max(1, sum(max(fa.get(k, 0), fb.get(k, 0)) for k in union))

    def only(x: Dict[str, int], y: Dict[str, int]) -> List[str]:
        return [k for k, _ in sorted(((k, v) for k, v in x.items() if k not in y), key=lambda kv: -kv[1])[:top]]

    return {
        "a": len(fa), "b": len(fb), "shared": len(shared),
        "jaccard": len(shared) / max(1, len(union)),
        "weighted_jaccard": weighted,
        "top_shared": [k for k, _ in sorted(((k, fa[k] + fb[k]) for k in shared), key=lambda kv: -kv[1])[:top]],
        "only_a": only(fa, fb), "only_b": only(fb, fa),
    }
