# ./core/canonicalize/specificity.py
"""
Domain specificity: is a candidate characteristic of this domain, or just a
word every domain uses ("example", "number", "process")?

Weighted log-odds ratio with an informative Dirichlet prior (Monroe, Colaresi
& Quinn 2008), comparing the domain's candidate frequencies with a background
groups built from domains *outside its parent's subtree*, one group per other
subject. Siblings are excluded so two chemistry books don't cancel each
other's chemistry vocabulary.

    z > 0   more characteristic of the domain than of the background
    z ~ 0   generic
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, List, Optional

from core.aggregate import ConceptCandidate


def log_odds_z(
    target: Dict[str, int], background: Dict[str, int], alpha0: float = 1000.0
) -> Dict[str, float]:
    n_t, n_b = sum(target.values()), sum(background.values())
    combined = Counter(target) + Counter(background)
    n_all = n_t + n_b
    out: Dict[str, float] = {}
    for w, y_t in target.items():
        y_b = background.get(w, 0)
        a_w = alpha0 * combined[w] / n_all
        delta = (
            math.log((y_t + a_w) / (n_t + alpha0 - y_t - a_w))
            - math.log((y_b + a_w) / (n_b + alpha0 - y_b - a_w))
        )
        var = 1.0 / (y_t + a_w) + 1.0 / (y_b + a_w)
        out[w] = delta / math.sqrt(var)
    return out


def score_specificity(
    cands: List[ConceptCandidate],
    backgrounds: Iterable[Iterable[ConceptCandidate]],
) -> Dict[str, Optional[float]]:
    """
    z per candidate key = the MAX z against each background group (e.g. each
    other subject). A word is generic only if it is no more characteristic of
    this domain than of every other group; a homonym that another subject uses
    heavily ('cell' in chemistry vs biology) stays specific.
    None when there is no background to compare with.
    """
    target = {c.key: c.freq for c in cands}
    best: Dict[str, Optional[float]] = {k: None for k in target}
    for group in backgrounds:
        bg = Counter()
        for c in group:
            bg[c.key] += c.freq
        if not bg:
            continue
        for k, z in log_odds_z(target, dict(bg)).items():
            best[k] = z if best[k] is None else max(best[k], z)
    return best


def is_specific(c: ConceptCandidate, z: Optional[float], min_z: Optional[float], in_background: bool) -> bool:
    if c.term_support > 0 or z is None or min_z is None:
        return True
    if not in_background:
        return True      # never used outside this subject: domain vocabulary by definition
    return z >= min_z
