# ./core/canonicalize/blocking.py
"""
Embedding blocking: propose semantically close candidate pairs that no
deterministic rule linked ('heat' ~ 'thermal energy'). These are questions,
not decisions; only an LLM judge resolves them.

`encoder` is anything with `.embed(list[str]) -> array-like (n, d)` of
L2-normalized rows, e.g. transformer_models.scoring.biencoder.GetBiencoderScores.
"""

from __future__ import annotations

from typing import List, Sequence, Set, Tuple

from core.aggregate import ConceptCandidate
from core.canonicalize.rules import Proposal


def _to_numpy(x):
    import numpy as np
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype="float32")


def embedding_pairs(
    cands: Sequence[ConceptCandidate],
    encoder,
    k: int = 5,
    min_cos: float = 0.82,
    exclude: Set[Tuple[str, str]] = frozenset(),
    chunk: int = 1024,
) -> List[Proposal]:
    import numpy as np

    keys = [c.key for c in cands]
    if len(keys) < 2:
        return []
    E = _to_numpy(encoder.embed([c.label for c in cands]))
    out, seen = [], set(exclude)
    for start in range(0, len(keys), chunk):
        S = E[start:start + chunk] @ E.T
        for r in range(S.shape[0]):
            i = start + r
            S[r, i] = -1.0
            top = np.argpartition(-S[r], min(k, len(keys) - 1))[:k]
            for j in top:
                cos = float(S[r, j])
                if cos < min_cos:
                    continue
                pair = tuple(sorted((keys[i], keys[j])))
                if pair in seen:
                    continue
                seen.add(pair)
                out.append(Proposal(pair[0], pair[1], "same", "embedding", round(cos, 3)))
    return out
