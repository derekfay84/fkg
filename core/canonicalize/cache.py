# ./core/canonicalize/cache.py
"""
Append-only decision cache. A decision is keyed by everything that could
change it: domain, the two keys (order-normalized), hypothesis, judge id and
prompt version. Re-running a build replays cached decisions instead of
re-asking the model, so LLM-assisted builds are reproducible and cheap.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from core.canonicalize.judge import Decision, Judge, Question
from core.schema.ids import stable_id

_FLIP = {"broader": "narrower", "narrower": "broader"}


def cache_key(domain_id: str, a: str, b: str, hypothesis: str, judge_id: str, prompt_version: Optional[str]) -> str:
    x, y = sorted((a, b))
    return stable_id(domain_id, x, y, hypothesis, judge_id, prompt_version or "-")


class DecisionCache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._data: Dict[str, Decision] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = Decision.model_validate_json(line.split("\t", 1)[1])
                    self._data[line.split("\t", 1)[0]] = rec

    def __len__(self) -> int:
        return len(self._data)

    def get(self, key: str) -> Optional[Decision]:
        return self._data.get(key)

    def put(self, key: str, decision: Decision) -> None:
        self._data[key] = decision
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(f"{key}\t{decision.model_dump_json()}\n")


def decide_with_cache(
    judge: Judge, questions: Sequence[Question], cache: DecisionCache, batch: int = 20
) -> Tuple[List[Decision], int]:
    """Return decisions aligned with `questions`, and how many were newly asked."""
    out: List[Optional[Decision]] = [None] * len(questions)
    todo: List[int] = []
    keys = [cache_key(q.domain_id, q.a.key, q.b.key, q.hypothesis, judge.id, judge.prompt_version)
            for q in questions]
    for i, (q, k) in enumerate(zip(questions, keys)):
        hit = cache.get(k)
        if hit is None:
            todo.append(i)
            continue
        if (hit.a, hit.b) != (q.a.key, q.b.key):          # stored in the other order
            hit = hit.model_copy(update={"a": q.a.key, "b": q.b.key,
                                         "relation": _FLIP.get(hit.relation, hit.relation)})
        out[i] = hit
    for start in range(0, len(todo), batch):
        idx = todo[start:start + batch]
        for i, d in zip(idx, judge.decide([questions[i] for i in idx])):
            cache.put(keys[i], d)
            out[i] = d
    return [d for d in out if d is not None], len(todo)
