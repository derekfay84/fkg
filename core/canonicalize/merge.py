# ./core/canonicalize/merge.py
"""
Decisions -> domain-local Concepts and intra-domain Edges.

`same` decisions are merged with union-find; each cluster becomes one Concept
whose label is the best-cased surface of its most frequent member. `broader`,
`narrower` and `related` decisions between clusters become SKOS edges
(X broader Y means Y is the broader concept).
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from core.aggregate import ConceptCandidate, candidate_key
from core.canonicalize.judge import Decision
from core.schema import (
    Concept, ConceptStatus, Edge, Method, Provenance, Relation, concept_id, slugify,
)

PIPELINE_VERSION = "canonicalize/0.1.0"


class _UF:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def best_label(c: ConceptCandidate) -> str:
    """Prefer a surface that *is* the lemma key (keeps 'DNA', 'Henry's law'); else the key."""
    exact = [(n, s) for s, n in c.surfaces.items() if candidate_key(s) == c.key]
    if exact:
        lower_first = [(n, s) for n, s in exact if not s[:1].isupper() or s.isupper() or s[1:2].isupper()]
        pool = lower_first or exact
        return max(pool)[1]
    return c.key


def _method(judges: List[str]) -> Method:
    return Method.LLM if any(j.startswith("llm:") for j in judges) else Method.DETERMINISTIC


def merge(
    domain_id: str,
    cands: Sequence[ConceptCandidate],
    decisions: Sequence[Tuple[Decision, str]],      # (decision, cache key)
    specificity: Optional[Dict[str, Optional[float]]] = None,
    min_confidence: float = 0.5,
) -> Tuple[List[Concept], List[Edge]]:
    by_key = {c.key: c for c in cands}
    uf = _UF(by_key)
    judges_for: Dict[str, List[str]] = {}
    for d, _ in decisions:
        if d.relation == "same" and d.confidence >= min_confidence and d.a in by_key and d.b in by_key:
            uf.union(d.a, d.b)

    clusters: Dict[str, List[ConceptCandidate]] = {}
    for c in cands:
        clusters.setdefault(uf.find(c.key), []).append(c)
    for d, _ in decisions:
        if d.relation == "same" and d.a in by_key:
            judges_for.setdefault(uf.find(d.a), []).append(d.judge)

    concepts: List[Concept] = []
    key_to_cid: Dict[str, str] = {}
    used: Counter = Counter()
    spec = specificity or {}
    for root, members in sorted(clusters.items(), key=lambda kv: -sum(m.freq for m in kv[1])):
        members.sort(key=lambda m: (-m.freq, m.key))
        rep = members[0]
        label = best_label(rep)
        slug = slugify(label)
        used[slug] += 1
        if used[slug] > 1:
            slug = f"{slug}-{used[slug]}"
        aliases, seen = [], {label.lower()}
        for m in members:
            for s in [best_label(m), *m.surfaces]:
                if s.lower() not in seen:
                    seen.add(s.lower())
                    aliases.append(s)
        judges = judges_for.get(root, [])
        cid = concept_id(domain_id, slug)
        concepts.append(Concept(
            id=cid, domain_id=domain_id, slug=slug, label=label, aliases=aliases[:15],
            status=ConceptStatus.CANDIDATE,
            lemma_keys=[m.key for m in members],
            attributes={
                "freq": sum(m.freq for m in members),
                "seg_freq": sum(m.seg_freq for m in members),
                "unit_freq": max(m.unit_freq for m in members),
                "term_support": sum(m.term_support for m in members),
                "specificity": spec.get(rep.key),
                "members": len(members),
                "evidence": rep.examples[:3],
            },
            provenance=Provenance(method=_method(judges), agent=",".join(sorted(set(judges))) or "aggregate",
                                  pipeline_version=PIPELINE_VERSION),
        ))
        for m in members:
            key_to_cid[m.key] = cid

    edges: Dict[Tuple[str, str, str], Edge] = {}
    rel_map = {"broader": Relation.BROADER, "narrower": Relation.BROADER, "related": Relation.RELATED}
    for d, ck in decisions:
        if d.relation not in rel_map or d.confidence < min_confidence:
            continue
        ca, cb = key_to_cid.get(d.a), key_to_cid.get(d.b)
        if not ca or not cb or ca == cb:
            continue
        # "a broader b"  -> b skos:broader a ;  "a narrower b" -> a skos:broader b
        src, tgt = (cb, ca) if d.relation == "broader" else (ca, cb)
        if d.relation == "related":
            src, tgt = sorted((ca, cb))
        k = (src, tgt, rel_map[d.relation].value)
        if k not in edges or edges[k].confidence < d.confidence:
            edges[k] = Edge.make(
                src, tgt, rel_map[d.relation], confidence=d.confidence, rationale=d.rationale,
                provenance=Provenance(method=_method([d.judge]), agent=d.judge,
                                      pipeline_version=d.prompt_version or PIPELINE_VERSION,
                                      decision_id=ck),
            )
    return concepts, list(edges.values())
