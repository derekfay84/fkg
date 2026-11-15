# ./core/canonicalize/run.py
"""
Canonicalize one domain:

  1. kept candidates from the aggregate build
  2. filter: min_seg_freq and specificity against out-of-subtree domains
  3. propose: orthographic / shared-surface / inversion / abbreviation (same),
     head-noun (broader), and optionally embedding neighbours (same?)
  4. decide: RuleJudge for deterministic `same` proposals; the configured
     judge (rules or LLM) for hypotheses; everything through the decision cache
  5. merge into Concepts + intra-domain Edges

Writes data/build/<domain>/{concepts,edges}.jsonl, decisions.jsonl (cache)
and canonicalize.json (stats).
"""

from __future__ import annotations

import json
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence

from core.aggregate import ConceptCandidate
from core.canonicalize.blocking import embedding_pairs
from core.canonicalize.cache import DecisionCache, cache_key, decide_with_cache
from core.canonicalize.judge import Judge, Question, RuleJudge, Side
from core.canonicalize.merge import PIPELINE_VERSION, merge
from core.canonicalize.rules import (
    Proposal, abbreviations, head_hypotheses, inversions, orthographic_variants,
)
from core.canonicalize.specificity import is_specific, score_specificity
from core.domains import DomainRegistry
from core.schema.ids import in_subtree

DETERMINISTIC_SAME = {"orthographic", "shared-surface", "inversion", "abbreviation"}


def _backgrounds(registry: DomainRegistry, domain_id: str, built) -> Dict[str, List[ConceptCandidate]]:
    """
    Kept candidates of built leaf domains outside this domain's parent subtree,
    grouped by their own parent (one group per other subject).
    """
    parent = registry.get(domain_id).parent or domain_id
    others = [d.id for d in registry.leaves() if d.id != domain_id and d.id in built]
    outside = [d for d in others if not in_subtree(d, parent)] or others
    groups: Dict[str, List[ConceptCandidate]] = {}
    for d in outside:
        groups.setdefault(registry.get(d).parent or d, []).extend(built[d])
    return groups


def _snippet(text: str, s: int, e: int, width: int = 110) -> str:
    a, b = max(0, s - width), min(len(text), e + width)
    return ("…" if a else "") + text[a:b].strip() + ("…" if b < len(text) else "")


def _questions(domain_id, context, proposals: Sequence[Proposal], by_key, seg_text) -> List[Question]:
    def side(k: str) -> Side:
        c = by_key[k]
        ex = [_snippet(seg_text[sid], s, e) for sid, s, e in c.examples[:3] if sid in seg_text]
        return Side(key=k, label=c.label, freq=c.freq, examples=ex)
    return [Question(domain_id=domain_id, context=context, a=side(p.a), b=side(p.b),
                     hypothesis=p.hypothesis, rule=p.rule) for p in proposals]


def canonicalize_domain(
    registry: DomainRegistry,
    domain_id: str,
    built: Dict[str, List[ConceptCandidate]],
    judge: Optional[Judge] = None,
    encoder=None,
    max_llm: Optional[int] = None,
    out_dir=None,
) -> dict:
    from core.pipeline import domain_dir, read_segments, write_jsonl

    t0 = time.time()
    judge = judge or RuleJudge()
    rules = RuleJudge()
    policy = registry.effective_policy(domain_id)
    out_dir = out_dir or domain_dir(domain_id)

    cands = built[domain_id]
    groups = _backgrounds(registry, domain_id, built)
    z = score_specificity(cands, groups.values())
    bg_keys = {c.key for g in groups.values() for c in g}
    min_seg = policy.min_seg_freq or 1
    pool = [c for c in cands
            if (c.seg_freq >= min_seg or c.term_support > 0)
            and is_specific(c, z.get(c.key), policy.min_specificity, c.key in bg_keys)]
    by_key = {c.key: c for c in pool}

    segments = read_segments(domain_id)
    seg_text = {s.id: s.text for s in segments}

    proposals: List[Proposal] = []
    proposals += orthographic_variants(pool)
    proposals += inversions(pool)
    proposals += abbreviations(pool, segments)
    hyp = head_hypotheses(pool)
    emb: List[Proposal] = []
    if encoder is not None:
        exclude = {tuple(sorted((p.a, p.b))) for p in proposals + hyp}
        emb = embedding_pairs(pool, encoder, exclude=exclude)

    context = registry.context_chain(domain_id)
    cache = DecisionCache(out_dir / "decisions.jsonl")

    same_props = [p for p in proposals if p.rule in DETERMINISTIC_SAME]
    q_same = _questions(domain_id, context, same_props, by_key, seg_text)
    d_same, _ = decide_with_cache(rules, q_same, cache)

    # Hypotheses go to the configured judge. Without an LLM, head-noun links are
    # accepted as low-confidence hypotheses and embedding pairs are left unasked.
    to_judge = hyp + (emb if not isinstance(judge, RuleJudge) else [])
    if max_llm is not None and not isinstance(judge, RuleJudge):
        to_judge = to_judge[:max_llm]
    q_hyp = _questions(domain_id, context, to_judge, by_key, seg_text)
    d_hyp, asked = decide_with_cache(judge, q_hyp, cache)

    with_keys = []
    for qs, ds, j in ((q_same, d_same, rules), (q_hyp, d_hyp, judge)):
        for q, d in zip(qs, ds):
            with_keys.append((d, cache_key(q.domain_id, q.a.key, q.b.key, q.hypothesis, j.id, j.prompt_version)))

    concepts, edges = merge(domain_id, pool, with_keys, specificity=z)
    write_jsonl(out_dir / "concepts.jsonl", concepts)
    write_jsonl(out_dir / "edges.jsonl", edges)

    stats = {
        "domain_id": domain_id,
        "pipeline": PIPELINE_VERSION,
        "judge": judge.id,
        "candidates_kept": len(cands),
        "pool": len(pool),
        "filtered_generic": sum(1 for c in cands if c.key not in by_key and c.seg_freq >= min_seg),
        "proposals": dict(Counter(p.rule for p in proposals + hyp + emb)),
        "decisions": dict(Counter(d.relation for d, _ in with_keys)),
        "newly_asked": asked,
        "concepts": len(concepts),
        "merged_concepts": sum(1 for c in concepts if c.attributes["members"] > 1),
        "edges": dict(Counter(e.relation.value for e in edges)),
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "canonicalize.json").write_text(json.dumps(stats, indent=2))
    return stats
