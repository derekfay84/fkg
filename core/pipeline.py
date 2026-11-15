# ./core/pipeline.py
"""
Per-domain build: sources -> segments -> mentions -> concept candidates.

    python -m core.pipeline build                       # every leaf domain with sources
    python -m core.pipeline build openstax/chemistry    # every book under chemistry
    python -m core.pipeline build openstax/biology/biology-2e --model en_core_web_sm --limit 500

Writes to $FKG_BUILD_ROOT (default data/build)/<domain-id>/:
    segments.jsonl  mentions.jsonl  candidates.jsonl  manifest.json

Each domain is built on its own, from its own sources and its effective
policy, which is what makes domains rebuildable independently.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Type, TypeVar

from pydantic import BaseModel

from core.aggregate import ConceptCandidate, aggregate, kept
from core.domains import DomainRegistry
from core.eval import term_recall
from core.schema import Mention, Segment
from core.sources import REPO_ROOT, load_segments

M = TypeVar("M", bound=BaseModel)


def build_root() -> Path:
    return Path(os.environ.get("FKG_BUILD_ROOT", REPO_ROOT / "data" / "build"))


def domain_dir(domain_id: str) -> Path:
    return build_root() / domain_id


# ---------------------------------------------------------------------- #
#  JSONL helpers                                                           #
# ---------------------------------------------------------------------- #

def write_jsonl(path: Path, records: Iterable[BaseModel]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")
            n += 1
    return n


def read_jsonl(path: Path, model: Type[M]) -> Iterator[M]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield model.model_validate_json(line)


def read_candidates(domain_id: str, only_kept: bool = True) -> List[ConceptCandidate]:
    cands = list(read_jsonl(domain_dir(domain_id) / "candidates.jsonl", ConceptCandidate))
    return kept(cands) if only_kept else cands


def read_segments(domain_id: str) -> List[Segment]:
    return list(read_jsonl(domain_dir(domain_id) / "segments.jsonl", Segment))


def read_mentions(domain_id: str) -> List[Mention]:
    return list(read_jsonl(domain_dir(domain_id) / "mentions.jsonl", Mention))


# ---------------------------------------------------------------------- #
#  Build                                                                   #
# ---------------------------------------------------------------------- #

def _load_nlp(model: Optional[str]):
    if model:
        import spacy
        return spacy.load(model)
    from nlp import NLPModelManager, NLPModelSpec
    return NLPModelManager.get(NLPModelSpec())


def build_domain(registry: DomainRegistry, domain_id: str, extractor, limit: Optional[int] = None) -> dict:
    from concepts.extract import EXTRACTOR_VERSION

    t0 = time.time()
    domain = registry.get(domain_id)
    segments = list(load_segments(domain))
    if limit:
        segments = segments[:limit]
    mentions = extractor.extract_mentions(segments)
    policy = registry.effective_policy(domain_id)
    cands = aggregate(domain_id, segments, mentions, policy)
    rec = term_recall(segments, mentions)

    out = domain_dir(domain_id)
    write_jsonl(out / "segments.jsonl", segments)
    write_jsonl(out / "mentions.jsonl", (m for ms in mentions for m in ms))
    write_jsonl(out / "candidates.jsonl", cands)
    manifest = {
        "domain_id": domain_id,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "extractor": EXTRACTOR_VERSION,
        "spacy": extractor._agent,
        "policy": policy.model_dump(),
        "segments": len(segments),
        "mentions": sum(len(m) for m in mentions),
        "candidates": len(cands),
        "candidates_kept": sum(c.kept for c in cands),
        "term_recall": round(rec.recall, 4),
        "terms": rec.total,
        "seconds": round(time.time() - t0, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def target_domains(registry: DomainRegistry, ids: List[str]) -> List[str]:
    """Expand each id to the leaf domains (with sources) beneath it."""
    roots = ids or [d.id for d in registry.roots()]
    out: List[str] = []
    for i in roots:
        subtree = [registry.get(i), *registry.descendants(i)]
        out += [d.id for d in subtree if d.sources]
    return sorted(dict.fromkeys(out))


def main(argv: Optional[List[str]] = None) -> None:
    from concepts.extract import GetConceptCandidates

    ap = argparse.ArgumentParser(prog="python -m core.pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build segments, mentions, candidates")
    b.add_argument("domains", nargs="*", help="domain ids (default: all)")
    b.add_argument("--model", help="spaCy package to load (default: NLPModelSpec())")
    b.add_argument("--limit", type=int, help="segments per domain, for quick runs")
    b.add_argument("--domains-dir", default=str(REPO_ROOT / "domains"))
    c = sub.add_parser("canonicalize", help="candidates -> concepts + edges (needs build)")
    c.add_argument("domains", nargs="*", help="domain ids (default: all built)")
    c.add_argument("--judge", default="rules", choices=["rules", "anthropic", "ollama"])
    c.add_argument("--llm-model", help="model id for the LLM judge (default: policy.llm_model)")
    c.add_argument("--embed", help="bi-encoder model name for embedding blocking (optional)")
    c.add_argument("--max-llm", type=int, help="cap on new LLM questions per domain")
    c.add_argument("--domains-dir", default=str(REPO_ROOT / "domains"))
    args = ap.parse_args(argv)

    registry = DomainRegistry.from_directory(args.domains_dir)
    if args.cmd == "canonicalize":
        return _canonicalize(registry, args)
    extractor = GetConceptCandidates(nlp=_load_nlp(args.model))
    for did in target_domains(registry, args.domains):
        m = build_domain(registry, did, extractor, limit=args.limit)
        print(f"{did:48} segs={m['segments']:5} mentions={m['mentions']:7} "
              f"kept={m['candidates_kept']:6}/{m['candidates']:<6} recall={m['term_recall']:.1%} "
              f"{m['seconds']}s", flush=True)


def _canonicalize(registry: DomainRegistry, args) -> None:
    from core.canonicalize import canonicalize_domain, make_judge

    built = {d.id: read_candidates(d.id) for d in registry.leaves()
             if (domain_dir(d.id) / "candidates.jsonl").exists()}
    targets = [d for d in target_domains(registry, args.domains) if d in built]
    encoder = None
    if args.embed:
        from transformer_models.scoring.biencoder import GetBiencoderScores
        encoder = GetBiencoderScores(model_name=args.embed)
    for did in targets:
        policy = registry.effective_policy(did)
        judge = make_judge(args.judge, args.llm_model or policy.llm_model, policy.prompt_version or "v0")
        s = canonicalize_domain(registry, did, built, judge=judge, encoder=encoder, max_llm=args.max_llm)
        print(f"{did:48} pool={s['pool']:6} concepts={s['concepts']:6} merged={s['merged_concepts']:5} "
              f"edges={s['edges']} generic_dropped={s['filtered_generic']} {s['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
