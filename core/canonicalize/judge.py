# ./core/canonicalize/judge.py
"""
Judges decide what the relationship between two candidates in ONE domain is.

    RuleJudge   accepts deterministic proposals as-is (no model)
    LLMJudge    asks a language model, with the domain's context chain and
                evidence sentences; backends: Anthropic Messages API, Ollama

Every decision is a `Decision` with the judge id and prompt version, so the
decision cache can replay it and provenance can say exactly who decided.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

from pydantic import BaseModel, Field

RELATIONS = ("same", "broader", "narrower", "related", "distinct")


class Side(BaseModel):
    key: str
    label: str
    freq: int
    examples: List[str] = Field(default_factory=list)   # evidence sentences


class Question(BaseModel):
    domain_id: str
    context: List[Tuple[str, str]]       # (domain_id, description), root -> leaf
    a: Side
    b: Side
    hypothesis: str                      # what the proposer suspected
    rule: str


class Decision(BaseModel):
    a: str
    b: str
    relation: str                        # one of RELATIONS; "broader" = a is broader than b
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: Optional[str] = None
    judge: str                           # e.g. "rules", "llm:anthropic:<model>"
    prompt_version: Optional[str] = None


class Judge(Protocol):
    id: str
    prompt_version: Optional[str]

    def decide(self, questions: Sequence[Question]) -> List[Decision]: ...


# ---------------------------------------------------------------------- #
#  Rules                                                                   #
# ---------------------------------------------------------------------- #

class RuleJudge:
    """Accepts the proposer's hypothesis. 'broader' proposals mean b is broader than a."""

    id = "rules"
    prompt_version = None

    def __init__(self, confidences: Optional[Dict[str, float]] = None):
        self.confidences = confidences or {}

    def decide(self, questions: Sequence[Question]) -> List[Decision]:
        out = []
        for q in questions:
            rel = "narrower" if q.hypothesis == "broader" else q.hypothesis
            out.append(Decision(
                a=q.a.key, b=q.b.key, relation=rel,
                confidence=self.confidences.get(q.rule, 0.9 if rel == "same" else 0.6),
                rationale=f"rule:{q.rule}", judge=self.id,
            ))
        return out


# ---------------------------------------------------------------------- #
#  LLM                                                                     #
# ---------------------------------------------------------------------- #

PROMPTS = {
    "v0": """You are curating the concept vocabulary of one domain in a federated knowledge graph.

Domain context, from the organization down to this domain:
{context}

Two candidate concepts were extracted from this domain's text. Decide how A relates to B
*in this domain's sense of the words*.

A: "{a_label}"  (appears {a_freq} times)
{a_examples}

B: "{b_label}"  (appears {b_freq} times)
{b_examples}

Answer with exactly one relation:
- same: A and B name the same concept (synonym, abbreviation, spelling or inflection variant)
- broader: A is a broader concept that includes B
- narrower: A is a narrower kind or part of B
- related: clearly associated but neither the same nor a hierarchy
- distinct: not meaningfully related

Respond with JSON only: {{"relation": "...", "confidence": 0.0-1.0, "rationale": "one sentence"}}""",
}


def render_prompt(q: Question, version: str) -> str:
    def ex(s: Side) -> str:
        return "\n".join(f'  - "{e}"' for e in s.examples[:3]) or "  (no examples)"
    ctx = "\n".join(f"- {d}: {desc.strip()}" for d, desc in q.context) or "- (none)"
    return PROMPTS[version].format(
        context=ctx, a_label=q.a.label, a_freq=q.a.freq, a_examples=ex(q.a),
        b_label=q.b.label, b_freq=q.b.freq, b_examples=ex(q.b),
    )


_JSON = re.compile(r"\{.*\}", re.S)


def parse_decision(text: str, q: Question, judge_id: str, version: str) -> Decision:
    m = _JSON.search(text or "")
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}
    rel = str(data.get("relation", "")).strip().lower()
    if rel not in RELATIONS:
        return Decision(a=q.a.key, b=q.b.key, relation="distinct", confidence=0.0,
                        rationale=f"unparseable response: {text[:120]!r}", judge=judge_id,
                        prompt_version=version)
    conf = data.get("confidence", 0.5)
    try:
        conf = min(1.0, max(0.0, float(conf)))
    except (TypeError, ValueError):
        conf = 0.5
    return Decision(a=q.a.key, b=q.b.key, relation=rel, confidence=conf,
                    rationale=str(data.get("rationale", ""))[:500], judge=judge_id,
                    prompt_version=version)


class Backend(Protocol):
    name: str
    def complete(self, prompt: str) -> str: ...


class AnthropicBackend:
    """Anthropic Messages API. Needs ANTHROPIC_API_KEY."""

    def __init__(self, model: str, api_key: Optional[str] = None, max_tokens: int = 200, timeout: float = 60):
        import httpx
        self.name = f"anthropic:{model}"
        self.model, self.max_tokens = model, max_tokens
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        self._client = httpx.Client(
            base_url=os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
            timeout=timeout,
        )

    def complete(self, prompt: str) -> str:
        r = self._client.post("/v1/messages", json={
            "model": self.model, "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        })
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json().get("content", []))


class OllamaBackend:
    """Local Ollama server (default http://localhost:11434)."""

    def __init__(self, model: str, host: Optional[str] = None, timeout: float = 120):
        import httpx
        self.name = f"ollama:{model}"
        self.model = model
        self._client = httpx.Client(base_url=host or os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
                                    timeout=timeout)

    def complete(self, prompt: str) -> str:
        r = self._client.post("/api/chat", json={
            "model": self.model, "stream": False, "format": "json",
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0},
        })
        r.raise_for_status()
        return r.json().get("message", {}).get("content", "")


class LLMJudge:
    def __init__(self, backend: Backend, prompt_version: str = "v0"):
        self.backend = backend
        self.prompt_version = prompt_version
        self.id = f"llm:{backend.name}"

    def decide(self, questions: Sequence[Question]) -> List[Decision]:
        return [
            parse_decision(self.backend.complete(render_prompt(q, self.prompt_version)),
                           q, self.id, self.prompt_version)
            for q in questions
        ]


def make_judge(spec: str, model: Optional[str], prompt_version: str = "v0") -> Judge:
    """spec: 'rules' | 'anthropic' | 'ollama'."""
    if spec == "rules":
        return RuleJudge()
    if not model:
        raise ValueError(f"--judge {spec} needs a model (policy.llm_model or --llm-model).")
    if spec == "anthropic":
        return LLMJudge(AnthropicBackend(model), prompt_version)
    if spec == "ollama":
        return LLMJudge(OllamaBackend(model), prompt_version)
    raise ValueError(f"Unknown judge {spec!r}")
