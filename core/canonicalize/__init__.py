# ./core/canonicalize/__init__.py
"""
Semantic concept layer, within one domain: candidates -> Concepts + Edges.

The LLM never invents concepts. Deterministic rules and embedding blocking
propose pairs of existing candidates; a judge (rules or LLM) decides each
pair; every decision is cached and carried into provenance.
"""

from core.canonicalize.judge import (
    AnthropicBackend, Decision, LLMJudge, OllamaBackend, Question, RuleJudge, make_judge,
)
from core.canonicalize.run import canonicalize_domain

__all__ = [
    "AnthropicBackend", "Decision", "LLMJudge", "OllamaBackend", "Question", "RuleJudge",
    "make_judge", "canonicalize_domain",
]
