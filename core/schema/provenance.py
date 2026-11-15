# ./core/schema/provenance.py
"""
Provenance attached to every derived record (mentions, concepts, edges).

The rule for the graph: nothing exists without saying how it got there.
Deterministic extraction, LLM adjudication, and human curation all produce
the same Provenance shape so they can be audited and replayed together.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class Method(str, Enum):
    DETERMINISTIC = "deterministic"  # spaCy extractors, rules, lookups
    LLM = "llm"                      # LLM adjudication (canonicalization, crosswalks)
    HUMAN = "human"                  # curator decision
    IMPORTED = "imported"            # taken as-is from an external vocabulary


class Provenance(BaseModel):
    model_config = ConfigDict(frozen=True)

    method: Method
    agent: str = Field(
        description="Who/what produced it, e.g. 'spacy:en_core_web_lg@3.8.0', "
        "'llm:<model-id>', 'human:<user>'."
    )
    pipeline_version: Optional[str] = Field(
        default=None, description="Version of the code/prompt that produced the record."
    )
    decision_id: Optional[str] = Field(
        default=None,
        description="Key into the decision cache for LLM/human judgements, so a "
        "re-run replays the same decision instead of re-asking.",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
