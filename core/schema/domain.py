# ./core/schema/domain.py
"""
A Domain is any localized, self-contained structure: a product area, a book,
a chapter, a business unit. There is one recursive type for all of them;
`kind` is a free-text label the code never branches on.

Ownership is a tree (one parent, encoded in the id path). Other groupings are
`memberships`, which views can filter on but which carry no ownership,
inheritance, or publishing semantics.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from core.schema.ids import parent_of, validate_domain_id


class SourceRef(BaseModel):
    """Where a domain's raw text comes from. Adapters interpret `kind`."""

    id: str
    kind: str = Field(description="Adapter name, e.g. 'csv'.")
    uri: str = Field(description="Path or URL; ${ENV_VARS} are expanded by the adapter.")
    options: Dict[str, Any] = Field(default_factory=dict)


class CanonicalizationPolicy(BaseModel):
    """
    How a domain canonicalizes its concepts. Every field is optional: None
    means "inherit from the parent". The registry resolves the effective
    policy root -> leaf.
    """

    llm_model: Optional[str] = None
    prompt_version: Optional[str] = None
    min_extractor_agreement: Optional[int] = Field(default=None, ge=1)
    reuse_ancestor_concepts: Optional[bool] = Field(
        default=None,
        description="Look up ancestors' published concepts before minting new "
        "ones (lexical scoping).",
    )
    min_seg_freq: Optional[int] = Field(
        default=None, ge=1,
        description="Candidates must occur in at least this many segments "
        "(unless supported by a reference term).",
    )
    min_specificity: Optional[float] = Field(
        default=None,
        description="Minimum log-odds z-score against out-of-subtree domains; "
        "filters generic words like 'example' or 'number'.",
    )


class Visibility(str, Enum):
    """
    Who may see concepts a domain publishes. A domain's own subtree can always
    see its published concepts (children inherit from parents).
      private  - own subtree only
      parent   - + ancestors (publish up)
      siblings - + everything under the parent
      public   - everyone
    """

    PRIVATE = "private"
    PARENT = "parent"
    SIBLINGS = "siblings"
    PUBLIC = "public"


class ConceptStatus(str, Enum):
    CANDIDATE = "candidate"
    APPROVED = "approved"
    DEPRECATED = "deprecated"
    REJECTED = "rejected"


class Contract(BaseModel):
    """What a domain publishes, to whom, and on what terms."""

    version: str = "0.1.0"
    visibility: Visibility = Visibility.PARENT
    publish_statuses: List[ConceptStatus] = Field(
        default_factory=lambda: [ConceptStatus.APPROVED]
    )
    fields: List[str] = Field(default_factory=lambda: ["label", "aliases", "definition"])
    guarantees: Optional[str] = Field(
        default=None, description="Free-text promises: review cadence, stability, etc."
    )


class Membership(BaseModel):
    """A non-ownership grouping, e.g. {group: 'market/us-higher-ed', kind: 'market'}."""

    model_config = ConfigDict(frozen=True)

    group: str
    kind: str


class Domain(BaseModel):
    id: str
    kind: str = Field(description="Label only: 'enterprise', 'discipline', 'book', ...")
    label: str
    owner: str
    description: Optional[str] = Field(
        default=None,
        description="Plain-language scope of the domain. The chain of descriptions "
        "from root to leaf is the context handed to the LLM.",
    )
    sources: List[SourceRef] = Field(default_factory=list)
    policy: CanonicalizationPolicy = Field(default_factory=CanonicalizationPolicy)
    contract: Optional[Contract] = None
    memberships: List[Membership] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _valid_id(cls, v: str) -> str:
        return validate_domain_id(v)

    @property
    def parent(self) -> Optional[str]:
        return parent_of(self.id)

    @property
    def is_root(self) -> bool:
        return self.parent is None
