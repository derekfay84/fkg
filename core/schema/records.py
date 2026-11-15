# ./core/schema/records.py
"""
Graph records: Segment (a unit of source text), Mention (a span the
deterministic extractors found), Concept (a domain-local canonical concept),
and Edge (a typed relation between concepts).
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from core.schema.domain import ConceptStatus
from core.schema.ids import concept_id, split_concept_id, stable_id, validate_domain_id
from core.schema.provenance import Provenance


class Segment(BaseModel):
    """One unit of text from a source: a sentence, paragraph, record, or section."""

    id: str
    domain_id: str
    source_id: str
    text: str
    locator: Dict[str, Any] = Field(
        default_factory=dict, description="Where in the source: row, record id, page..."
    )
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("domain_id")
    @classmethod
    def _valid_domain(cls, v: str) -> str:
        return validate_domain_id(v)

    @classmethod
    def make(cls, domain_id: str, source_id: str, text: str, **kw: Any) -> "Segment":
        """Build a segment whose id is a stable hash of where it came from."""
        locator = kw.get("locator", {})
        sid = stable_id(domain_id, source_id, sorted(locator.items()), text)
        return cls(id=sid, domain_id=domain_id, source_id=source_id, text=text, **kw)


class Mention(BaseModel):
    """
    A concept candidate found in a segment. Character offsets index into
    `Segment.text`. `surface` can differ from that slice when the extractor
    rewrote the phrase (form='inverted': 'charge of ions' -> 'ions charge').
    """

    id: str
    domain_id: str
    segment_id: str
    surface: str
    lemma: str = Field(description="Lowercased lemma key, computed from the candidate's own tokens.")
    start_char: int = Field(ge=0)
    end_char: int
    form: Literal["contiguous", "inverted"] = "contiguous"
    extractors: List[str] = Field(description="Every extractor that produced this exact span+surface.")
    provenance: Provenance

    @property
    def agreement(self) -> int:
        return len(self.extractors)

    @model_validator(mode="after")
    def _check_span(self) -> "Mention":
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")
        return self


class Concept(BaseModel):
    """A canonical concept owned by exactly one domain."""

    id: str
    domain_id: str
    slug: str
    label: str
    aliases: List[str] = Field(default_factory=list)
    definition: Optional[str] = None
    status: ConceptStatus = ConceptStatus.CANDIDATE
    lemma_keys: List[str] = Field(default_factory=list)
    mention_ids: List[str] = Field(default_factory=list)
    attributes: Dict[str, Any] = Field(
        default_factory=dict, description="Evidence and statistics: freq, specificity, ..."
    )
    provenance: Provenance

    @model_validator(mode="after")
    def _check_id(self) -> "Concept":
        if self.id != concept_id(self.domain_id, self.slug):
            raise ValueError(
                f"Concept id {self.id!r} must equal "
                f"{concept_id(self.domain_id, self.slug)!r}"
            )
        return self


class Relation(str, Enum):
    # Within one domain (SKOS semantic relations)
    BROADER = "broader"
    NARROWER = "narrower"
    RELATED = "related"
    # Across domains (SKOS mapping relations, plus explicit disagreement)
    EXACT_MATCH = "exactMatch"
    CLOSE_MATCH = "closeMatch"
    BROAD_MATCH = "broadMatch"
    NARROW_MATCH = "narrowMatch"
    RELATED_MATCH = "relatedMatch"
    CONFLICTS_WITH = "conflictsWith"


INTRA_DOMAIN = frozenset({Relation.BROADER, Relation.NARROWER, Relation.RELATED})
CROSS_DOMAIN = frozenset(set(Relation) - INTRA_DOMAIN)


class Edge(BaseModel):
    """
    A typed relation between two concept ids. Intra-domain relations must stay
    inside one domain; mapping relations must cross domains. Contradictions
    between domains are recorded as `conflictsWith`, never as errors.
    """

    id: str
    source: str
    target: str
    relation: Relation
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    rationale: Optional[str] = None
    provenance: Provenance

    @model_validator(mode="after")
    def _check_scope(self) -> "Edge":
        if self.source == self.target:
            raise ValueError("Self-loops are not allowed.")
        src_dom, _ = split_concept_id(self.source)
        tgt_dom, _ = split_concept_id(self.target)
        same = src_dom == tgt_dom
        if self.relation in INTRA_DOMAIN and not same:
            raise ValueError(
                f"{self.relation.value} is intra-domain; use a mapping relation "
                f"(e.g. broadMatch) between {src_dom} and {tgt_dom}."
            )
        if self.relation in CROSS_DOMAIN and same:
            raise ValueError(
                f"{self.relation.value} is a cross-domain mapping; use broader/"
                f"narrower/related inside {src_dom}."
            )
        return self

    @property
    def is_cross_domain(self) -> bool:
        return self.relation in CROSS_DOMAIN

    @classmethod
    def make(cls, source: str, target: str, relation: Relation, **kw: Any) -> "Edge":
        return cls(
            id=stable_id(source, relation.value, target),
            source=source, target=target, relation=relation, **kw,
        )
