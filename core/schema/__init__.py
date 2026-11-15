# ./core/schema/__init__.py
"""The contract between pipeline layers. Everything downstream speaks these types."""

from core.schema.domain import (
    CanonicalizationPolicy,
    ConceptStatus,
    Contract,
    Domain,
    Membership,
    SourceRef,
    Visibility,
)
from core.schema.ids import concept_id, slugify, split_concept_id, stable_id
from core.schema.provenance import Method, Provenance
from core.schema.records import (
    CROSS_DOMAIN,
    INTRA_DOMAIN,
    Concept,
    Edge,
    Mention,
    Relation,
    Segment,
)

__all__ = [
    "CanonicalizationPolicy", "ConceptStatus", "Contract", "Domain", "Membership",
    "SourceRef", "Visibility", "Method", "Provenance", "Concept", "Edge", "Mention",
    "Relation", "Segment", "CROSS_DOMAIN", "INTRA_DOMAIN",
    "concept_id", "slugify", "split_concept_id", "stable_id",
]
