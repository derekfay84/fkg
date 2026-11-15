# ./core/schema/ids.py
"""
Identifier conventions for the federated knowledge graph.

Domain IDs are slash-separated paths that encode the ownership tree:

    example
    example/biology
    example/biology/bio-majors

A domain's parent is therefore implicit in its ID, which guarantees every
domain has exactly one parent (tree-for-ownership). Cross-cutting groupings
(market, discipline, audience, ...) are expressed as memberships, not parents.

Concept IDs are namespaced by their owning domain and are never reassigned:

    example/biology/bio-majors#cellular-respiration

Links between domains are always edges between IDs; concepts from different
domains are never merged into one node.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Optional, Tuple

_SEGMENT = r"[a-z0-9][a-z0-9_-]*"
DOMAIN_ID_RE = re.compile(rf"^{_SEGMENT}(/{_SEGMENT})*$")
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
CONCEPT_SEP = "#"


def validate_domain_id(domain_id: str) -> str:
    if not DOMAIN_ID_RE.match(domain_id):
        raise ValueError(
            f"Invalid domain id {domain_id!r}: use lowercase path segments "
            f"[a-z0-9_-] separated by '/'."
        )
    return domain_id


def parent_of(domain_id: str) -> Optional[str]:
    """Return the parent domain id, or None for a root domain."""
    head, sep, _ = domain_id.rpartition("/")
    return head if sep else None


def ancestors_of(domain_id: str) -> list[str]:
    """Ancestor ids, nearest first (parent, grandparent, ..., root)."""
    out, cur = [], parent_of(domain_id)
    while cur is not None:
        out.append(cur)
        cur = parent_of(cur)
    return out


def is_ancestor(candidate: str, domain_id: str) -> bool:
    """True if `candidate` is a strict ancestor of `domain_id`."""
    return domain_id.startswith(candidate + "/")


def in_subtree(domain_id: str, root_id: str) -> bool:
    """True if `domain_id` is `root_id` or one of its descendants."""
    return domain_id == root_id or is_ancestor(root_id, domain_id)


def slugify(text: str) -> str:
    """Deterministic, ASCII-only slug: 'Cellular Respiration' -> 'cellular-respiration'."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if not text:
        raise ValueError("Cannot slugify an empty or non-alphanumeric string.")
    return text


def concept_id(domain_id: str, slug: str) -> str:
    validate_domain_id(domain_id)
    if not SLUG_RE.match(slug):
        raise ValueError(f"Invalid concept slug {slug!r}.")
    return f"{domain_id}{CONCEPT_SEP}{slug}"


def split_concept_id(cid: str) -> Tuple[str, str]:
    domain_id, sep, slug = cid.partition(CONCEPT_SEP)
    if not sep:
        raise ValueError(f"Not a concept id: {cid!r}")
    return domain_id, slug


def stable_id(*parts: object, length: int = 16) -> str:
    """Deterministic short hash for records whose identity is their content."""
    raw = "\x1f".join(str(p) for p in parts).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:length]
