# ./core/federation/visibility.py
"""
Contract-based visibility: can domain `viewer` see the concepts that domain
`owner` publishes?

The federation layer only ever reads *published* concepts, and only those the
owner's contract makes visible to the viewer. It never reaches into a domain's
unpublished state.
"""

from __future__ import annotations

from core.domains.registry import DomainRegistry
from core.schema.domain import Visibility
from core.schema.ids import in_subtree, is_ancestor


def can_see(registry: DomainRegistry, viewer: str, owner: str) -> bool:
    if viewer == owner:
        return True
    owner_domain = registry.get(owner)
    registry.get(viewer)

    # A domain's own subtree always sees what it publishes: children inherit
    # their ancestors' published vocabulary.
    if in_subtree(viewer, owner):
        return owner_domain.contract is not None

    contract = owner_domain.contract
    if contract is None:
        return False

    vis = contract.visibility
    if vis is Visibility.PUBLIC:
        return True
    if vis is Visibility.PRIVATE:
        return False
    if vis is Visibility.PARENT:
        return is_ancestor(viewer, owner)
    if vis is Visibility.SIBLINGS:
        parent = owner_domain.parent
        if is_ancestor(viewer, owner):
            return True
        return parent is not None and in_subtree(viewer, parent)
    raise ValueError(f"Unhandled visibility: {vis}")


def visible_owners(registry: DomainRegistry, viewer: str) -> list[str]:
    """All domains whose published concepts `viewer` may see (including itself)."""
    return [d.id for d in registry if can_see(registry, viewer, d.id)]
