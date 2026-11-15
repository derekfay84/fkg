# ./core/federation/__init__.py
"""
Federation: contracts, visibility, and (next) the marketplace of published
concepts and cross-domain crosswalks.
"""

from core.federation.visibility import can_see, visible_owners

__all__ = ["can_see", "visible_owners"]
