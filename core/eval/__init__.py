# ./core/eval/__init__.py
"""Evaluation against reference annotations carried in segment metadata."""

from core.eval.term_recall import RecallReport, normalize_term, term_found, term_recall

__all__ = ["RecallReport", "normalize_term", "term_found", "term_recall"]
