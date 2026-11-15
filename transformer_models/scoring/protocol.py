# ./transformer_models/scoring_protocol.py

from dataclasses import dataclass
from typing import List, Optional, Union
from typing_extensions import Protocol, runtime_checkable

import torch


__all__ = ["ScoredCandidate", "ScoringRequest", "Scorer"]


# ------------------------------------------------------------------ #
#  Shared data classes                                                 #
# ------------------------------------------------------------------ #

@dataclass(frozen=True)
class ScoredCandidate:
    """
    A candidate phrase and its similarity score against a document.
    Frozen so results are immutable after scoring — scores are facts,
    not state. Also makes instances hashable for use in sets or as
    dict keys.
    """
    candidate: str
    score: float


@dataclass
class ScoringRequest:
    """
    Bundles a document embedding with its candidate phrases and their
    pre-computed embeddings, ready to be passed to a scoring primitive.

    Used by GetBiencoderScores only — cross-encoders score pairs directly
    and have no need for pre-computed embeddings. Defined here so it
    lives alongside the types it relates to, rather than inside the
    biencoder module.

    Not frozen: torch.Tensor fields are mutable and not hashable, so
    frozen=True would raise TypeError at construction.
    """
    doc_embedding: torch.Tensor
    candidates: List[str]
    candidate_embeddings: torch.Tensor


# ------------------------------------------------------------------ #
#  Scorer protocol                                                     #
# ------------------------------------------------------------------ #

@runtime_checkable
class Scorer(Protocol):
    """
    Structural interface shared by GetBiencoderScores and
    GetCrossencoderScores. Pipeline code (e.g. two-stage re-ranking)
    can type-hint against Scorer and accept either implementation
    without importing either concrete class.

    runtime_checkable enables isinstance(obj, Scorer) checks, which
    is useful for pipeline validation at runtime.
    """

    def score(
        self,
        document: Union[str, torch.Tensor],
        candidates: List[str],
        min_score: float = 0.0,
        top_n: Optional[int] = None,
    ) -> List[ScoredCandidate]: ...

    def batch_score(
        self,
        documents: List[str],
        candidate_lists: List[List[str]],
        min_score: float = 0.0,
        top_n: Optional[int] = None,
    ) -> List[List[ScoredCandidate]]: ...