# ./transformer_models/scoring/crossencoder.py

from typing import List, Optional, Union

import torch
from sentence_transformers import CrossEncoder
from transformer_models.manager import load_transformer_model

from transformer_models.scoring.protocol import ScoredCandidate, ScoringRequest


__all__ = ["GetCrossencoderScores"]


class GetCrossencoderScores:
    """
    Scores candidate phrases against documents using a cross-encoder model.

    Cross-encoders receive a (document, candidate) pair jointly and produce
    a single relevance score. This is slower than a bi-encoder but more
    accurate, making it well-suited for re-ranking a shortlist produced by
    GetBiencoderScores rather than scoring large candidate sets directly.

    Implements the Scorer protocol — can be used interchangeably with
    GetBiencoderScores in pipeline code typed against Scorer.

    Note: cross-encoders score pairs directly and have no embed() method.
    Pre-computed embeddings (ScoringRequest) are not applicable here.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model: CrossEncoder = load_transformer_model(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------ #
    #  Internal scoring primitive                                          #
    # ------------------------------------------------------------------ #

    def _score_pairs(
        self,
        pairs: List[List[str]],
        candidates: List[str],
        min_score: float,
        top_n: Optional[int],
    ) -> List[ScoredCandidate]:
        """
        Score a list of (document, candidate) pairs and return filtered,
        sorted results. Single place where cross-encoder inference,
        filtering, sorting, and truncation live.

        Args:
            pairs:      List of [document, candidate] string pairs.
            candidates: Candidate strings in the same order as pairs,
                        used to populate ScoredCandidate.candidate.
            min_score:  Minimum score threshold (inclusive).
            top_n:      If set, return only the top-n results.
        Returns:
            List of ScoredCandidate, sorted descending by score.
        """
        raw_scores = self.model.predict(pairs, convert_to_tensor=True)
        results = [
            ScoredCandidate(candidate=candidates[i], score=float(score))
            for i, score in enumerate(raw_scores)
            if float(score) >= min_score
        ]
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_n] if top_n is not None else results

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def score(
        self,
        document: Union[str, torch.Tensor],
        candidates: List[str],
        min_score: float = 0.0,
        top_n: Optional[int] = None,
    ) -> List[ScoredCandidate]:
        """
        Score a list of candidates against a single document.

        Args:
            document:   Document string. A pre-computed tensor is accepted
                        for protocol compatibility but raises TypeError —
                        cross-encoders require raw text pairs.
            candidates: Candidate phrases to score.
            min_score:  Minimum score threshold (inclusive).
            top_n:      If set, return only the top-n results.
        Returns:
            List of ScoredCandidate, sorted descending by score.
        """
        if not candidates:
            return []

        if isinstance(document, torch.Tensor):
            raise TypeError(
                "GetCrossencoderScores requires a raw document string. "
                "Pre-computed tensors are not supported — cross-encoders "
                "score (document, candidate) text pairs directly."
            )

        pairs = [[document, candidate] for candidate in candidates]
        return self._score_pairs(
            pairs=pairs,
            candidates=candidates,
            min_score=float(min_score),
            top_n=top_n,
        )

    def batch_score(
        self,
        documents: List[str],
        candidate_lists: List[List[str]],
        min_score: float = 0.0,
        top_n: Optional[int] = None,
    ) -> List[List[ScoredCandidate]]:
        """
        Score per-document candidate lists against their respective documents.

        All pairs are batched into a single model.predict() call for
        efficiency, then split back into per-document results.

        Args:
            documents:       List of document strings.
            candidate_lists: Per-document candidate phrase lists (index-aligned).
            min_score:       Minimum score threshold (inclusive).
            top_n:           If set, return only the top-n results per document.
        Returns:
            Index-aligned list of ScoredCandidate lists.
        """
        if len(documents) != len(candidate_lists):
            raise ValueError("documents and candidate_lists must have the same length.")

        # Build a flat list of all pairs across the batch, tracking which
        # document each pair belongs to so scores can be split back out.
        all_pairs: List[List[str]] = []
        all_candidates: List[str] = []
        doc_indices: List[int] = []        # which document each pair belongs to
        candidate_counts: List[int] = []   # how many candidates each document has

        for i, (doc, candidates) in enumerate(zip(documents, candidate_lists)):
            candidate_counts.append(len(candidates))
            for candidate in candidates:
                all_pairs.append([doc, candidate])
                all_candidates.append(candidate)
                doc_indices.append(i)

        # Score all pairs in one batch
        if not all_pairs:
            return [[] for _ in documents]

        raw_scores = self.model.predict(all_pairs, convert_to_tensor=True)
        min_score_f = float(min_score)

        # Reconstruct per-document results from the flat score list
        # by splitting on the known candidate counts
        all_results: List[List[ScoredCandidate]] = []
        offset = 0
        for i, count in enumerate(candidate_counts):
            if count == 0:
                all_results.append([])
                continue

            doc_candidates = all_candidates[offset : offset + count]
            doc_scores = raw_scores[offset : offset + count]

            results = [
                ScoredCandidate(candidate=doc_candidates[j], score=float(score))
                for j, score in enumerate(doc_scores)
                if float(score) >= min_score_f
            ]
            results.sort(key=lambda x: x.score, reverse=True)
            all_results.append(results[:top_n] if top_n is not None else results)
            offset += count

        return all_results