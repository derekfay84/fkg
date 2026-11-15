# ./transformer_models/scoring/biencoder.py

from typing import Dict, List, Optional, Union

import torch
from sentence_transformers import util
from transformer_models.manager import load_transformer_model

from transformer_models.scoring.protocol import ScoredCandidate, ScoringRequest


__all__ = ["GetBiencoderScores"]


class GetBiencoderScores:
    """
    Scores candidate phrases against documents using a bi-encoder model.

    Bi-encoders embed documents and candidates independently, making them
    fast and suitable for retrieval over large candidate sets. For higher
    accuracy re-ranking of a shortlist, pair with GetCrossencoderScores.

    Implements the Scorer protocol — can be used interchangeably with
    GetCrossencoderScores in pipeline code typed against Scorer.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = load_transformer_model(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------ #
    #  Embedding                                                           #
    # ------------------------------------------------------------------ #

    def embed(self, texts: Union[str, List[str]]) -> torch.Tensor:
        """
        Encode one or more texts into normalised embeddings on self.device.
        Returns a 1-D tensor for a single string, 2-D for a list.
        """
        return self.model.encode(
            texts,
            convert_to_tensor=True,
            normalize_embeddings=True,
            device=self.device,
        )

    # ------------------------------------------------------------------ #
    #  Internal scoring primitive                                          #
    # ------------------------------------------------------------------ #

    def _score_from_embeddings(
        self,
        request: ScoringRequest,
        min_score: float,
        top_n: Optional[int],
    ) -> List[ScoredCandidate]:
        """
        Score pre-embedded candidates against a pre-embedded document.
        Both tensors must already be on self.device and L2-normalised.
        This is the single place where cosine similarity, filtering,
        sorting, and truncation live.
        """
        cosine_scores = util.cos_sim(
            request.doc_embedding, request.candidate_embeddings
        )[0]
        results = [
            ScoredCandidate(candidate=request.candidates[i], score=float(score))
            for i, score in enumerate(cosine_scores)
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
            document:   Raw string or a pre-computed embedding tensor.
            candidates: Candidate phrases to score.
            min_score:  Minimum cosine similarity threshold (inclusive).
            top_n:      If set, return only the top-n results.
        Returns:
            List of ScoredCandidate, sorted descending by score.
        """
        if not candidates:
            return []

        if isinstance(document, str):
            doc_embedding = self.embed(document)
        elif isinstance(document, torch.Tensor):
            doc_embedding = document.to(self.device)
        else:
            raise TypeError("document must be a string or a torch.Tensor")

        return self._score_from_embeddings(
            request=ScoringRequest(
                doc_embedding=doc_embedding,
                candidates=candidates,
                candidate_embeddings=self.embed(candidates),
            ),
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

        Candidate embeddings are deduplicated across the batch so each unique
        phrase is encoded exactly once, regardless of how many documents it
        appears in.

        Args:
            documents:       List of document strings.
            candidate_lists: Per-document candidate phrase lists (index-aligned).
            min_score:       Minimum cosine similarity threshold (inclusive).
            top_n:           If set, return only the top-n results per document.
        Returns:
            Index-aligned list of ScoredCandidate lists.
        """
        if len(documents) != len(candidate_lists):
            raise ValueError("documents and candidate_lists must have the same length.")

        # Encode all documents in one batch
        doc_embeddings = self.embed(documents)

        # Encode each unique candidate phrase exactly once
        unique_candidates = list(dict.fromkeys(
            phrase for sublist in candidate_lists for phrase in sublist
        ))
        all_candidate_embeddings = self.embed(unique_candidates)
        candidate_index: Dict[str, int] = {
            phrase: i for i, phrase in enumerate(unique_candidates)
        }

        min_score_f = float(min_score)

        all_results = []
        for i, candidates in enumerate(candidate_lists):
            if not candidates:
                all_results.append([])
                continue

            all_results.append(self._score_from_embeddings(
                request=ScoringRequest(
                    doc_embedding=doc_embeddings[i],
                    candidates=candidates,
                    candidate_embeddings=torch.stack([
                        all_candidate_embeddings[candidate_index[phrase]]
                        for phrase in candidates
                    ]),
                ),
                min_score=min_score_f,
                top_n=top_n,
            ))

        return all_results