# ./transformer_models/model_registry.py
#
# Single source of truth for all registered transformer models.
# Both transformer_model_manager.py and the bash download script
# read from here — add or remove models in this file only.

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Set

import torch


__all__ = [
    "CrossEncoderSpec",
    "CROSSENCODER_REGISTRY",
    "BIENCODER_MODELS",
]


# ------------------------------------------------------------------ #
#  Cross-encoder spec                                                  #
# ------------------------------------------------------------------ #

@dataclass(frozen=True)
class CrossEncoderSpec:
    """
    Registration entry for a cross-encoder model.

    activation_fn: Applied to raw model output before scores are returned.
      - torch.nn.Sigmoid() for classification-head models (e.g. ms-marco-*)
        which output unbounded logits — sigmoid maps these to [0, 1].
      - None               for regression-head models (e.g. stsb-roberta-base)
        which are already trained to output bounded values; applying
        sigmoid would distort the score distribution.
    """
    activation_fn: Optional[Callable]


# ------------------------------------------------------------------ #
#  Registries                                                          #
# ------------------------------------------------------------------ #

# Cross-encoder models — activation_fn must be set deliberately per model.
# Add fine-tuned or local cross-encoder paths here as needed.
CROSSENCODER_REGISTRY: Dict[str, CrossEncoderSpec] = {
    "cross-encoder/ms-marco-MiniLM-L6-v2":  CrossEncoderSpec(activation_fn=torch.nn.Sigmoid()),
    "cross-encoder/ms-marco-MiniLM-L-12-v2": CrossEncoderSpec(activation_fn=torch.nn.Sigmoid()),
    "cross-encoder/qnli-distilroberta-base": CrossEncoderSpec(activation_fn=torch.nn.Sigmoid()),
    "cross-encoder/stsb-roberta-base":       CrossEncoderSpec(activation_fn=None),
}

# Bi-encoder models — use the full HuggingFace ID including org prefix.
# Add fine-tuned or local bi-encoder paths here as needed.
BIENCODER_MODELS: Set[str] = {
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
}


# ------------------------------------------------------------------ #
#  CLI — called by the bash script to emit model lists                 #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2 or sys.argv[1] not in ("biencoder", "crossencoder"):
        raise SystemExit("Usage: python model_registry.py [biencoder|crossencoder]")

    if sys.argv[1] == "biencoder":
        for name in sorted(BIENCODER_MODELS):
            print(name)
    else:
        for name in CROSSENCODER_REGISTRY:
            print(name)