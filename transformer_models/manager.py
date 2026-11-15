# ./transformer_models/transformer_model_manager.py

import os
from pathlib import Path
from typing import Dict, Optional, Union

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder

from transformer_models.registry import CrossEncoderSpec, CROSSENCODER_REGISTRY, BIENCODER_MODELS

# Load .env into the process environment. Has no effect if variables are
# already set — real environment variables always take precedence.
# load_dotenv() searches the current directory and all parents, so this
# works regardless of where Python is started from.
load_dotenv()

_transformer_model_cache: Dict[str, Union[SentenceTransformer, CrossEncoder]] = {}


# ------------------------------------------------------------------ #
#  Local path resolution                                               #
# ------------------------------------------------------------------ #

def _local_model_path(model_name: str, is_crossencoder: bool) -> Optional[Path]:
    """
    Resolve the local filesystem path for a model downloaded by the bash
    script, replicating its naming convention exactly:
        "/" replaced with "__"
        e.g. "cross-encoder/ms-marco-MiniLM-L6-v2"
             -> <CROSS_ENCODER_MODELS_ROOT>/cross-encoder__ms-marco-MiniLM-L6-v2

    Returns the resolved path if the directory exists and contains
    config.json (i.e. is a valid completed download), otherwise None.
    """
    env_var = (
        "CROSS_ENCODER_MODELS_ROOT" if is_crossencoder
        else "SENTENCE_TRANSFORMER_MODELS_ROOT"
    )
    root = os.environ.get(env_var)
    if not root:
        return None

    dir_name = model_name.replace("/", "__")
    model_path = Path(root).expanduser().resolve() / dir_name

    if model_path.is_dir() and (model_path / "config.json").exists():
        return model_path

    return None


# ------------------------------------------------------------------ #
#  Loader                                                              #
# ------------------------------------------------------------------ #

def load_transformer_model(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> Union[SentenceTransformer, CrossEncoder]:
    """
    Load and cache a SentenceTransformer (bi-encoder) or CrossEncoder model.

    Resolution order:
      1. In-memory cache  — returns immediately if already loaded this session.
      2. Local path       — checks the directory set by SENTENCE_TRANSFORMER_MODELS_ROOT
                            or CROSS_ENCODER_MODELS_ROOT (populated by the bash script).
      3. HuggingFace      — falls back to downloading if no local copy is found.

    The activation function (if any) is baked into CrossEncoder instances at
    load time, so callers receive already-normalised scores from predict().

    Args:
        model_name: HuggingFace model ID (e.g. "sentence-transformers/all-MiniLM-L6-v2").
    Returns:
        A SentenceTransformer or CrossEncoder instance.
    Raises:
        RuntimeError: If the model cannot be loaded from any source.
    """
    if model_name in _transformer_model_cache:
        return _transformer_model_cache[model_name]

    is_crossencoder = model_name in CROSSENCODER_REGISTRY
    local_path = _local_model_path(model_name, is_crossencoder)
    load_name = str(local_path) if local_path else model_name

    if local_path:
        print(f"Loading '{model_name}' from local path: {local_path}")
    else:
        print(f"No local copy found for '{model_name}' — loading from HuggingFace.")

    try:
        if is_crossencoder:
            spec = CROSSENCODER_REGISTRY[model_name]
            model: Union[SentenceTransformer, CrossEncoder] = CrossEncoder(
                load_name, activation_fn=spec.activation_fn
            )
        else:
            model = SentenceTransformer(load_name)

        _transformer_model_cache[model_name] = model
        return model

    except Exception as e:
        source = f"local path {local_path}" if local_path else "HuggingFace"
        raise RuntimeError(
            f"Could not load '{model_name}' from {source}: {e}"
        )


# ------------------------------------------------------------------ #
#  Inspection utilities                                                #
# ------------------------------------------------------------------ #

def list_available_models() -> dict:
    """
    Return registered model names with activation function and local
    download status for each. Useful for verifying the bash script ran
    correctly before loading models.
    """
    def _activation_name(spec: CrossEncoderSpec) -> str:
        return type(spec.activation_fn).__name__ if spec.activation_fn else "none"

    def _local_status(model_name: str, is_crossencoder: bool) -> str:
        path = _local_model_path(model_name, is_crossencoder)
        return str(path) if path else "not downloaded"

    return {
        "biencoder": {
            name: {"local": _local_status(name, is_crossencoder=False)}
            for name in sorted(BIENCODER_MODELS)
        },
        "crossencoder": {
            name: {
                "activation_fn": _activation_name(spec),
                "local": _local_status(name, is_crossencoder=True),
            }
            for name, spec in CROSSENCODER_REGISTRY.items()
        },
    }