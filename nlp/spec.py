# ./nlp/spec.py

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Dict, Tuple, Iterable
from dotenv import load_dotenv
import importlib
import spacy
from spacy.language import Language
from pathlib import Path
import os

# Load environment variables from a .env file if present
load_dotenv()

# Fixed, explicit choices
nlpModel = Literal["web", "science"]
modelLanguage = Literal["english"]
modelSize = Literal["small", "medium", "large"]

# Static catalog (no auto-resolution, no synonyms)
_model_catalog: Dict[Tuple[nlpModel, modelLanguage, modelSize], str] = {
    ("web",     "english", "small"):  "en_core_web_sm",
    ("web",     "english", "medium"): "en_core_web_md",
    ("web",     "english", "large"):  "en_core_web_lg",
    ("science", "english", "small"):  "en_core_sci_sm",
    ("science", "english", "medium"): "en_core_sci_md",
    ("science", "english", "large"):  "en_core_sci_lg"
}


def _resolve_local_spacy_model_dir(models_root: Path, package_name: str) -> Path | None:
    """
    Given SPACY_MODELS_ROOT and a package like 'en_core_web_sm', return the
    versioned model directory (e.g. .../en_core_web_sm/en_core_web_sm-3.8.0) if present.
    """
    pkg_dir = models_root / package_name
    if not pkg_dir.exists():
        return None

    candidates = sorted(pkg_dir.glob(f"{package_name}-*"))
    if not candidates:
        return None

    return candidates[-1]

@dataclass(frozen=True)
class NLPModelSpec:
    """
    Validates the model spec and resolves to a concrete spaCy package name.
    """
    nlp_model: nlpModel = "web"
    model_language: modelLanguage = "english"
    model_size: modelSize = "large"

    def to_nlp_package(self) -> str:
        """Return the exact spaCy package string for this spec."""
        key = (self.nlp_model, self.model_language, self.model_size)
        try:
            return _model_catalog[key]
        except KeyError:
            raise ValueError(
                f"No package configured for (nlp_model={self.nlp_model}, "
                f"model_language={self.model_language}, model_size={self.model_size})."
            )

    def describe_nlp_model(self) -> str:
        """Human-readable description for logs / UIs."""
        return (
            f"Model family: {self.nlp_model} | "
            f"Language: {self.model_language} | "
            f"Size: {self.model_size} | "
            f"Package: {self.to_nlp_package()}"
        )

    # def load_nlp_model(
    #     self,
    #     disable: Iterable[str] = (),
    #     max_length: int | None = None,
    # ) -> Language:
    #     """
    #     Load and return the spaCy NLP model for this spec.
    #     Accepts 'disable' and 'max_length' for manager-controlled instantiation.
    #     """
    #     package_name = self.to_nlp_package()

    #     try:
    #         # Prefer spacy.load to respect entry points / meta
    #         nlp = spacy.load(package_name, disable=list(disable))
    #     except (OSError, IOError):
    #         # Fallback: import module and call .load() if available
    #         try:
    #             nlp_module = importlib.import_module(package_name)
    #             nlp = nlp_module.load(disable=list(disable))
    #         except Exception as e:
    #             raise RuntimeError(
    #                 f"Failed to load spaCy model package '{package_name}'."
    #             ) from e

    #     if max_length is not None:
    #         nlp.max_length = max_length

    #     return nlp

    def load_nlp_model(
        self,
        disable: Iterable[str] = (),
        max_length: int | None = None,
        ) -> Language:
        package_name = self.to_nlp_package()

        # 1) Prefer local shared models folder if configured
        models_root_env = os.environ.get("SPACY_MODELS_ROOT")
        if models_root_env:
            models_root = Path(models_root_env).expanduser().resolve()
            local_model_dir = _resolve_local_spacy_model_dir(models_root, package_name)
            if local_model_dir is not None:
                nlp = spacy.load(local_model_dir, disable=list(disable))
                if max_length is not None:
                    nlp.max_length = max_length
                return nlp

        # 2) Fall back to normal spaCy loading (installed package)
        try:
            nlp = spacy.load(package_name, disable=list(disable))
        except (OSError, IOError):
            # 3) Final fallback: import module and .load()
            try:
                nlp_module = importlib.import_module(package_name)
                nlp = nlp_module.load(disable=list(disable))
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load spaCy model '{package_name}'. "
                    f"SPACY_MODELS_ROOT={models_root_env!r}"
                ) from e
        if max_length is not None:
            nlp.max_length = max_length

        return nlp
    
    # Example usage snippet for documentation
    def usage_example(self) -> str:
        return (
            f"""
            # Example usage:
            spec = NLPModelSpec(nlp_model="{self.nlp_model}",
                                model_language="{self.model_language}",
                                model_size="{self.model_size}")
            nlp = spec.load_nlp_model(disable=("ner","parser"), max_length=2_000_000)
            """
        )
