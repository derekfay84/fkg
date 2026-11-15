# ./nlp/__init__.py

# spaCy model selection and caching
from .spec import NLPModelSpec
from .manager import NLPModelManager

__all__ = ["NLPModelSpec", "NLPModelManager"]
