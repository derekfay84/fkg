# ./nlp/manager.py

from __future__ import annotations
from contextlib import contextmanager
import threading
from typing import Dict, Iterable, Tuple, List, Any

from spacy.language import Language
from nlp.spec import NLPModelSpec

class NLPModelManager:
    """
    Cache-aware, thread-safe provider for spaCy Language pipelines keyed by: 
        (package_name, disable_tuple)

    - Reuses pipelines across model pipeline runs.
    - Optionally bumps nlp.max_length upward to fit current texts.
    - Can force reloads or unload specific variants.
    """

    # Thread safety
    _lock = threading.Lock()
    # Cache for loaded NLP models
    _cache: Dict[Tuple[str, Tuple[str, ...]], Language] = {}

    # Compute a safe max_length from input text(s)
    @staticmethod
    def needed_max_length(texts: Any, pad: int = 1000) -> int:
        """
        Compute a safe max_length from input text(s). Works for str or iterable of str.
        """
        if isinstance(texts, str):
            return len(texts) + pad
        try:
            return max((len(t) for t in texts), default=100000) + pad
        except TypeError:
            # Fallback if texts isn't iterable of str
            return 100000 + pad

    @classmethod
    def get(
        cls,
        spec: NLPModelSpec,
        disable: Iterable[str] = (),
        *,
        force_reload: bool = False,
        max_length: int | None = None,
    ) -> Language:
        package = spec.to_nlp_package()
        disable_t = tuple(disable)
        cache_key = (package, disable_t)

        with cls._lock:
            if force_reload and cache_key in cls._cache:
                cls._cache.pop(cache_key, None)

            if cache_key not in cls._cache:
                nlp = spec.load_nlp_model(disable=disable_t, max_length=max_length)
                cls._cache[cache_key] = nlp
            else:
                nlp = cls._cache[cache_key]
                # Only ever increase max_length to avoid surprising truncation
                if max_length is not None and max_length > nlp.max_length:
                    nlp.max_length = max_length

            return nlp

    @classmethod
    @contextmanager
    def session(
        cls,
        spec: NLPModelSpec,
        disable: Iterable[str] = (),
        *,
        force_reload: bool = False,
        max_length: int | None = None,
    ):
        """
        Context manager that yields a cached pipeline. Keeps cache after use.
        """
        nlp = cls.get(spec, disable, force_reload=force_reload, max_length=max_length)
        yield nlp

    @classmethod
    def unload(cls, spec: NLPModelSpec, disable: Iterable[str] = ()) -> bool:
        """
        Remove a cached pipeline variant so it can be GC'd. Returns True if removed.
        """
        cache_key = (spec.to_nlp_package(), tuple(disable))
        with cls._lock:
            return cls._cache.pop(cache_key, None) is not None

    @classmethod
    def info(cls) -> List[str]:
        """
        Diagnostics: human-readable list of cached pipelines.
        """
        with cls._lock:
            out = []
            for (pkg, disable_t), nlp in cls._cache.items():
                out.append(
                    f"pkg={pkg} | disabled={list(disable_t)} | max_length={nlp.max_length} | "
                    f"pipes={list(nlp.pipe_names)}"
                )
            return out
