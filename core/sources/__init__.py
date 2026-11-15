# ./core/sources/__init__.py
"""
Source adapters: turn a domain's `sources` (from domain.yaml) into Segments.

    from core.sources import load_segments
    segments = list(load_segments(registry.get("openstax/biology/biology-2e")))

`${VAR}` in a source uri is expanded from the environment. FKG_DATA_ROOT
defaults to <repo>/data when unset.
"""

from __future__ import annotations

import csv
import os
import re
from pathlib import Path
from typing import Callable, Dict, Iterator, Optional

from core.schema import Domain, Segment, SourceRef
from core.sources.openstax import iter_book_segments

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = {"FKG_DATA_ROOT": str(REPO_ROOT / "data")}
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_uri(uri: str, env: Optional[Dict[str, str]] = None) -> str:
    env = {**DEFAULTS, **(env if env is not None else os.environ)}

    def sub(m: re.Match) -> str:
        if m.group(1) not in env:
            raise KeyError(f"Environment variable {m.group(1)} is not set (in {uri!r}).")
        return env[m.group(1)]

    return os.path.expanduser(_VAR.sub(sub, uri))


def _openstax(domain: Domain, src: SourceRef) -> Iterator[Segment]:
    opts = dict(src.options)
    collection = opts.pop("collection")
    return iter_book_segments(
        Path(expand_uri(src.uri)), collection, domain.id, src.id,
        include_exercises=bool(opts.pop("include_exercises", False)),
        include_glossary=bool(opts.pop("include_glossary", False)),
        include_matter=bool(opts.pop("include_matter", False)),
    )


def _csv(domain: Domain, src: SourceRef) -> Iterator[Segment]:
    """options: text_column (default 'text'), id_column (optional), filter {col: value}."""
    text_col = src.options.get("text_column", "text")
    id_col = src.options.get("id_column")
    filt = src.options.get("filter", {}) or {}
    with open(expand_uri(src.uri), newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if any(str(row.get(k)) != str(v) for k, v in filt.items()):
                continue
            text = (row.get(text_col) or "").strip()
            if not text:
                continue
            locator = {"row": i} if not id_col else {"id": row.get(id_col)}
            meta = {k: v for k, v in row.items() if k != text_col}
            yield Segment.make(domain.id, src.id, text, locator=locator, metadata=meta)


ADAPTERS: Dict[str, Callable[[Domain, SourceRef], Iterator[Segment]]] = {
    "openstax-cnxml": _openstax,
    "csv": _csv,
}


def load_segments(domain: Domain) -> Iterator[Segment]:
    """Yield every Segment from every source of one domain (not its descendants)."""
    for src in domain.sources:
        try:
            adapter = ADAPTERS[src.kind]
        except KeyError:
            raise ValueError(f"No source adapter for kind {src.kind!r} ({domain.id}).") from None
        yield from adapter(domain, src)
