# ./core/sources/openstax.py
"""
OpenStax CNXML source adapter.

Reads a book from an OpenStax `osbooks-*` repository checkout:

    <repo>/collections/<slug>.collection.xml   book structure (chapters -> modules)
    <repo>/modules/<module-id>/index.cnxml     module content

and yields one Segment per paragraph, in reading order. Each segment keeps:

    locator   {module, para_id}
    metadata  {book, book_title, module, module_uuid, module_title, chapter,
               kind, license, terms: [{text, start, end}]}

`terms` are the author-tagged <term> spans, with offsets into Segment.text.
They are a free reference set for evaluating extraction and canonicalization.

Options (from SourceRef.options):
    collection         book slug, e.g. "biology-2e"  (required)
    include_exercises  include paragraphs inside exercise/problem/solution (default False)
    include_glossary   also emit one segment per glossary definition, kind="glossary" (default False)
    include_matter     include modules outside any chapter: preface, appendices (default False)
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from core.schema import Segment

NS = {
    "c": "http://cnx.rice.edu/cnxml",
    "col": "http://cnx.rice.edu/collxml",
    "md": "http://cnx.rice.edu/mdml",
}
EXERCISE_TAGS = {"exercise", "problem", "solution", "commentary"}
_WS = re.compile(r"\s+")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


# ---------------------------------------------------------------------- #
#  Book structure                                                          #
# ---------------------------------------------------------------------- #

@dataclass(frozen=True)
class ModuleRef:
    module_id: str
    chapter: Tuple[str, ...]   # subcollection titles from book root to this module


@dataclass
class Book:
    slug: str
    title: str
    uuid: Optional[str]
    license: Optional[str]
    modules: List[ModuleRef] = field(default_factory=list)


def read_collection(path: Path) -> Book:
    root = ET.parse(path).getroot()

    def md(name: str) -> Optional[str]:
        el = root.find(f".//md:{name}", NS)
        return el.text.strip() if el is not None and el.text else None

    lic_el = root.find(".//md:license", NS)
    book = Book(
        slug=md("slug") or path.name.split(".")[0],
        title=md("title") or path.name,
        uuid=md("uuid"),
        license=lic_el.get("url") if lic_el is not None else None,
    )

    def walk(content: ET.Element, chapter: Tuple[str, ...]) -> None:
        for child in content:
            tag = _local(child.tag)
            if tag == "module":
                book.modules.append(ModuleRef(child.get("document"), chapter))
            elif tag == "subcollection":
                title_el = child.find("md:title", NS)
                title = (title_el.text or "").strip() if title_el is not None else ""
                inner = child.find("col:content", NS)
                if inner is not None:
                    walk(inner, chapter + (title,))

    top = root.find("col:content", NS)
    if top is not None:
        walk(top, ())
    return book


# ---------------------------------------------------------------------- #
#  Paragraph rendering with term spans                                     #
# ---------------------------------------------------------------------- #

class _TextBuilder:
    """Appends text with whitespace collapsed, tracking the output length."""

    def __init__(self) -> None:
        self.parts: List[str] = []
        self.n = 0

    def _ends_with_space(self) -> bool:
        return bool(self.parts) and self.parts[-1].endswith(" ")

    def add(self, s: Optional[str]) -> None:
        if not s:
            return
        s = _WS.sub(" ", s)
        if self.n == 0:
            s = s.lstrip()
        elif s.startswith(" ") and self._ends_with_space():
            s = s[1:]
        if s:
            self.parts.append(s)
            self.n += len(s)

    def text(self) -> str:
        return "".join(self.parts)


def _render(el: ET.Element, buf: _TextBuilder, terms: List[Tuple[int, int]]) -> None:
    buf.add(el.text)
    for child in el:
        tag = _local(child.tag)
        if tag == "term":
            start = buf.n
            _render(child, buf, terms)
            terms.append((start, buf.n))
        elif tag in ("footnote", "media", "image"):
            pass
        elif tag == "newline":
            buf.add(" ")
        else:
            _render(child, buf, terms)
        buf.add(child.tail)


def render_para(el: ET.Element) -> Tuple[str, List[Dict[str, object]]]:
    """Plain text of a CNXML element plus its <term> spans as offsets into that text."""
    buf, raw = _TextBuilder(), []
    _render(el, buf, raw)
    text = buf.text().rstrip()
    out = []
    for start, end in raw:
        end = min(end, len(text))
        while start < end and text[start] == " ":
            start += 1
        while end > start and text[end - 1] == " ":
            end -= 1
        if end > start:
            out.append({"text": text[start:end], "start": start, "end": end})
    return text, out


# ---------------------------------------------------------------------- #
#  Module -> segments                                                      #
# ---------------------------------------------------------------------- #

def _module_meta(root: ET.Element) -> Tuple[str, Optional[str]]:
    title_el = root.find("c:title", NS)
    uuid_el = root.find(".//md:uuid", NS)
    title = (title_el.text or "").strip() if title_el is not None else ""
    return title, (uuid_el.text.strip() if uuid_el is not None and uuid_el.text else None)


def iter_book_segments(
    repo: Path,
    collection: str,
    domain_id: str,
    source_id: str,
    include_exercises: bool = False,
    include_glossary: bool = False,
    include_matter: bool = False,
) -> Iterator[Segment]:
    repo = Path(repo)
    coll_path = repo / "collections" / f"{collection}.collection.xml"
    if not coll_path.exists():
        raise FileNotFoundError(f"No collection {collection!r} in {repo}/collections")
    book = read_collection(coll_path)

    for ref in book.modules:
        if not ref.chapter and not include_matter:
            continue  # preface / appendices sit at the collection root
        mod_path = repo / "modules" / ref.module_id / "index.cnxml"
        if not mod_path.exists():
            continue
        root = ET.parse(mod_path).getroot()
        module_title, module_uuid = _module_meta(root)
        base_meta = {
            "book": book.slug,
            "book_title": book.title,
            "module": ref.module_id,
            "module_uuid": module_uuid,
            "module_title": module_title,
            "chapter": list(ref.chapter),
            "license": book.license,
        }

        content = root.find("c:content", NS)
        if content is not None:
            parent = {ch: p for p in content.iter() for ch in p}
            for n, para in enumerate(content.iter(f"{{{NS['c']}}}para")):
                in_exercise, p = False, parent.get(para)
                while p is not None:
                    if _local(p.tag) in EXERCISE_TAGS:
                        in_exercise = True
                        break
                    p = parent.get(p)
                if in_exercise and not include_exercises:
                    continue
                text, terms = render_para(para)
                if not text:
                    continue
                pid = para.get("id") or f"para-{n}"  # document order is stable
                yield Segment.make(
                    domain_id, source_id, text,
                    locator={"module": ref.module_id, "para_id": pid},
                    metadata={**base_meta, "kind": "exercise" if in_exercise else "para", "terms": terms},
                )

        if include_glossary:
            glossary = root.find("c:glossary", NS)
            for i, d in enumerate(glossary if glossary is not None else []):
                term_el, meaning_el = d.find("c:term", NS), d.find("c:meaning", NS)
                if term_el is None or meaning_el is None:
                    continue
                term_text, _ = render_para(term_el)
                text, terms = render_para(meaning_el)
                if not text:
                    continue
                yield Segment.make(
                    domain_id, source_id, text,
                    locator={"module": ref.module_id, "glossary": d.get("id") or str(i)},
                    metadata={**base_meta, "kind": "glossary", "term": term_text, "terms": terms},
                )
