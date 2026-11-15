from pathlib import Path

import pytest

from core.domains import DomainRegistry
from core.schema import Domain, SourceRef
from core.sources import REPO_ROOT, expand_uri, load_segments
from core.sources.openstax import iter_book_segments, read_collection

FIX = Path(__file__).parent / "fixtures" / "osbooks-mini"
DOM = "openstax/chemistry/mini-book"


def test_collection_structure():
    book = read_collection(FIX / "collections" / "mini-book.collection.xml")
    assert (book.slug, book.title) == ("mini-book", "Mini Book")
    assert book.license.endswith("/by/4.0/")
    assert [(m.module_id, m.chapter) for m in book.modules] == [
        ("m00001", ("The Chemistry of Life",)), ("m99999", ("The Chemistry of Life",)),
    ]


def test_paragraph_segments_and_term_spans():
    segs = list(iter_book_segments(FIX, "mini-book", DOM, "openstax"))
    assert len(segs) == 1                      # blank para skipped, exercise skipped, missing module skipped
    s = segs[0]
    assert s.text == "All matter is made of elements, and water is H2O."
    assert s.locator == {"module": "m00001", "para_id": "p1"}
    assert s.metadata["module_title"] == "Atoms and Water"
    assert s.metadata["chapter"] == ["The Chemistry of Life"]
    (t,) = s.metadata["terms"]
    assert s.text[t["start"]:t["end"]] == t["text"] == "elements"


def test_optional_exercises_and_glossary():
    segs = list(iter_book_segments(FIX, "mini-book", DOM, "openstax",
                                   include_exercises=True, include_glossary=True))
    kinds = [s.metadata["kind"] for s in segs]
    assert kinds == ["para", "exercise", "glossary"]
    g = segs[-1]
    assert g.metadata["term"] == "element" and g.text.startswith("a substance")


def test_segment_ids_are_stable():
    a = [s.id for s in iter_book_segments(FIX, "mini-book", DOM, "openstax")]
    b = [s.id for s in iter_book_segments(FIX, "mini-book", DOM, "openstax")]
    assert a == b


def test_load_segments_dispatch_and_env():
    d = Domain(id=DOM, kind="book", label="Mini", owner="x", sources=[
        SourceRef(id="openstax", kind="openstax-cnxml", uri="${FIXTURES}/osbooks-mini",
                  options={"collection": "mini-book"}),
    ])
    import os
    os.environ["FIXTURES"] = str(FIX.parent)
    try:
        assert len(list(load_segments(d))) == 1
    finally:
        del os.environ["FIXTURES"]
    assert expand_uri("${FKG_DATA_ROOT}/x", env={}) == str(REPO_ROOT / "data") + "/x"
    with pytest.raises(KeyError):
        expand_uri("${NOPE_NOT_SET}/x", env={})


DATA = REPO_ROOT / "data" / "raw" / "openstax"


@pytest.mark.skipif(not DATA.exists(), reason="OpenStax data not fetched (scripts/fetch_openstax.sh)")
def test_every_book_domain_loads():
    reg = DomainRegistry.from_directory(REPO_ROOT / "domains")
    for d in reg.leaves():
        first = next(iter(load_segments(d)))
        assert first.domain_id == d.id and first.text
