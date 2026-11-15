"""Extraction tests. Skipped when no spaCy English model is installed."""

import pytest

spacy = pytest.importorskip("spacy")

from concepts.extract import GetConceptCandidates  # noqa: E402
from core.schema import Segment  # noqa: E402


def _load():
    for name in ("en_core_web_sm", "en_core_web_md", "en_core_web_lg"):
        try:
            return spacy.load(name)
        except OSError:
            continue
    pytest.skip("no spaCy English model installed")


@pytest.fixture(scope="module")
def ex():
    return GetConceptCandidates(nlp=_load())


TEXT = "Describe the charge of ions and the process of cellular respiration in eukaryotic cells."


def test_legacy_shape_matches_type(ex):
    out = ex.extract([TEXT, "", None])[0]
    assert set(out) == {
        "text", "noun_noun", "adj_noun", "coord_adj_noun", "single_nouns",
        "rake", "prep_nouns", "entities", "propn_seq", "pred_adj",
        "concepts_raw", "concepts_lemmas",
    }
    assert all(l == l.lower() for l in out["concepts_lemmas"])
    empty = ex.extract([TEXT, "", None])[1]
    assert empty["concepts_raw"] == [] and "text" in empty


def test_mentions_have_spans_and_agreement(ex):
    seg = Segment.make("example/biology/bio-majors", "test", TEXT)
    ms = ex.extract_mentions([seg])[0]
    assert ms, "expected mentions"
    for m in ms:
        assert m.domain_id == seg.domain_id and m.segment_id == seg.id
        assert 0 <= m.start_char < m.end_char <= len(TEXT)
        if m.form == "contiguous" and "'s" not in m.surface:
            assert TEXT[m.start_char:m.end_char] == m.surface
    inverted = [m for m in ms if m.form == "inverted"]
    assert any(m.surface == "ions charge" for m in inverted)
    assert TEXT[inverted[0].start_char:inverted[0].end_char] == "charge of ions"
    # ids are deterministic across runs
    assert [m.id for m in ms] == [m.id for m in ex.extract_mentions([seg])[0]]


def test_lemma_uses_the_candidates_own_tokens(ex):
    seg = Segment.make("example", "t", "Cells divide.")
    lemmas = {m.surface: m.lemma for m in ex.extract_mentions([seg])[0]}
    assert lemmas.get("Cells") == "cell"


@pytest.mark.parametrize("text, expected", [
    ("An acid-base reaction transfers a proton.", "acid-base reaction"),
    ("Henry\u2019s law relates gas solubility to pressure.", "Henry\u2019s law"),
    ("The American Marketing Association defines marketing broadly.", "American Marketing Association"),
    ("Ionizing radiation damages tissue.", "Ionizing radiation"),
    ("Silver chloride is insoluble.", "insoluble"),
    ("We state the second law of thermodynamics.", "second law of thermodynamics"),
    ("The half-life of carbon-14 is long.", "half-life"),
])
def test_recall_patterns(ex, text, expected):
    seg = Segment.make("example", "t", text)
    surfaces = {m.surface for m in ex.extract_mentions([seg])[0]}
    assert expected in surfaces, sorted(surfaces)


def test_merged_hyphen_spans_index_the_original_text(ex):
    text = "Use the factor-label method for wave-particle duality."
    seg = Segment.make("example", "t", text)
    for m in ex.extract_mentions([seg])[0]:
        if m.form == "contiguous":
            assert text[m.start_char:m.end_char] == m.surface
