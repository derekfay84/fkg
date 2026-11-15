from core.aggregate import aggregate, candidate_key, kept
from core.eval.overlap import key_overlap
from core.schema import CanonicalizationPolicy, Mention, Method, Provenance, Segment

P = Provenance(method=Method.DETERMINISTIC, agent="test")
D = "openstax/chemistry/chemistry-2e"


def _m(seg, s, e, surface, lemma, extractors):
    return Mention(id=f"{seg.id}-{s}-{e}", domain_id=D, segment_id=seg.id, surface=surface,
                   lemma=lemma, start_char=s, end_char=e, extractors=extractors, provenance=P)


def _fixture():
    t1 = "Ionic bonds form between ions."
    t2 = "An ionic bond is strong; ions attract."
    s1 = Segment.make(D, "t", t1, locator={"module": "m1"},
                      metadata={"terms": [{"text": "ionic bonds", "start": 0, "end": 11}]})
    s2 = Segment.make(D, "t", t2, locator={"module": "m2"}, metadata={"terms": []})
    m1 = [_m(s1, 0, 11, "Ionic bonds", "ionic bond", ["adj_noun", "rake"]),
          _m(s1, 6, 11, "bonds", "bond", ["single_nouns"]),
          _m(s1, 25, 29, "ions", "ion", ["single_nouns"])]
    m2 = [_m(s2, 3, 13, "ionic bond", "ionic bond", ["adj_noun"]),
          _m(s2, 9, 13, "bond", "bond", ["single_nouns"]),
          _m(s2, 25, 29, "ions", "ion", ["single_nouns", "rake"])]
    return [s1, s2], [m1, m2]


def test_grouping_and_evidence():
    segs, ms = _fixture()
    by = {c.key: c for c in aggregate(D, segs, ms, CanonicalizationPolicy(min_extractor_agreement=1))}
    ib = by["ionic bond"]
    assert (ib.freq, ib.seg_freq, ib.unit_freq, ib.max_agreement, ib.term_support) == (2, 2, 2, 2, 1)
    assert ib.extractors == {"adj_noun": 2, "rake": 1}
    assert ib.label == "Ionic bonds" or ib.label == "ionic bond"
    assert by["bond"].standalone_freq == 0          # always nested in "ionic bond"
    assert not by["bond"].kept and by["bond"].drop_reason == "only-nested"
    assert by["ion"].kept


def test_agreement_threshold_and_term_support():
    segs, ms = _fixture()
    by = {c.key: c for c in aggregate(D, segs, ms, CanonicalizationPolicy(min_extractor_agreement=2))}
    assert by["ionic bond"].kept                    # agreement 2 (and a reference term)
    assert by["ion"].kept                           # one mention has agreement 2
    assert candidate_key("Henry’s  Law") == "henry's law"


def test_overlap():
    segs, ms = _fixture()
    a = kept(aggregate(D, segs, ms, CanonicalizationPolicy()))
    r = key_overlap(a, a)
    assert r["jaccard"] == 1.0 and r["weighted_jaccard"] == 1.0 and not r["only_a"]
