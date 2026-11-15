from core.aggregate import ConceptCandidate
from core.canonicalize.cache import DecisionCache, decide_with_cache
from core.canonicalize.judge import LLMJudge, Question, RuleJudge, Side, parse_decision, render_prompt
from core.canonicalize.merge import best_label, merge
from core.canonicalize.rules import (
    abbreviations, head_hypotheses, inversions, orthographic_variants, variant_key,
)
from core.canonicalize.specificity import is_specific, log_odds_z, score_specificity
from core.schema import Relation, Segment

D = "openstax/chemistry/chemistry-2e"


def C(key, freq=10, surfaces=None, **kw):
    return ConceptCandidate(domain_id=D, key=key, label=key, n_tokens=len(key.split()), freq=freq,
                            seg_freq=freq, unit_freq=1, standalone_freq=freq, max_agreement=1,
                            extractors={}, surfaces=surfaces or {key: freq}, **kw)


# ---- rules -------------------------------------------------------------- #

def test_variant_key():
    assert variant_key("acid–base reaction") == variant_key("acid-base reaction") == "acid base reaction"
    assert variant_key("henry's law") == "henry law"


def test_orthographic_and_shared_surface():
    props = orthographic_variants([
        C("acid-base reaction"), C("acid base reaction"),
        C("specie", surfaces={"species": 40}), C("species", surfaces={"species": 3}),
    ])
    pairs = {(p.a, p.b, p.rule) for p in props}
    assert ("acid-base reaction", "acid base reaction", "orthographic") in pairs
    assert ("specie", "species", "shared-surface") in pairs


def test_inversion():
    (p,) = inversions([C("charge of ion"), C("ion charge"), C("ion")])
    assert {p.a, p.b} == {"charge of ion", "ion charge"} and p.hypothesis == "same"


def test_abbreviation_mining():
    seg = Segment.make(D, "t", "The standard hydrogen electrode (SHE) is the reference.")
    (p,) = abbreviations([C("standard hydrogen electrode"), C("she")], [seg])
    assert (p.a, p.b, p.rule) == ("standard hydrogen electrode", "she", "abbreviation")


def test_gloss_is_not_an_abbreviation():
    seg = Segment.make(D, "t", "Count the number of molecules (moles) of gas.")
    assert abbreviations([C("molecules"), C("moles")], [seg]) == []


def test_head_hypotheses_prefer_longest_parent():
    props = head_hypotheses([C("polar covalent bond"), C("covalent bond"), C("bond"), C("law of mass")])
    got = {(p.a, p.b) for p in props}
    assert ("polar covalent bond", "covalent bond") in got
    assert ("covalent bond", "bond") in got
    assert ("polar covalent bond", "bond") not in got


# ---- specificity -------------------------------------------------------- #

def test_log_odds_separates_domain_terms_from_generic():
    z = log_odds_z({"enthalpy": 300, "example": 300}, {"example": 900, "market": 900})
    assert z["enthalpy"] > 5 > abs(z["example"])
    c = C("example")
    assert not is_specific(c, z["example"], 1.96, in_background=True)
    assert is_specific(C("rare"), -1.0, 1.96, in_background=False)
    assert is_specific(C("x", term_support=1), -5.0, 1.96, in_background=True)


# ---- judges and cache --------------------------------------------------- #

def _q(a="heat", b="thermal energy", hyp="same", rule="embedding"):
    return Question(domain_id=D, context=[("openstax", "Open textbooks."), (D, "General chemistry.")],
                    a=Side(key=a, label=a, freq=5, examples=["Heat flows."]),
                    b=Side(key=b, label=b, freq=3), hypothesis=hyp, rule=rule)


def test_prompt_and_parse():
    p = render_prompt(_q(), "v0")
    assert "General chemistry." in p and '"heat"' in p and "Heat flows." in p
    d = parse_decision('Sure! {"relation": "Same", "confidence": 1.4, "rationale": "synonyms"}', _q(), "llm:x", "v0")
    assert (d.relation, d.confidence) == ("same", 1.0)
    bad = parse_decision("no idea", _q(), "llm:x", "v0")
    assert bad.relation == "distinct" and bad.confidence == 0.0


class FakeBackend:
    name = "fake:model"

    def __init__(self):
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        return '{"relation": "broader", "confidence": 0.8, "rationale": "a includes b"}'


def test_cache_replays_and_flips(tmp_path):
    backend = FakeBackend()
    judge = LLMJudge(backend)
    cache = DecisionCache(tmp_path / "decisions.jsonl")
    d1, asked1 = decide_with_cache(judge, [_q("bond", "ionic bond", "broader", "head-noun")], cache)
    assert asked1 == 1 and d1[0].relation == "broader"
    # same pair, reversed order, from a fresh cache object on the same file
    cache2 = DecisionCache(tmp_path / "decisions.jsonl")
    d2, asked2 = decide_with_cache(judge, [_q("ionic bond", "bond", "broader", "head-noun")], cache2)
    assert asked2 == 0 and backend.calls == 1
    assert d2[0].relation == "narrower" and (d2[0].a, d2[0].b) == ("ionic bond", "bond")


# ---- merge -------------------------------------------------------------- #

def test_merge_clusters_labels_and_edges():
    cands = [C("dna", 50, {"DNA": 50}), C("deoxyribonucleic acid", 5),
             C("ionic bond", 20, {"ionic bonds": 15, "ionic bond": 5}), C("bond", 80)]
    rules = RuleJudge()
    qs = [_q("deoxyribonucleic acid", "dna", "same", "abbreviation"),
          _q("ionic bond", "bond", "broader", "head-noun")]
    decs = [(d, f"k{i}") for i, d in enumerate(rules.decide(qs))]
    concepts, edges = merge(D, cands, decs)
    by_label = {c.label: c for c in concepts}
    assert set(by_label) == {"DNA", "ionic bond", "bond"}
    dna = by_label["DNA"]
    assert dna.id == f"{D}#dna" and "deoxyribonucleic acid" in dna.aliases and dna.attributes["members"] == 2
    (e,) = edges
    assert e.relation is Relation.BROADER
    assert (e.source, e.target) == (f"{D}#ionic-bond", f"{D}#bond")   # ionic bond skos:broader bond
    assert e.provenance.decision_id == "k1"


def test_best_label_prefers_exact_lowercase_surface():
    assert best_label(C("atom", surfaces={"Atom": 3, "atom": 9, "atoms": 40})) == "atom"
    assert best_label(C("henry's law", surfaces={"Henry’s law": 4})) == "Henry’s law"
    assert best_label(C("orbital", surfaces={"orbitals": 9})) == "orbital"


def test_homonym_stays_specific_against_per_subject_backgrounds():
    # "example" is 10% of every subject's mentions; "cell" is 20% of chemistry,
    # 90% of biology, 1% of business.
    chem = [C("cell", 200), C("example", 100), C("enthalpy", 700)]
    bio = [C("cell", 9000), C("example", 1000)]
    biz = [C("cell", 20), C("example", 198), C("market", 1762)]
    z = score_specificity(chem, [bio, biz])
    assert z["cell"] > 1.96          # characteristic of chemistry relative to business
    assert z["example"] < 1.96       # generic against both
    pooled = score_specificity(chem, [bio + biz])
    assert pooled["cell"] < 0        # what a pooled background does
