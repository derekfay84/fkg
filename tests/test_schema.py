import pytest
from pydantic import ValidationError

from core.schema import (
    Concept, Domain, Edge, Mention, Method, Provenance, Relation, Segment,
    concept_id, slugify, split_concept_id,
)
from core.schema.ids import ancestors_of, parent_of

PROV = Provenance(method=Method.DETERMINISTIC, agent="test")
MAJ = "example/biology/bio-majors"
NON = "example/biology/bio-nonmajors"


def test_domain_ids_encode_the_tree():
    assert parent_of(MAJ) == "example/biology"
    assert parent_of("example") is None
    assert ancestors_of(MAJ) == ["example/biology", "example"]
    d = Domain(id=MAJ, kind="subdiscipline", label="Majors", owner="x")
    assert d.parent == "example/biology" and not d.is_root


@pytest.mark.parametrize("bad", ["Example", "example/", "/example", "example//bio", "bio majors"])
def test_invalid_domain_ids(bad):
    with pytest.raises(ValidationError):
        Domain(id=bad, kind="x", label="x", owner="x")


def test_concept_ids():
    cid = concept_id(MAJ, slugify("Cellular Respiration"))
    assert cid == f"{MAJ}#cellular-respiration"
    assert split_concept_id(cid) == (MAJ, "cellular-respiration")
    with pytest.raises(ValidationError):
        Concept(id=f"{NON}#x", domain_id=MAJ, slug="x", label="x", provenance=PROV)


def test_edge_scope_rules():
    a, b = f"{MAJ}#cell", f"{MAJ}#organelle"
    c = f"{NON}#cell"
    Edge.make(b, a, Relation.BROADER, provenance=PROV)
    Edge.make(a, c, Relation.CONFLICTS_WITH, provenance=PROV)
    with pytest.raises(ValidationError):
        Edge.make(a, c, Relation.BROADER, provenance=PROV)      # intra relation across domains
    with pytest.raises(ValidationError):
        Edge.make(a, b, Relation.EXACT_MATCH, provenance=PROV)  # mapping inside one domain
    with pytest.raises(ValidationError):
        Edge.make(a, a, Relation.RELATED, provenance=PROV)


def test_segment_and_mention():
    s = Segment.make(MAJ, "demo-source", "Describe cellular respiration.", locator={"row": 3})
    assert s.id == Segment.make(MAJ, "demo-source", "Describe cellular respiration.", locator={"row": 3}).id
    with pytest.raises(ValidationError):
        Mention(id="m", domain_id=MAJ, segment_id=s.id, surface="x", lemma="x",
                start_char=5, end_char=5, extractors=["rake"], provenance=PROV)
