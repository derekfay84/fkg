from pathlib import Path

import pytest

from core.domains import DomainRegistry, DomainRegistryError
from core.federation import can_see, visible_owners
from core.schema import Contract, Domain, Visibility

ROOT = Path(__file__).resolve().parents[1] / "domains"
BIO = "openstax/biology"
BIO2E = f"{BIO}/biology-2e"
AP = f"{BIO}/biology-ap-courses"
CONCEPTS = f"{BIO}/concepts-biology"
CHEM2E = "openstax/chemistry/chemistry-2e"
MKT = "openstax/business/principles-marketing"


@pytest.fixture(scope="module")
def reg():
    return DomainRegistry.from_directory(ROOT)


def test_loads_openstax_tree(reg):
    assert len(reg) == 11
    assert [d.id for d in reg.children("openstax")] == [
        "openstax/biology", "openstax/business", "openstax/chemistry",
    ]
    assert [d.id for d in reg.children(BIO)] == [BIO2E, AP, CONCEPTS]
    assert [d.id for d in reg.scope_chain(BIO2E)] == [BIO2E, BIO, "openstax"]
    assert len(reg.leaves()) == 7
    assert all(d.kind == "book" and d.sources for d in reg.leaves())


def test_policy_inheritance(reg):
    assert reg.effective_policy(BIO2E).min_extractor_agreement == 2   # overridden
    assert reg.effective_policy(AP).min_extractor_agreement == 1      # inherited from root
    assert reg.effective_policy(MKT).prompt_version == "v0"
    assert [i for i, _ in reg.context_chain(BIO2E)] == ["openstax", BIO, BIO2E]


def test_memberships_cross_the_tree(reg):
    assert [d.id for d in reg.members_of("area/natural-sciences")] == [BIO, "openstax/chemistry"]
    assert set(d.id for d in reg.members_of("audience/undergraduate-majors")) == {
        BIO2E, CHEM2E, "openstax/chemistry/chemistry-atoms-first-2e",
    }


def test_visibility_on_real_tree(reg):
    assert can_see(reg, AP, BIO2E)         # sibling books
    assert can_see(reg, BIO2E, BIO)        # book sees its subject
    assert not can_see(reg, CHEM2E, BIO2E) # different subject, sibling-scoped contract
    assert can_see(reg, CHEM2E, BIO)       # subjects are siblings of each other


def test_missing_parent_is_rejected():
    with pytest.raises(DomainRegistryError, match="no parent"):
        DomainRegistry([Domain(id="a/b", kind="x", label="x", owner="x")])


def test_folder_must_match_id(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "domain.yaml").write_text("id: b\nkind: x\nlabel: x\nowner: x\n")
    with pytest.raises(DomainRegistryError, match="does not match"):
        DomainRegistry.from_directory(tmp_path)


def _d(id_, vis=None):
    return Domain(id=id_, kind="x", label=id_, owner="x",
                  contract=Contract(visibility=vis) if vis else None)


def test_visibility_rules():
    reg = DomainRegistry([
        _d("r", Visibility.PRIVATE), _d("r/a", Visibility.PARENT), _d("r/b", Visibility.SIBLINGS),
        _d("r/c"), _d("r/a/x", Visibility.PUBLIC), _d("q", Visibility.PRIVATE),
    ])
    assert can_see(reg, "r/a/x", "r")          # descendants see ancestors' published concepts
    assert not can_see(reg, "q", "r")          # private: outsiders can't
    assert can_see(reg, "r", "r/a")            # parent visibility: publish up
    assert not can_see(reg, "r/b", "r/a")      # ...but not to siblings
    assert can_see(reg, "r/a", "r/b")          # siblings visibility
    assert can_see(reg, "r/a/x", "r/b")        # ...including siblings' subtrees
    assert not can_see(reg, "r", "r/c")        # no contract: nothing published
    assert can_see(reg, "q", "r/a/x")          # public
    assert set(visible_owners(reg, "r/b")) == {"r", "r/b", "r/a/x"}
