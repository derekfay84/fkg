from pathlib import Path

import pytest

from core.domains import DomainRegistry, DomainRegistryError
from core.federation import can_see, visible_owners
from core.schema import Contract, Domain, Visibility

ROOT = Path(__file__).resolve().parents[1] / "domains"
MAJ = "example/biology/bio-majors"
NON = "example/biology/bio-nonmajors"


@pytest.fixture(scope="module")
def reg():
    return DomainRegistry.from_directory(ROOT)


def test_loads_example_tree(reg):
    assert {d.id for d in reg} == {"example", "example/biology", MAJ, NON}
    assert [d.id for d in reg.children("example/biology")] == [MAJ, NON]
    assert [d.id for d in reg.scope_chain(MAJ)] == [MAJ, "example/biology", "example"]
    assert [d.id for d in reg.siblings(MAJ)] == [NON]
    assert {d.id for d in reg.leaves()} == {MAJ, NON}


def test_policy_inheritance(reg):
    maj, non = reg.effective_policy(MAJ), reg.effective_policy(NON)
    assert maj.min_extractor_agreement == 2          # overridden
    assert non.min_extractor_agreement == 1          # inherited from root
    assert maj.prompt_version == non.prompt_version == "v0"
    assert [i for i, _ in reg.context_chain(MAJ)] == ["example", "example/biology", MAJ]


def test_memberships_cross_the_tree(reg):
    assert [d.id for d in reg.members_of("market/us-higher-ed")] == [MAJ, NON]
    assert [d.id for d in reg.members_of("audience/majors")] == [MAJ]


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
