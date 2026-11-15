# ./core/domains/registry.py
"""
DomainRegistry: loads the ownership tree from `domains/**/domain.yaml` and
answers structural questions (ancestors, children, scope chain, effective
policy, memberships).

On disk the folder path *is* the domain id:

    domains/example/domain.yaml                    -> "example"
    domains/example/biology/bio-majors/domain.yaml -> "example/biology/bio-majors"

Every intermediate folder must have its own domain.yaml, so the tree has no
gaps and every non-root domain has exactly one parent.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple, Union

import yaml

from core.schema.domain import CanonicalizationPolicy, Domain
from core.schema.ids import ancestors_of, in_subtree

DOMAIN_FILE = "domain.yaml"


class DomainRegistryError(ValueError):
    pass


class DomainRegistry:
    def __init__(self, domains: Iterable[Domain]):
        self._by_id: Dict[str, Domain] = {}
        for d in domains:
            if d.id in self._by_id:
                raise DomainRegistryError(f"Duplicate domain id: {d.id}")
            self._by_id[d.id] = d

        self._children: Dict[str, List[str]] = defaultdict(list)
        self._members: Dict[str, List[str]] = defaultdict(list)
        for d in self._by_id.values():
            if d.parent is not None:
                if d.parent not in self._by_id:
                    raise DomainRegistryError(
                        f"Domain {d.id!r} has no parent domain {d.parent!r}. "
                        f"Every level of the tree needs its own {DOMAIN_FILE}."
                    )
                self._children[d.parent].append(d.id)
            for m in d.memberships:
                self._members[m.group].append(d.id)
        for kids in self._children.values():
            kids.sort()

    # ------------------------------------------------------------------ #
    #  Loading                                                             #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_directory(cls, root: Union[str, Path]) -> "DomainRegistry":
        root = Path(root)
        domains: List[Domain] = []
        for path in sorted(root.rglob(DOMAIN_FILE)):
            folder_id = path.parent.relative_to(root).as_posix()
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            declared = data.setdefault("id", folder_id)
            if declared != folder_id:
                raise DomainRegistryError(
                    f"{path}: id {declared!r} does not match its folder {folder_id!r}."
                )
            try:
                domains.append(Domain.model_validate(data))
            except Exception as e:  # pydantic.ValidationError, with file context
                raise DomainRegistryError(f"{path}: {e}") from e
        return cls(domains)

    # ------------------------------------------------------------------ #
    #  Lookup                                                              #
    # ------------------------------------------------------------------ #

    def __contains__(self, domain_id: str) -> bool:
        return domain_id in self._by_id

    def __iter__(self) -> Iterator[Domain]:
        return iter(sorted(self._by_id.values(), key=lambda d: d.id))

    def __len__(self) -> int:
        return len(self._by_id)

    def get(self, domain_id: str) -> Domain:
        try:
            return self._by_id[domain_id]
        except KeyError:
            raise DomainRegistryError(f"Unknown domain: {domain_id}") from None

    def roots(self) -> List[Domain]:
        return [d for d in self if d.is_root]

    def children(self, domain_id: str) -> List[Domain]:
        return [self._by_id[c] for c in self._children.get(domain_id, [])]

    def siblings(self, domain_id: str) -> List[Domain]:
        parent = self.get(domain_id).parent
        if parent is None:
            return [d for d in self.roots() if d.id != domain_id]
        return [d for d in self.children(parent) if d.id != domain_id]

    def ancestors(self, domain_id: str) -> List[Domain]:
        """Nearest first: parent, grandparent, ..., root."""
        self.get(domain_id)
        return [self._by_id[a] for a in ancestors_of(domain_id)]

    def descendants(self, domain_id: str) -> List[Domain]:
        return [d for d in self if d.id != domain_id and in_subtree(d.id, domain_id)]

    def leaves(self) -> List[Domain]:
        return [d for d in self if not self._children.get(d.id)]

    def members_of(self, group: str) -> List[Domain]:
        return [self._by_id[i] for i in sorted(self._members.get(group, []))]

    def groups(self) -> Dict[str, List[str]]:
        return {g: sorted(ids) for g, ids in self._members.items()}

    # ------------------------------------------------------------------ #
    #  Inheritance                                                         #
    # ------------------------------------------------------------------ #

    def scope_chain(self, domain_id: str) -> List[Domain]:
        """
        Lookup order for canonicalization: the domain itself, then its
        ancestors nearest-first. A mention is resolved against the first scope
        that has a matching published concept (lexical scoping).
        """
        return [self.get(domain_id), *self.ancestors(domain_id)]

    def effective_policy(self, domain_id: str) -> CanonicalizationPolicy:
        """Merge policies root -> leaf; a child's non-None fields override."""
        merged: Dict[str, object] = {}
        for d in reversed(self.scope_chain(domain_id)):
            merged.update(d.policy.model_dump(exclude_none=True))
        return CanonicalizationPolicy(**merged)

    def context_chain(self, domain_id: str) -> List[Tuple[str, str]]:
        """(domain_id, description) pairs root -> leaf, for LLM prompts."""
        return [
            (d.id, d.description)
            for d in reversed(self.scope_chain(domain_id))
            if d.description
        ]

    # ------------------------------------------------------------------ #
    #  Diagnostics                                                         #
    # ------------------------------------------------------------------ #

    def tree(self, domain_id: Optional[str] = None, _depth: int = 0) -> str:
        """Indented text rendering of the ownership tree."""
        nodes = [self.get(domain_id)] if domain_id else self.roots()
        lines: List[str] = []
        for d in nodes:
            tags = f"  [{', '.join(m.group for m in d.memberships)}]" if d.memberships else ""
            lines.append(f"{'  ' * _depth}{d.id.rsplit('/', 1)[-1]} ({d.kind}){tags}")
            for c in self.children(d.id):
                lines.append(self.tree(c.id, _depth + 1))
        return "\n".join(lines)
