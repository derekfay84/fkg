# Federated Knowledge Graph — Architecture

## What "federated" means here

A **domain** is any localized, self-contained structure: a product area, a book,
a chapter, a business unit. Domains nest. Each domain owns its own graph: its own
concepts, its own canonicalization policy, its own decisions about what to publish.
Domains are allowed to disagree with each other and with their ancestors.

The shared layer is not a single canonical vocabulary. It is the set of concepts that
domains have **published under a contract**, plus **crosswalk edges** between them.

## Decisions so far

| Decision | Choice | Why |
|---|---|---|
| Deterministic base | spaCy extractors produce every candidate | Reproducible, auditable; the LLM never invents concepts |
| LLM role | Adjudicates candidates that blocking has paired | Keeps cost bounded and every judgement cacheable |
| Domain shape | One recursive `Domain` type; `kind` is a label only | Works for any level without code changes |
| Ownership | Tree: one parent, encoded in the id path | Unambiguous owner, inheritance, and publish target |
| Other groupings | `memberships` (market, audience, discipline, …) | Filterable views without ownership semantics |
| Concept identity | `<domain-id>#<slug>`, never reassigned | Links are edges between ids; nothing is merged across domains |
| Canonicalization scope | Own domain, then ancestors' published concepts (lexical scoping) | The LLM is asked "same as what my ancestors mean?", with their context |
| Disagreement | `conflictsWith` edges, recorded as data | Parts of the graph may contradict the whole |
| Relations | SKOS: `broader/narrower/related` inside a domain; `exactMatch/closeMatch/broadMatch/narrowMatch/relatedMatch` + `conflictsWith` across | Standard semantics; schema enforces which side of the boundary each lives on |
| Provenance | Required on every Mention, Concept, Edge | `method` (deterministic/llm/human/imported), agent, version, decision id |

### Known trade-off: path ids

Because the domain id is its path, **re-parenting a domain changes its id and the
ids of all its concepts**. That keeps the tree honest and the ids readable, but a
move needs a migration that writes `exactMatch` edges from old ids to new ones.
If moves turn out to be common, switch to opaque ids plus a `parent` field.

## Layout

```
core/
  schema/       ids, provenance, Domain/Contract/Policy, Segment/Mention/Concept/Edge
  domains/      DomainRegistry: load domains/**/domain.yaml, tree, inheritance, memberships
  federation/   visibility (contracts); next: marketplace, crosswalk, views
  sources/      adapters: openstax-cnxml (paragraph segments + <term> spans), csv
domains/        one folder per domain; folder path == domain id
                (openstax/{biology,chemistry,business}/<book>)
scripts/        fetch_openstax.sh -> data/raw/openstax (not committed)
concepts/       spaCy extractors -> legacy dicts and core.schema.Mention
nlp/           spaCy model spec + cached loading
process_text/  text cleanup
transformer_models/  bi-/cross-encoder scorers (for blocking and crosswalks)
tests/
```

`concepts/`, `nlp/`, `process_text/` and `transformer_models/` move under `core/`
(extraction, scoring) once the pipeline above them exists.

## Pipeline (per domain)

1. **Sources -> Segments** — `core.sources.load_segments(domain)` reads `domain.yaml` sources.
   OpenStax segments carry the author-tagged `<term>` spans as a reference set.
2. **Segments -> Mentions** — `GetConceptCandidates.extract_mentions`. Spans, lemma keys,
   extractor agreement. No filtering.
3. **Mentions -> local candidates** — group by lemma key; apply
   `min_extractor_agreement`; drop subsumed singles.
4. **Canonicalize** — block candidates (lemma, string similarity, embedding kNN) against
   the domain's own concepts and ancestors' published ones; LLM decides
   same / broader / narrower / related / distinct; cache every decision.
5. **Publish** — concepts with a status in `contract.publish_statuses` become visible
   per `contract.visibility`.

## Federation (across domains)

- **Visibility** — `core.federation.can_see(registry, viewer, owner)`.
- **Crosswalk** (next) — for visible pairs, block + LLM to propose mapping edges with
  confidence and rationale.
- **Views** (next) — a domain alone; a domain plus what it can see; a membership group;
  the whole enterprise.

## Open questions

- Which LLM, and local (Ollama) vs hosted.
- Storage beyond files + networkx.
- Chapter-level domains under each book: declared by hand or generated from the
  collection structure.
- Shared modules: the two chemistry books reuse most modules, so identical text
  appears in two domains. Mapping those concepts is a good first crosswalk test.
