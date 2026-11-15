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

```bash
python -m core.pipeline build [domain ...]          # sources -> segments -> mentions -> candidates
python -m core.pipeline canonicalize [domain ...]   # candidates -> concepts + edges
    --judge rules|anthropic|ollama  --llm-model ID  --embed BIENCODER  --max-llm N
```

Outputs go to `data/build/<domain-id>/` (gitignored).

1. **Sources -> Segments** — `core.sources.load_segments(domain)`. OpenStax segments are
   paragraphs (preface/appendices and exercises off by default) and carry the
   author-tagged `<term>` spans as a reference set.
2. **Segments -> Mentions** — nine deterministic extractors (`concepts/extract.py`);
   hyphenated compounds are merged first. Recall of tagged terms: ~93%.
3. **Mentions -> Candidates** — `core.aggregate`: group by lemma key; evidence (freq,
   segment/unit freq, standalone freq, extractor agreement, term support); drop with
   reasons (`agreement<k`, `only-nested`, `no-alpha`).
4. **Candidates -> Concepts** — `core.canonicalize`:
   - *filter*: `min_seg_freq`, and **specificity** — weighted log-odds z (Monroe et al.
     2008) against each other subject; generic only if not characteristic relative to
     *any* of them, so homonyms ('cell' in chemistry) survive;
   - *propose*: orthographic / shared-surface / inversion / abbreviation (`same`),
     head-noun (`broader`), embedding neighbours (`same?`, optional);
   - *decide*: rule decisions for deterministic `same`; the configured judge for
     hypotheses (LLM backends: Anthropic, Ollama); every decision in an append-only
     cache keyed by domain, pair, hypothesis, judge and prompt version;
   - *merge*: union-find over `same` -> `Concept` (label, aliases, lemma keys,
     attributes); `broader`/`related` -> SKOS `Edge`s with the decision id as provenance.
5. **Publish** (next) — concepts with a status in `contract.publish_statuses` become
   visible per `contract.visibility`.

## Federation (across domains)

- **Visibility** — `core.federation.can_see(registry, viewer, owner)`.
- **Crosswalk** (next) — for visible pairs, block + LLM to propose mapping edges with
  confidence and rationale.
- **Views** (next) — a domain alone; a domain plus what it can see; a membership group;
  the whole enterprise.

## Open questions

- Which LLM judge (Anthropic vs local Ollama) and model; prompt `v0` is in
  `core/canonicalize/judge.py`.
- Storage beyond files + networkx.
- Chapter-level domains under each book: declared by hand or generated from the
  collection structure.
- Shared modules: the two chemistry books reuse most modules, so identical text
  appears in two domains. Mapping those concepts is a good first crosswalk test.
