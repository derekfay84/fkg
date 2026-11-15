# federated-knowledge-graph

Concepts extracted deterministically with spaCy, canonicalized within each domain by
an LLM, and linked across domains through published contracts and crosswalk edges.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the model and the decisions
behind it.

## Data

The example domains are seven OpenStax books (biology, chemistry, business).
Fetch their CNXML sources (no images, ~40 MB) into `data/`, which is not committed:

```bash
scripts/fetch_openstax.sh
```

OpenStax content is CC BY-NC-SA 4.0 for these books; attribution is carried in each
segment's `metadata.license`.

## Quick look

```python
from core.domains import DomainRegistry
reg = DomainRegistry.from_directory("domains")
print(reg.tree())
reg.effective_policy("openstax/biology/biology-2e")
```

```python
from nlp import NLPModelSpec, NLPModelManager
from concepts.extract import GetConceptCandidates

ex = GetConceptCandidates(nlp=NLPModelManager.get(NLPModelSpec()))
from core.sources import load_segments
segs = list(load_segments(reg.get("openstax/biology/biology-2e")))
ex.extract_mentions(segs[:10])
```

## Build

```bash
python -m core.pipeline build --model en_core_web_md      # all seven books, ~4 min
python -m core.pipeline canonicalize                       # deterministic judge, seconds
python -m core.pipeline canonicalize openstax/chemistry \
    --judge ollama --llm-model llama3.1 --max-llm 200      # LLM judge for hypotheses
```

## Tests

```bash
pytest            # extraction tests skip if no spaCy English model is installed
```
