# federated-knowledge-graph

Concepts extracted deterministically with spaCy, canonicalized within each domain by
an LLM, and linked across domains through published contracts and crosswalk edges.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the model and the decisions
behind it.

## Quick look

```python
from core.domains import DomainRegistry
reg = DomainRegistry.from_directory("domains")
print(reg.tree())
reg.effective_policy("example/biology/bio-majors")
```

```python
from nlp import NLPModelSpec, NLPModelManager
from concepts.extract import GetConceptCandidates
from core.schema import Segment

ex = GetConceptCandidates(nlp=NLPModelManager.get(NLPModelSpec()))
seg = Segment.make("example/biology/bio-majors", "demo", "Describe the charge of ions.")
ex.extract_mentions([seg])[0]
```

## Tests

```bash
pytest            # extraction tests skip if no spaCy English model is installed
```
