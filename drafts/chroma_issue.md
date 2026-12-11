<!-- Chroma bug report form. Title:
[Bug]: SentenceTransformerEmbeddingFunction reuses a cached model across revisions
Paste "What happened?", "Versions" and "Relevant log output" into the matching form fields. -->

### What happened?

`SentenceTransformerEmbeddingFunction` caches loaded models in a class-level dict keyed by `model_name` only:

```python
if model_name not in self.models:
    self.models[model_name] = SentenceTransformer(
        model_name_or_path=model_name, device=device, **kwargs
    )
self._model = self.models[model_name]
```

`device` and `**kwargs` are not part of the key. Once one instance has loaded a model, every later instance with the same `model_name` gets that model, whatever `revision` (or other loader kwarg, or device) it asks for. The instance still reports its own arguments in `get_config()`, so the collection configuration records the revision that was asked for, not the one that was used.

```python
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction as EF

repo = "amitrajula/ragskew-demo-embedder"
a = EF(model_name=repo, revision="03b7602df29732ab39ec5ed378b6837008ecc268")
b = EF(model_name=repo, revision="52be21032033ed39928830c39998fe88ac5f92a6")
assert b._model is a._model      # passes: b embeds with revision 03b7602's weights
print(b.get_config()["kwargs"])  # {'revision': '52be21032033ed39928830c39998fe88ac5f92a6'}
```

This bites when one process holds two versions of an embedding model, for example a job that re-embeds a collection after an embedding-model upgrade. I reproduced that end to end with a test-fixture repo that has two revisions of one model ID: `03b7602` holds the `all-MiniLM-L6-v2` weights and `52be210` holds the `paraphrase-MiniLM-L6-v2` weights (both 384-dim, so one is a drop-in for the other). One process built `kb_rev_a` with revision `03b7602`, then re-embedded the same 24 documents into `kb_rev_b` with revision `52be210`. A fresh process then compared `kb_rev_b` with a collection built only with `52be210`, and queried both:

| | Shared cache (current behaviour) | Cache cleared between the two functions |
| --- | --- | --- |
| Revision recorded in `kb_rev_b`'s configuration | `52be210` | `52be210` |
| Stored vectors vs. revision `03b7602`'s vectors (mean cosine) | 1.0 | 0.514 |
| Stored vectors vs. correct `52be210` vectors (mean cosine) | 0.514 | 1.0 |
| Top-3 results matching the correctly built collection (recall@3) | 0.68 | 1.0 |

So `kb_rev_b` says revision `52be210` but holds revision `03b7602`'s vectors, and queries embedded by `52be210` are ranked against them. (On this small corpus the change in ranking did not change top-1 accuracy, 21 of 24 in both cases; the point is that the stored vectors are not the ones the configuration describes.) Script, fixture and outputs: https://github.com/amit70/ragskew/tree/main/chroma_repro

`HuggingFaceSparseEmbeddingFunction` has the same cache and the same problem.

**Expected:** an instance embeds with the model its arguments describe. Keying the cache on `(model_name, device, kwargs)` does that and keeps sharing for identical arguments. I have a PR ready with a unit test.

### Versions

chromadb 1.5.9 (same code on `main` at de23e66), Python 3.12.16, Linux (GitHub Codespaces), sentence-transformers <version from `pip show sentence-transformers`>

### Relevant log output

Shared cache (current behaviour):
{"kb_rev_b_recorded_revision": "52be21032033ed39928830c39998fe88ac5f92a6", "stored_vs_correct_cosine_mean": 0.5144, "stored_vs_rev_a_cosine_mean": 1.0, "recall@3_vs_oracle": 0.681, "verdict": "STALE: kb_rev_b holds revision A's vectors"}

Cache cleared between the two functions:
{"kb_rev_b_recorded_revision": "52be21032033ed39928830c39998fe88ac5f92a6", "stored_vs_correct_cosine_mean": 1.0, "stored_vs_rev_a_cosine_mean": 0.5144, "recall@3_vs_oracle": 1.0, "verdict": "OK: kb_rev_b holds revision B's vectors"}
