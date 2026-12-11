<!-- Chroma bug report form. Title:
[Bug]: SentenceTransformerEmbeddingFunction reuses a cached model across revisions
Fill the <...> placeholders from chroma_repro/runs/ before filing. -->

### What happened?

`SentenceTransformerEmbeddingFunction` caches loaded models in a class-level dict keyed by `model_name` only:

```python
if model_name not in self.models:
    self.models[model_name] = SentenceTransformer(
        model_name_or_path=model_name, device=device, **kwargs
    )
self._model = self.models[model_name]
```

`device` and `**kwargs` are not part of the key. So once one instance has loaded a model, every later instance with the same `model_name` gets that model, whatever `revision` (or other loader kwarg, or device) it asks for. The instance still reports its own arguments in `get_config()`, so the collection configuration records the revision that was asked for, not the one that was used.

Minimal example:

```python
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction as EF

a = EF(model_name="<hf-user>/ragskew-demo-embedder", revision="<rev A>")
b = EF(model_name="<hf-user>/ragskew-demo-embedder", revision="<rev B>")
assert b._model is a._model          # passes: B embeds with A's weights
print(b.get_config()["kwargs"])      # {'revision': '<rev B>'}
```

This matters when one process holds two versions of an embedding model, e.g. a job that re-embeds a collection after an embedding-model upgrade. I reproduced that end to end with a real model: a Hub repo with two revisions of one model ID (revision A = `all-MiniLM-L6-v2` weights, revision B = `paraphrase-MiniLM-L6-v2` weights, both 384-dim). One process built `kb_rev_a` with revision A, then re-embedded the same 24 documents into `kb_rev_b` with revision B. A fresh process then queried `kb_rev_b` with revision B:

| | Shared cache (current) | Cache cleared between the two |
| --- | --- | --- |
| `kb_rev_b` recorded revision | rev B | rev B |
| Stored vectors vs. revision A's (mean cosine) | <1.0> | <...> |
| Stored vectors vs. correct revision-B vectors (mean cosine) | <...> | <1.0> |
| Recall@3 vs. a correctly built revision-B index | <...> | <1.0> |

So `kb_rev_b` says revision B but holds revision A's vectors, and queries embedded by revision B are ranked against them. Script and outputs: https://github.com/amit70/ragskew/tree/main/chroma_repro

`HuggingFaceSparseEmbeddingFunction` has the same cache and the same problem.

**Expected:** an instance embeds with the model its arguments describe. Keying the cache on `(model_name, device, kwargs)` does that and keeps sharing for identical arguments. I have a PR ready with a unit test.

### Versions

chromadb 1.5.9 (also on `main` at <commit>), sentence-transformers <version>, Python <version>, macOS <version>

### Relevant log output

<paste the verdict JSON from chroma_repro/runs/>
