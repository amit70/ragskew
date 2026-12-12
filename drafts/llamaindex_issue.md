<!-- LlamaIndex "Bug Report" form. Title:
[Bug]: HuggingFaceEmbedding revision is not part of the IngestionCache key
Copy each section below into the matching form field AS RAW TEXT (from this file, not from a rendered preview). -->

### Bug Description

`HuggingFaceEmbedding` accepts a model revision only through `**model_kwargs`, which it forwards to `SentenceTransformer` without storing (this is how to pin a version, see #16619). So the revision is not in `to_dict()`, and the `IngestionCache` key (`get_transformation_hash`, which hashes `transformation.to_dict()`) is the same for every revision of one `model_name`, unless some other stored field such as `max_length` happens to change too.

After an embedding-model update that changes the weights but not the configuration, a pipeline that reuses its persisted cache gets the old revision's embeddings back. They go into the index while queries are embedded by the new revision, and nothing raises.

```python
from llama_index.core.ingestion.pipeline import get_transformation_hash
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

repo = "amitrajula/ragskew-demo-embedder"
old = HuggingFaceEmbedding(model_name=repo, revision="03b7602df29732ab39ec5ed378b6837008ecc268")
new = HuggingFaceEmbedding(model_name=repo, revision="5372add42e4c64e8ec829d33bd5b60021b8b8a20")
nodes = [TextNode(text="refund policy")]
print(get_transformation_hash(nodes, old) == get_transformation_hash(nodes, new))  # True
print("revision" in new.to_dict())                                                 # False
```

The fixture repo is a test model: revision `03b7602` holds `all-MiniLM-L6-v2`, and revision `5372add` is the same files with `paraphrase-MiniLM-L6-v2` weights (a weights-only update; both 384-dim, `max_seq_length` 256).

End to end: deploy 1 runs `IngestionPipeline([embed_model], cache=IngestionCache())` over 24 documents with `03b7602` and calls `pipeline.persist()`. Deploy 2, a new process, updates to `5372add`, calls `pipeline.load()` and runs again. A third process builds the same nodes with `5372add` and no cache, and both are queried with `5372add`:

| | Persisted cache reused (current) | Empty cache for the new revision |
| --- | --- | --- |
| Deploy 2 vectors vs. `03b7602`'s (mean cosine) | 1.0 | 0.514 |
| Deploy 2 vectors vs. correct `5372add` vectors (mean cosine) | 0.514 | 1.0 |
| Top-3 results matching the correctly built index (recall@3) | 0.68 | 1.0 |

On this small corpus top-1 accuracy was the same in both (21 of 24); the point is that the index holds vectors from a model it was not built with. When the update also changes `max_seq_length` (I first tried a fixture revision going from 256 to 128), the stored `max_length` field changes the key and the cache misses, which is correct but accidental. Script, fixture and outputs: https://github.com/amit70/ragskew/tree/main/llamaindex_repro

Expected: two revisions of one model get different cache keys. Making `revision` a named, stored field of `HuggingFaceEmbedding` does that; unpinned models keep `revision=None`, so their existing cache entries stay valid. I have a PR ready.

Related, but not the same: #23778 scopes `BaseEmbedding.embeddings_cache` by embedding class and `model_name`, and notes that settings which change the vectors under one `model_name` need an integration-level hook. A stored `revision` field is that hook for this integration. #23003 changes the node side of the same `IngestionCache` key.

### Version

llama-index-core 0.14.26, llama-index-embeddings-huggingface 0.9.0 (same code on `main` at abf5e30), sentence-transformers 6.3.0, transformers 5.27.1, torch 2.15.0 (CPU), Python 3.12, Linux (GitHub Codespaces)

### Steps to Reproduce

1. Create two `HuggingFaceEmbedding` instances with the same `model_name` and different `revision` values whose configuration is otherwise the same (the two revisions above).
2. Compare `get_transformation_hash(nodes, old)` with `get_transformation_hash(nodes, new)`: they are equal.
3. End to end: `python repro_llamaindex.py --fixture ../chroma_repro/fixture.json --new-rev rev_c` from https://github.com/amit70/ragskew/tree/main/llamaindex_repro

### Relevant Logs/Tracebacks

Persisted cache reused (current behaviour):
{"deploy_b_revision": "5372add42e4c64e8ec829d33bd5b60021b8b8a20", "max_length_rev_a_vs_new": [256, 256], "stored_vs_correct_cosine_mean": 0.5144, "stored_vs_rev_a_cosine_mean": 1.0, "recall@3_vs_oracle": 0.681, "verdict": "STALE: the upgraded index holds revision A's embeddings"}

Empty cache for the new revision:
{"deploy_b_revision": "5372add42e4c64e8ec829d33bd5b60021b8b8a20", "max_length_rev_a_vs_new": [256, 256], "stored_vs_correct_cosine_mean": 1.0, "stored_vs_rev_a_cosine_mean": 0.5144, "recall@3_vs_oracle": 1.0, "verdict": "OK: the upgraded index holds the upgraded revision's embeddings"}
