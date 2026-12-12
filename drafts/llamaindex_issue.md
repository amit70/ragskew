<!-- LlamaIndex "Bug Report" form. Title:
[Bug]: HuggingFaceEmbedding revision is not part of the IngestionCache key
Copy each section below into the matching form field AS RAW TEXT (from this file, not from a rendered preview).
Fill the <...> values from llamaindex_repro/runs/ before filing. -->

### Bug Description

`HuggingFaceEmbedding` accepts a model revision, but only through `**model_kwargs`, which it forwards to `SentenceTransformer` and does not store (this is the way to pin a version, see #16619). So the revision is not in `to_dict()`, and the `IngestionCache` key (`get_transformation_hash`, which hashes `transformation.to_dict()`) is the same for every revision of one `model_name`.

After an embedding-model upgrade, a pipeline that reuses its persisted cache gets the old revision's embeddings back. They go into the index while queries are embedded by the new revision, and nothing raises: both revisions have the same dimension.

```python
from llama_index.core.ingestion.pipeline import get_transformation_hash
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

repo = "amitrajula/ragskew-demo-embedder"  # two revisions of one model ID
a = HuggingFaceEmbedding(model_name=repo, revision="03b7602df29732ab39ec5ed378b6837008ecc268")
b = HuggingFaceEmbedding(model_name=repo, revision="52be21032033ed39928830c39998fe88ac5f92a6")
nodes = [TextNode(text="refund policy")]
print(get_transformation_hash(nodes, a) == get_transformation_hash(nodes, b))  # True
print("revision" in b.to_dict())                                                # False
```

End to end, with a real model: the fixture repo above holds `all-MiniLM-L6-v2` weights at revision `03b7602` and `paraphrase-MiniLM-L6-v2` weights at `52be210` (both 384-dim). Deploy 1 runs an `IngestionPipeline([embed_model], cache=IngestionCache())` over 24 documents with revision `03b7602` and calls `pipeline.persist()`. Deploy 2, a new process, upgrades to `52be210`, calls `pipeline.load()` and runs again. A third process builds the same index with `52be210` and no cache, and both indexes are queried with `52be210`:

| | Persisted cache reused (current) | Empty cache for the new revision |
| --- | --- | --- |
| Deploy 2 vectors vs. revision `03b7602`'s (mean cosine) | <...> | <...> |
| Deploy 2 vectors vs. correct `52be210` vectors (mean cosine) | <...> | <...> |
| Top-3 results matching the correctly built index (recall@3) | <...> | <...> |

Script, fixture and outputs: https://github.com/amit70/ragskew/tree/main/llamaindex_repro

Expected: two revisions of one model get different cache keys. Making `revision` a named, stored field of `HuggingFaceEmbedding` does that; unpinned models keep `revision=None`, so their existing cache entries stay valid. I have a PR ready.

Related, but not the same: #23778 scopes `BaseEmbedding.embeddings_cache` by embedding class and `model_name`, and notes that settings which change the vectors under one `model_name` need an integration-level hook. A stored `revision` field is that hook for this integration. #23003 changes the node side of the same `IngestionCache` key.

### Version

llama-index-core 0.14.26, llama-index-embeddings-huggingface 0.9.0 (same code on `main` at abf5e30), sentence-transformers 6.3.0, Python 3.12, Linux

### Steps to Reproduce

1. Create two `HuggingFaceEmbedding` instances with the same `model_name` and different `revision` values.
2. Compare `get_transformation_hash(nodes, a)` with `get_transformation_hash(nodes, b)`: they are equal.
3. End to end: `python repro_llamaindex.py --fixture fixture.json` from https://github.com/amit70/ragskew/tree/main/llamaindex_repro

### Relevant Logs/Tracebacks

<paste runs/bug.json and runs/control.json>
