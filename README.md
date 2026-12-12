# ragskew: stale embeddings across embedding-model versions

Code and data accompanying the paper **"Ranking Staleness: How Vector-Index Lag
Degrades Retrieval Relevance in RAG Systems"** (Amit Rajula, ICoCSETI 2026).

A RAG index is a copy of the documents, built with one embedding model. The
paper measures what happens when the index lags the documents: a stale
embedding changes *which* documents are retrieved, not just what they say, and
only a fix at the index (re-embedding) repairs it.

This repository looks for the same failure in widely used RAG libraries, where
it does not come from lag but from a cache that cannot tell two versions of an
embedding model apart. Vectors computed by revision A of a model are stored, or
returned from a cache, as if revision B had computed them. Queries embedded by
revision B are then ranked against revision A's documents. It is the
input-side counterpart of the KV-cache gap in
[kvskew](https://github.com/amit70/kvskew).

## Findings

| Library | Gap | Status |
| --- | --- | --- |
| Chroma (`chromadb` 1.5.9 and `main`) | `SentenceTransformerEmbeddingFunction` and `HuggingFaceSparseEmbeddingFunction` cache loaded models in a class-level dict keyed by model name only; `revision`, other loader kwargs and `device` are ignored. A second function with a different `revision` reuses the first one's model, while the collection configuration records the new revision. | Reproduced; fix in [`patches/`](patches/chroma_ef_model_cache.patch) |
| LlamaIndex (`llama-index-core` 0.14.26, `llama-index-embeddings-huggingface` 0.9.0) | `HuggingFaceEmbedding` passes `revision` to the model through `**model_kwargs` but does not store it, so the `IngestionCache` key is the same for every revision and a revision-B pipeline gets revision A's cached embeddings from a persisted cache. | Reproduction in [`llamaindex_repro/`](llamaindex_repro/); fix in [`patches/`](patches/llamaindex_hf_revision.patch) |
| LlamaIndex core (`BaseEmbedding.embeddings_cache`) | Keyed by input text only: no model identity, and queries share entries with documents. | Already reported upstream by others (PRs #23778 and #23181); not refiled |
| LangChain (`langchain_core.indexing`, `CacheBackedEmbeddings`) | Neither the indexing record key nor the default embedding-cache namespace includes the embedding model. | Documented behaviour (`force_update`, `namespace`); not pursued |

The failure the paper measured directly, an edited document that is not
re-embedded, is handled correctly by LlamaIndex and LangChain: both hash text
and metadata, so an edit triggers re-embedding.

## Chroma reproduction

[`chroma_repro/`](chroma_repro/) runs on a laptop CPU.

1. `make_fixture.py` creates a Hugging Face model repo with two revisions of
   one model ID: revision A holds `all-MiniLM-L6-v2`, revision B holds
   `paraphrase-MiniLM-L6-v2`. Both are 6-layer, 384-dimension encoders, so B is
   a drop-in replacement for A, as in a real model upgrade.
2. `repro_chroma.py` runs three processes, as a deployment would:
   - **migrate**: builds `kb_rev_a` with revision A, then re-embeds the same
     24 help-center articles into `kb_rev_b` with revision B, in one process;
   - **oracle**: builds `kb_oracle` with revision B only, in a fresh process;
   - **serve**: queries `kb_rev_b` and `kb_oracle` with revision B, in a fresh
     process, and compares stored vectors and the top-3 results.

`--control` clears Chroma's model cache between the two functions, which is
what the fix does. Results of each run are saved under
[`chroma_repro/runs/`](chroma_repro/runs/).

Result (chromadb 1.5.9, Python 3.12, Linux CPU, fixture revisions `03b7602`
and `52be210`):

| | Shared cache (current) | Cache cleared (fix) |
| --- | --- | --- |
| Revision recorded in `kb_rev_b` | `52be210` | `52be210` |
| Stored vectors vs. revision A's (mean cosine) | 1.0 | 0.514 |
| Stored vectors vs. correct revision B's (mean cosine) | 0.514 | 1.0 |
| Recall@3 vs. correctly built index | 0.68 | 1.0 |
| Top-1 accuracy (24 queries) | 21/24 | 21/24 |

The collection records revision B but holds revision A's vectors, and a third
of the top-3 results differ from a correctly built index. On this small corpus
top-1 accuracy was unchanged.

```bash
cd chroma_repro
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
hf auth login                      # write token, for the fixture repo
python make_fixture.py --repo <hf-user>/ragskew-demo-embedder
mkdir -p runs
python repro_chroma.py --fixture fixture.json | tee runs/bug.json
python repro_chroma.py --fixture fixture.json --control | tee runs/control.json
```

## LlamaIndex reproduction

[`llamaindex_repro/`](llamaindex_repro/) reuses the Chroma fixture model and
corpus. It follows LlamaIndex's documented pattern of persisting the ingestion
pipeline's cache between runs:

- **deploy_a**: runs `IngestionPipeline([HuggingFaceEmbedding(revision=A)])`
  and calls `pipeline.persist()`;
- **deploy_b**: a new process upgrades to revision B, calls `pipeline.load()`
  and runs again;
- **oracle**: builds the same nodes with revision B and no cache;
- **serve**: queries both with revision B and compares vectors and top-3.

`--control` gives deploy_b an empty cache, which is what a revision-aware cache
key gives. `--new-rev` picks the upgraded revision from the fixture.

The first fixture pair does not show the bug: revision B (`paraphrase-MiniLM-L6-v2`)
has `max_seq_length` 128 against revision A's 256, and `HuggingFaceEmbedding`
stores `max_length`, so the cache key differs by accident. Revision C
([`make_weights_only_revision.py`](chroma_repro/make_weights_only_revision.py))
is revision A's files with revision B's weights, like most real model updates.

| New revision | Max length (A, new) | Persisted cache reused | Empty cache (control) |
| --- | --- | --- | --- |
| B `52be210` (config changed) | 256, 128 | OK: recall@3 1.0 | not run |
| C `5372add` (weights only) | 256, 256 | **STALE**: vectors = revision A's (cosine 1.0), recall@3 0.68 | OK: recall@3 1.0 |

Top-1 accuracy was 21/24 in every run; on this small corpus the stale vectors
changed which documents fill the top 3, not the top-1 answer.

```bash
cd llamaindex_repro
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
mkdir -p runs
python ../chroma_repro/make_weights_only_revision.py --fixture ../chroma_repro/fixture.json  # adds rev_c
python repro_llamaindex.py --fixture ../chroma_repro/fixture.json --new-rev rev_c | tee runs/bug_rev_c.json
python repro_llamaindex.py --fixture ../chroma_repro/fixture.json --new-rev rev_c --control | tee runs/control_rev_c.json
```

## Layout

- `chroma_repro/`: fixture, corpus, reproduction script, run outputs
- `llamaindex_repro/`: LlamaIndex reproduction (persisted ingestion cache)
- `patches/`: the proposed Chroma and LlamaIndex fixes, with unit tests
- `drafts/`: upstream issue and pull-request text
- `audit/`: stub-model checks of the Chroma and LlamaIndex caches (no download)

## License

MIT. See [LICENSE](LICENSE).
