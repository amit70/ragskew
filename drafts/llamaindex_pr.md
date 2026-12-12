<!-- PR title: fix(huggingface): store embedding model revision so the ingestion cache can tell revisions apart -->

# Description

`HuggingFaceEmbedding` received a model revision only through `**model_kwargs`, which it forwarded to `SentenceTransformer` without storing. The revision was therefore missing from `to_dict()`, and the `IngestionCache` key was identical for every revision of one `model_name`: after an embedding-model upgrade, a pipeline reusing its persisted cache got the previous revision's embeddings.

This adds `revision` as a named parameter and stored field, passed to `SentenceTransformer` as before. Existing calls with `revision=...` behave the same. Unpinned models keep `revision=None`, so their `to_dict()` gains only a `None` field.

Fixes #<issue>

Related: #23778 (model-scoped `embeddings_cache`) mentions needing an integration-level hook for settings that change vectors under one `model_name`; this stored field is that for HuggingFace. #23003 changes the node side of the same cache key.

## New Package?

- [ ] Yes
- [x] No

## Version Bump?

- [x] Yes (`llama-index-embeddings-huggingface` 0.9.0 → 0.9.1)
- [ ] No

## Type of Change

- [x] Bug fix (non-breaking change which fixes an issue)

## How Has This Been Tested?

- [x] I added new unit tests to cover this change

`test_revision_is_stored_and_changes_ingestion_cache_key` (loader mocked, no download): the revision reaches `SentenceTransformer`, is stored in `to_dict()`, is `None` when not given, and two revisions produce different `get_transformation_hash` values. It fails on `main` (`KeyError: 'revision'`) and passes with the change. The package's other tests give the same results with and without the change (`test_embedding_retry` needs the Hub and fails offline either way).

End-to-end reproduction with a real model (weights-only revision update, persisted `IngestionCache`): the reused cache returns the previous revision's embeddings (cosine 1.0 to them, recall@3 0.68 against a correctly built index); an empty cache gives recall@3 1.0. https://github.com/amit70/ragskew/tree/main/llamaindex_repro

## Suggested Checklist:

- [x] I have performed a self-review of my own code
- [x] My changes generate no new warnings
- [x] I have added tests that prove my fix is effective or that my feature works
- [x] New and existing unit tests pass locally with my changes
- [x] I ran `uv run make format; uv run make lint` to appease the lint gods (black 23.10.1, ruff 0.11.8, codespell 2.2.6 on the changed files)
