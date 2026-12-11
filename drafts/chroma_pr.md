<!-- PR title: [BUG](ef): Key local model cache on kwargs -->

## Description of changes

- Improvements & Bug fixes
  - `SentenceTransformerEmbeddingFunction` and `HuggingFaceSparseEmbeddingFunction` cached loaded models by `model_name` only. A second instance with a different `revision` (or other loader kwarg, or `device`) reused the first instance's model, so documents were embedded with weights other than those recorded in the collection configuration. The cache is now keyed on `(model_name, device, kwargs)`; instances with identical arguments still share one model.

Fixes #<issue>

## Test plan

- [x] New `chromadb/test/ef/test_sentence_transformer_model_cache.py` (patches the loader, no download): fails on `main` with `assert 'rev-a' == 'rev-b'` for both functions, passes with the change.
- [x] Existing `chromadb/test/utils/test_embedding_function_config_validation.py` and `test_embedding_function_schemas.py`: same results with and without the change.
- [x] End-to-end reproduction with a real model at two revisions: https://github.com/amit70/ragskew/tree/main/chroma_repro

## Migration plan

None. Cache keys are in-process only; nothing persisted changes.

## Observability plan

None needed.

## Documentation Changes

None; behaviour now matches the documented arguments.
