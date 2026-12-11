"""Stubbed checks: does a cache reuse an embedding model's output across revisions?

SentenceTransformer is replaced by a fake whose vectors depend on the revision,
so no model download is needed. Only the libraries' own caching logic is tested.
"""
from unittest.mock import patch

import numpy as np


class FakeST:
    loads = []

    def __init__(self, model_name_or_path, device=None, revision="main", **kw):
        self.revision = revision
        self.max_seq_length = 256
        FakeST.loads.append((model_name_or_path, revision))

    def encode(self, sentences, **kw):
        v = 1.0 if self.revision == "rev-A" else -1.0
        return np.array([[v, 0.0, 0.0] for _ in sentences], dtype=np.float32)


print("=== LlamaIndex IngestionPipeline cache ===")
import llama_index.embeddings.huggingface.base as hf
from llama_index.core import Document
from llama_index.core.ingestion import IngestionCache, IngestionPipeline

with patch.object(hf, "SentenceTransformer", FakeST):
    emb_a = hf.HuggingFaceEmbedding(model_name="org/embedder", revision="rev-A", device="cpu")
    emb_b = hf.HuggingFaceEmbedding(model_name="org/embedder", revision="rev-B", device="cpu")
    print("direct embed A:", emb_a.get_text_embedding("x")[:1], " B:", emb_b.get_text_embedding("x")[:1])
    cache = IngestionCache()
    docs = [Document(text="refund policy", id_="d1")]
    n_a = IngestionPipeline(transformations=[emb_a], cache=cache).run(documents=docs)
    n_b = IngestionPipeline(transformations=[emb_b], cache=cache).run(documents=docs)
    print("pipeline A vector:", n_a[0].embedding[:1])
    print("pipeline B vector:", n_b[0].embedding[:1], "(rev-B should give -1.0)")
    print("STALE" if n_b[0].embedding[0] == 1.0 else "OK", "- rev-B pipeline returned",
          "rev-A's cached embedding" if n_b[0].embedding[0] == 1.0 else "its own embedding")

print("\n=== Chroma SentenceTransformerEmbeddingFunction model cache ===")
import sentence_transformers
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction as STEF

with patch.object(sentence_transformers, "SentenceTransformer", FakeST):
    STEF.models.clear()
    FakeST.loads.clear()
    ef_a = STEF(model_name="org/embedder", revision="rev-A")
    ef_b = STEF(model_name="org/embedder", revision="rev-B")
    print("models loaded:", FakeST.loads)
    print("ef_b config kwargs:", ef_b.get_config()["kwargs"])
    print("ef_b vector:", float(ef_b(["x"])[0][0]), "(rev-B should give -1.0)")
    print("STALE" if float(ef_b(["x"])[0][0]) == 1.0 else "OK",
          "- ef_b records revision rev-B but uses",
          "rev-A's model" if float(ef_b(["x"])[0][0]) == 1.0 else "its own model")
