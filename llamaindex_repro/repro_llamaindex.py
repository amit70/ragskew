"""Reproduce stale embeddings from LlamaIndex's persisted IngestionCache.

Scenario: an ingestion pipeline embeds a knowledge base with revision A of an
embedding model and persists its cache (pipeline.persist), so the next run can
skip unchanged work. The embedding model is then upgraded to revision B and
the pipeline is run again with the persisted cache (pipeline.load).

HuggingFaceEmbedding passes `revision` to the model through **model_kwargs
but does not store it, so the cache key is the same for both revisions and
the revision-B run gets revision A's cached embeddings. They go into the
index, while queries are embedded with revision B.

Each step runs in its own process, as separate deployments would:
  deploy_a  embed with revision A, persist the pipeline cache
  deploy_b  load the persisted cache, embed with revision B, persist the nodes
  oracle    embed with revision B, no cache (ground truth)
  serve     query the deploy_b nodes and the oracle nodes with revision B

    python repro_llamaindex.py --fixture ../chroma_repro/fixture.json            # bug
    python repro_llamaindex.py --fixture ../chroma_repro/fixture.json --control  # deploy_b
                                    starts with an empty cache, which is what a
                                    revision-aware cache key gives
"""

import argparse
import json
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from corpus import DOCS, QUERIES

K = 3
NEW = "rev_b"  # revision deployed after the upgrade; --new-rev rev_c for a weights-only update


def embed_model(fixture: dict, rev_key: str):
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(
        model_name=fixture["repo"], revision=fixture[rev_key], device="cpu"
    )


def documents():
    from llama_index.core import Document

    return [Document(text=text, id_=doc_id) for doc_id, text in DOCS.items()]


def run_pipeline(model, persist_dir: Path, load: bool):
    from llama_index.core.ingestion import IngestionCache, IngestionPipeline

    pipeline = IngestionPipeline(transformations=[model], cache=IngestionCache())
    if load:
        pipeline.load(str(persist_dir))
    nodes = pipeline.run(documents=documents())
    pipeline.persist(str(persist_dir))
    return nodes


def save_nodes(nodes, path: Path) -> None:
    path.write_bytes(pickle.dumps({n.node_id: (n.get_content(), n.embedding) for n in nodes}))


def load_nodes(path: Path) -> dict:
    return pickle.loads(path.read_bytes())


def retrieve(stored: dict, model, queries) -> list:
    from llama_index.core import VectorStoreIndex
    from llama_index.core.schema import TextNode

    nodes = [TextNode(id_=i, text=t, embedding=e) for i, (t, e) in stored.items()]
    retriever = VectorStoreIndex(nodes, embed_model=model).as_retriever(similarity_top_k=K)
    return [[r.node.node_id for r in retriever.retrieve(q)] for q in queries]


def cos(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def role(name: str, fixture: dict, work: Path, control: bool) -> None:
    cache_dir = work / "pipeline_storage"
    if name == "deploy_a":
        save_nodes(run_pipeline(embed_model(fixture, "rev_a"), cache_dir, load=False), work / "nodes_a.pkl")
    elif name == "deploy_b":
        nodes = run_pipeline(embed_model(fixture, NEW), cache_dir, load=not control)
        save_nodes(nodes, work / "nodes_b.pkl")
    elif name == "oracle":
        nodes = run_pipeline(embed_model(fixture, NEW), work / "oracle_storage", load=False)
        save_nodes(nodes, work / "nodes_oracle.pkl")
    else:
        a, b, o = (load_nodes(work / f) for f in ["nodes_a.pkl", "nodes_b.pkl", "nodes_oracle.pkl"])
        query_model = embed_model(fixture, NEW)
        texts = [q for q, _ in QUERIES]
        got_b, got_o = retrieve(b, query_model, texts), retrieve(o, query_model, texts)
        recall = np.mean([len(set(x) & set(y)) / K for x, y in zip(got_b, got_o)])
        print(json.dumps({
            "deploy_b_revision": fixture[NEW],
            "max_length_rev_a_vs_new": [embed_model(fixture, "rev_a").max_length, query_model.max_length],
            "stored_vs_correct_cosine_mean": round(float(np.mean([cos(b[i][1], o[i][1]) for i in DOCS])), 4),
            "stored_vs_rev_a_cosine_mean": round(float(np.mean([cos(b[i][1], a[i][1]) for i in DOCS])), 4),
            f"recall@{K}_vs_oracle": round(float(recall), 3),
            "top1_correct_deploy_b": round(float(np.mean([x[0] == t for x, (_, t) in zip(got_b, QUERIES)])), 3),
            "top1_correct_oracle": round(float(np.mean([y[0] == t for y, (_, t) in zip(got_o, QUERIES)])), 3),
            "examples": [
                {"query": q, "target": t, "deploy_b_top1": x[0], "oracle_top1": y[0]}
                for (q, t), x, y in zip(QUERIES, got_b, got_o) if x[0] != y[0]
            ][:5],
        }, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fixture", default="../chroma_repro/fixture.json")
    p.add_argument("--work", default="li_work")
    p.add_argument("--control", action="store_true")
    p.add_argument("--role", choices=["deploy_a", "deploy_b", "oracle", "serve"])
    p.add_argument("--new-rev", default="rev_b", help="fixture key of the upgraded revision")
    args = p.parse_args()
    global NEW
    NEW = args.new_rev
    fixture = json.loads(Path(args.fixture).read_text())
    work = Path(args.work)

    if args.role:
        role(args.role, fixture, work, args.control)
        return

    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    base = [sys.executable, __file__, "--fixture", args.fixture, "--work", str(work), "--new-rev", NEW]
    for name in ["deploy_a", "deploy_b", "oracle"]:
        extra = ["--control"] if (name == "deploy_b" and args.control) else []
        subprocess.run(base + ["--role", name] + extra, check=True)
    out = subprocess.run(base + ["--role", "serve"], check=True, capture_output=True, text=True)
    result = json.loads(out.stdout)
    result["mode"] = "control (empty cache for revision B)" if args.control else "bug (persisted cache reused)"
    stale = result["stored_vs_rev_a_cosine_mean"] > 0.999 and result["stored_vs_correct_cosine_mean"] < 0.99
    result["verdict"] = (
        "STALE: the upgraded index holds revision A's embeddings" if stale
        else "OK: the upgraded index holds the upgraded revision's embeddings"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
