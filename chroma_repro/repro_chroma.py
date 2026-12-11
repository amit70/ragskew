"""Reproduce stale embeddings from Chroma's SentenceTransformer model cache.

Scenario: a knowledge base is embedded with revision A of an embedding model.
A migration job then re-embeds it with revision B, in the same process.
Chroma's SentenceTransformerEmbeddingFunction caches loaded models by model
name only, so the revision-B function silently reuses revision A's model:
the new collection records revision B in its configuration but stores
revision A's vectors. A serving process that later opens the collection with
revision B embeds queries correctly and ranks them against revision-A
documents.

Each role runs in its own process, as in a real deployment:
  migrate  one process: build kb_rev_a with revision A, then kb_rev_b with B
  oracle   fresh process: build kb_oracle with revision B only (ground truth)
  serve    fresh process: query kb_rev_b and kb_oracle with revision B

    python repro_chroma.py --fixture fixture.json            # shows the bug
    python repro_chroma.py --fixture fixture.json --control  # cache cleared
                                                               between the two
                                                               functions, which
                                                               is what the fix
                                                               does
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from corpus import DOCS, QUERIES

K = 3


def ef(fixture: dict, rev_key: str):
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    return SentenceTransformerEmbeddingFunction(
        model_name=fixture["repo"], device="cpu", revision=fixture[rev_key]
    )


def build(client, name: str, embedding_function) -> None:
    col = client.create_collection(name, embedding_function=embedding_function)
    col.add(ids=list(DOCS), documents=list(DOCS.values()))


def recorded_revision(col) -> str:
    try:
        return col.configuration_json["embedding_function"]["config"]["kwargs"]["revision"]
    except Exception:
        return "unknown"


def stored(col) -> dict:
    got = col.get(ids=list(DOCS), include=["embeddings"])
    return {i: np.asarray(e, dtype=np.float32) for i, e in zip(got["ids"], got["embeddings"])}


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def role_migrate(client, fixture: dict, control: bool) -> None:
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    build(client, "kb_rev_a", ef(fixture, "rev_a"))
    if control:
        SentenceTransformerEmbeddingFunction.models.clear()
    build(client, "kb_rev_b", ef(fixture, "rev_b"))


def role_oracle(client, fixture: dict) -> None:
    build(client, "kb_oracle", ef(fixture, "rev_b"))


def role_serve(client, fixture: dict) -> dict:
    query_ef = ef(fixture, "rev_b")
    kb_a = client.get_collection("kb_rev_a")
    kb_b = client.get_collection("kb_rev_b", embedding_function=query_ef)
    oracle = client.get_collection("kb_oracle", embedding_function=query_ef)

    vec_a, vec_b, vec_o = stored(kb_a), stored(kb_b), stored(oracle)
    sim_to_correct = [cos(vec_b[i], vec_o[i]) for i in DOCS]
    sim_to_rev_a = [cos(vec_b[i], vec_a[i]) for i in DOCS]

    texts = [q for q, _ in QUERIES]
    got_b = kb_b.query(query_texts=texts, n_results=K)["ids"]
    got_o = oracle.query(query_texts=texts, n_results=K)["ids"]
    recall = np.mean([len(set(b) & set(o)) / K for b, o in zip(got_b, got_o)])
    top1_b = np.mean([b[0] == t for b, (_, t) in zip(got_b, QUERIES)])
    top1_o = np.mean([o[0] == t for o, (_, t) in zip(got_o, QUERIES)])

    return {
        "kb_rev_b_recorded_revision": recorded_revision(kb_b),
        "rev_b_expected": fixture["rev_b"],
        "stored_vs_correct_cosine_mean": round(float(np.mean(sim_to_correct)), 4),
        "stored_vs_rev_a_cosine_mean": round(float(np.mean(sim_to_rev_a)), 4),
        f"recall@{K}_vs_oracle": round(float(recall), 3),
        "top1_correct_kb_rev_b": round(float(top1_b), 3),
        "top1_correct_oracle": round(float(top1_o), 3),
        "examples": [
            {"query": q, "target": t, "kb_rev_b_top1": b[0], "oracle_top1": o[0]}
            for (q, t), b, o in zip(QUERIES, got_b, got_o)
            if b[0] != o[0]
        ][:5],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fixture", default="fixture.json")
    p.add_argument("--data", default="chroma_data")
    p.add_argument("--control", action="store_true")
    p.add_argument("--role", choices=["migrate", "oracle", "serve"])
    args = p.parse_args()
    fixture = json.loads(Path(args.fixture).read_text())

    if args.role:
        import chromadb

        client = chromadb.PersistentClient(path=args.data)
        if args.role == "migrate":
            role_migrate(client, fixture, args.control)
        elif args.role == "oracle":
            role_oracle(client, fixture)
        else:
            print(json.dumps(role_serve(client, fixture), indent=2))
        return

    shutil.rmtree(args.data, ignore_errors=True)
    base = [sys.executable, __file__, "--fixture", args.fixture, "--data", args.data]
    for role in ["migrate", "oracle"]:
        extra = ["--control"] if (role == "migrate" and args.control) else []
        subprocess.run(base + ["--role", role] + extra, check=True)
    out = subprocess.run(base + ["--role", "serve"], check=True, capture_output=True, text=True)
    result = json.loads(out.stdout)
    result["mode"] = "control (cache cleared)" if args.control else "bug (shared cache)"
    stale = result["stored_vs_rev_a_cosine_mean"] > 0.999 and result["stored_vs_correct_cosine_mean"] < 0.99
    result["verdict"] = "STALE: kb_rev_b holds revision A's vectors" if stale else "OK: kb_rev_b holds revision B's vectors"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
