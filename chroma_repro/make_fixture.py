"""Create a test-fixture embedding model repo with two revisions.

Revision A holds sentence-transformers/all-MiniLM-L6-v2 and revision B holds
sentence-transformers/paraphrase-MiniLM-L6-v2. Both are 6-layer, 384-dim
BERT encoders with mean pooling, so they are drop-in replacements for each
other: the shape of every vector is the same, only the weights differ. That
is the situation of a real model upgrade under one model ID.

Needs a Hugging Face write token (`hf auth login`). Writes fixture.json.

    python make_fixture.py --repo <your-hf-user>/ragskew-demo-embedder
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

SOURCES = [
    ("rev_a", "sentence-transformers/all-MiniLM-L6-v2"),
    ("rev_b", "sentence-transformers/paraphrase-MiniLM-L6-v2"),
]
SKIP = ["onnx/*", "openvino/*", "*.onnx", "*.h5", "*.msgpack", "*.ot", "tf_model*", "flax_model*"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, help="e.g. amitrajula/ragskew-demo-embedder")
    p.add_argument("--out", default="fixture.json")
    args = p.parse_args()

    api = HfApi()
    api.create_repo(args.repo, exist_ok=True)
    fixture = {"repo": args.repo}
    for key, src in SOURCES:
        folder = snapshot_download(src, ignore_patterns=SKIP)
        info = api.upload_folder(
            repo_id=args.repo,
            folder_path=folder,
            commit_message=f"{key}: weights of {src}",
            delete_patterns=["*"],  # each revision replaces the previous one whole
            ignore_patterns=SKIP,
        )
        fixture[key] = info.oid
        fixture[f"{key}_source"] = src
        print(f"{key}: {info.oid}  ({src})")

    Path(args.out).write_text(json.dumps(fixture, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
