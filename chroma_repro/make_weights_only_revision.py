"""Add a weights-only revision to the fixture repo.

Revision C is revision A's files (configs, tokenizer, sentence-transformers
settings such as max_seq_length) with revision B's weights. That is what most
real model updates look like: new weights, same configuration. Adds "rev_c" to
fixture.json.

    python make_weights_only_revision.py --fixture fixture.json
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

SKIP = ["onnx/*", "openvino/*", "*.onnx", "*.h5", "*.msgpack", "*.ot", "tf_model*", "flax_model*"]
WEIGHTS = ["model.safetensors", "pytorch_model.bin"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fixture", default="fixture.json")
    args = p.parse_args()
    fixture = json.loads(Path(args.fixture).read_text())
    repo = fixture["repo"]

    a_dir = Path(snapshot_download(repo, revision=fixture["rev_a"], ignore_patterns=SKIP))
    b_dir = Path(snapshot_download(repo, revision=fixture["rev_b"], allow_patterns=WEIGHTS))
    b_weights = [w for w in WEIGHTS if (b_dir / w).exists()]
    if not b_weights:
        raise SystemExit("revision B has no weights file")

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "rev_c"
        shutil.copytree(a_dir, out, symlinks=False)  # follow the cache's symlinks
        for w in WEIGHTS:
            (out / w).unlink(missing_ok=True)
        for w in b_weights:
            shutil.copy(b_dir / w, out / w)
        info = HfApi().upload_folder(
            repo_id=repo,
            folder_path=str(out),
            commit_message="rev_c: rev_a configuration with rev_b weights (weights-only update)",
            delete_patterns=["*"],
        )

    fixture["rev_c"] = info.oid
    fixture["rev_c_source"] = f"{fixture['rev_a_source']} configuration + {fixture['rev_b_source']} weights"
    Path(args.fixture).write_text(json.dumps(fixture, indent=2) + "\n")
    print(f"rev_c: {info.oid}")


if __name__ == "__main__":
    main()
