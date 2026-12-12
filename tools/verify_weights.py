"""Compare local Qwen4 weights with the files used in the L40 benchmark."""

import argparse
import hashlib
import json
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "data" / "model_manifest.json"


def weight_files(manifest, deployment):
    records = {r["file"]: r for r in manifest["gguf"] + manifest["fp8"]["shards"]}
    source = manifest["weight_provenance"]["deployments"][deployment]
    return [(Path(path), records[Path(path).name]) for path in source["paths"]]


def verify(root, path, expected):
    candidate = root / path
    if not candidate.exists():
        candidate = root / path.name
    if not candidate.is_file():
        return "missing"
    if candidate.stat().st_size != expected["bytes"]:
        return "size mismatch"
    digest = hashlib.sha256()
    with candidate.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return "ok" if digest.hexdigest() == expected["sha256"] else "SHA-256 mismatch"


def main():
    manifest = json.loads(MANIFEST.read_bytes())
    sources = manifest["weight_provenance"]["deployments"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deployment", choices=sorted(sources))
    parser.add_argument("root", type=Path, help="Snapshot directory or flat weight directory")
    args = parser.parse_args()
    files = weight_files(manifest, args.deployment)
    passed = 0
    for path, expected in files:
        outcome = verify(args.root, path, expected)
        print(f"{path.as_posix()}  {outcome}", flush=True)
        passed += outcome == "ok"
    print(f"Verified {passed}/{len(files)} weight files")
    return int(passed != len(files))


if __name__ == "__main__":
    raise SystemExit(main())
