"""Compare raw FP32 outputs before reporting CUDA Event timings."""

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path


def run(model, build):
    from gguf import GGUFReader

    tensors = {t.name: t for t in GGUFReader(str(model)).tensors}
    cases = {512: "blk.0.ffn_down_exps.weight", 2048: "blk.7.ffn_gate_exps.weight"}
    writer = csv.writer(sys.stdout)
    writer.writerow(["seed", "skew", "K", "tokens", "J", "reference_us", "packed_us"])
    with tempfile.TemporaryDirectory() as tmp:
        for k, name in cases.items():
            tensor = tensors[name]
            if (
                int(tensor.tensor_type) != 21
                or list(tensor.shape) != [k, 1048576 // k, 256]
                or int(tensor.n_bytes) != 115343360
            ):
                raise ValueError(f"Unexpected GGUF tensor: {name}")
            for seed in (1031, 1139):
                order = ["reference", "packed"] if seed == 1031 else ["packed", "reference"]
                for skew in (0, 1):
                    for n in (256, 512, 1024):
                        times = {}
                        for mode in order:
                            cmd = [
                                str(build / mode / "bench"),
                                str(model),
                                str(int(tensor.data_offset)),
                                str(k),
                                str(n),
                                str(seed),
                                str(skew),
                                str(Path(tmp) / mode),
                            ]
                            lines = subprocess.check_output(cmd, text=True).splitlines()
                            times[mode] = {
                                int(row[2]): float(row[6]) for row in map(str.split, lines)
                            }
                            if set(times[mode]) != {8, 16, 24, 32, 48, 64}:
                                raise RuntimeError("incomplete tile sweep")
                        for j in sorted(times["reference"]):
                            a, b = [
                                (Path(tmp) / f"{mode}{j}.bin").read_bytes()
                                for mode in ["reference", "packed"]
                            ]
                            if len(a) != 4 * 8 * n * (1048576 // k) or a != b:
                                raise ValueError(f"mismatch at K={k}, n={n}, J={j}")
                            writer.writerow(
                                [seed, skew, k, n, j, times["reference"][j], times["packed"][j]]
                            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("--build", type=Path, default=Path("build"))
    args = ap.parse_args()
    run(args.model, args.build)
