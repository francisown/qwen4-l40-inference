"""Validate the local evidence using only the Python standard library."""

import gzip
import hashlib
import json
import math
import statistics as stats
from pathlib import Path

base = Path(__file__).parent


def digest(v):
    return hashlib.sha256(json.dumps(v).encode()).hexdigest()


def pct(a, p):
    return sorted(a)[math.ceil(len(a) * p) - 1]


def check(test):
    if not test:
        raise ValueError("Evidence mismatch")


def verify_groups(arrays, fixed):
    for name, group in arrays.items():
        runs = group["runs"]
        values = []
        samples = []
        check(len(runs) == 3)
        check(
            len({(r["input_tokens"], r["output_tokens"], r["count"]) for r in runs})
            == 1
        )
        for batch in runs:
            inputs = fixed[str(batch["input_tokens"])]
            check(batch["errors"] == 0 and batch["concurrency"] == 8)
            if name.startswith("fp8_"):
                check(
                    batch["prefix_cache_hits_total"]
                    == batch["num_preemptions_total"]
                    == 0
                )
            else:
                check(
                    batch["cached_tokens"]
                    == batch["prompt_count_anomalies"]
                    == batch["decoded_count_anomalies"]
                    == 0
                )
            check(
                batch["sha256"] == digest(inputs)
                and len(inputs) == batch["count"] == len(batch["timings"])
            )
            check(all(len(ids) == batch["input_tokens"] for ids in inputs))
            check(
                sorted(row[0] for row in batch["timings"])
                == list(range(batch["count"]))
            )
            rate = batch["count"] * batch["output_tokens"] / batch["wall_s"]
            check(abs(rate - batch["rate"]) < 1e-6)
            values.append(rate)
            samples.extend(batch["timings"])
        t50 = pct([t[2] for t in samples], 0.5)
        t95 = pct([t[2] for t in samples], 0.95)
        check(abs(stats.median(values) - group["rate"]) < 1e-5)
        check(abs(t50 - group["ttft"]) < 1e-5 and abs(t95 - group["p95"]) < 1e-5)
        check(len(samples) == group["nreq"])
        for col, key, q in [(3, "tpot", 0.5), (4, "e2e", 0.5), (4, "e2ep95", 0.95)]:
            check(abs(pct([t[col] for t in samples], q) - group[key]) < 1e-5)
        print(
            f"{name:28s} {stats.median(values):7.2f} tok/s  TTFT p50 {t50:7.3f}s  p95 {t95:7.3f}s"
        )


def main():
    arrays, extra = json.loads((base / "evidence.json").read_text(encoding="utf-8"))
    with gzip.open(base / "cases.json.gz", "rt", encoding="utf-8") as f:
        fixed = json.load(f)
    data = base.parent / "data"
    controls = json.loads((data / "controls.json").read_bytes())
    with gzip.open(data / "inputs.json.gz", "rt", encoding="utf-8") as f:
        prompts = json.load(f)
    prompts["300"] = fixed["300"]
    verify_groups(controls, prompts)
    verify_groups(arrays, fixed)
    for before, after in [
        ("gsq_iq3.300", "gsq_mtp3.300"),
        ("ud_iq3.300", "ud_iq3_mtp3.300"),
        ("ud_q4.300", "ud_q4_mtp3.300"),
        *((f"fp8_off.{k}", f"fp8_on.{k}") for k in (300, 512, 4096, 32768)),
        *(("mtp0.300", f"mtp{n}.300") for n in (1, 2, 3)),
        ("stock512.40960", "budget2048.40960"),
        ("stock512.40960", "verify_stock4096.40960"),
        ("stock2048.4096", "pair2048.4096"),
    ]:
        groups = controls if before in controls else arrays
        a, b = groups[before], groups[after]
        for k in ("input_tokens", "output_tokens", "count", "sha256"):
            check(a["runs"][0][k] == b["runs"][0][k])
        delta = {
            k: 100 * (b[k] / a[k] - 1) for k in ("rate", "ttft", "p95", "tpot", "e2e")
        }
        print(before, "->", after, " ".join(f"{k} {v:+.1f}%" for k, v in delta.items()))
    check(
        extra["details"]["stock512"]["answers"]
        == extra["details"]["budget2048"]["answers"]
    )
    ref = extra["details"]["mtp0"]
    for name, item in extra["details"].items():
        if "scores" not in item:
            continue
        check(len(item["scores"]) == len(item["answers"]) == 110)
        check(digest([t["prompt"] for t in fixed["strict"]]) == item["question_sha256"])
        check(sum(item["scores"]) == item["correct"])
        check(
            sum(a != b for a, b in zip(item["answers"], ref["answers"]))
            == item["changed"]
        )
        print(name, "strict JSON", item["correct"], "/ 110")
    for name in ("ple_gsq_iq3", "ple_ud_iq3"):
        report = extra[name]
        check(
            hashlib.sha256((base / "packed_ple.py").read_bytes()).hexdigest()
            == report["src_sha256"]
        )
        check(sum(v["output_elements"] for v in report["validation"]) == 9453568)
        check([t["tokens"] for t in report["timings"]] == [8, 512, 4096])
        for v in report["validation"]:
            check(v["max_abs_error"] == 0)
        for t in report["timings"]:
            check(len(t["us_staged"]) == len(t["us_fused"]) == 16)
            check(all(b < a for a, b in zip(t["us_staged"], t["us_fused"])))
            a = stats.median(t["us_staged"])
            b = stats.median(t["us_fused"])
            check(abs(100 * (1 - b / a) - t["latency_drop_pct"]) < 1e-6)
            print(
                f"{report['fmt']} {t['tokens']} tokens {a:.3f} -> {b:.3f} us  drop {100 * (1 - b / a):.2f}%"
            )
    print("Validated", len(arrays) + len(controls), "series")


if __name__ == "__main__":
    main()
