"""Audit the numerical release and recompute tables without GPU dependencies."""

import csv
import json
import math
from collections import defaultdict
from itertools import chain
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "data"
FIELDS = ["experiment", "arm", "run", "input_tokens", "output_tokens", "concurrency"]


def read(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, context):
    if not ok:
        raise ValueError(f"Inconsistent data: {context}")


def quantile(values, p):
    seq = sorted(values)
    return seq[math.ceil(len(seq) * p / 100) - 1]


def changes(original, candidate):
    return [100 * (y / x - 1) for x, y in zip(original, candidate, strict=True)]


def summarize():
    samples = defaultdict(list)
    for r in read("latency"):
        samples[tuple(r[k] for k in FIELDS)].append(r)
    groups = defaultdict(dict)
    for row in read("batches"):
        key = tuple(row[k] for k in FIELDS)
        exp, arm, rep, k, n, c = key
        reqs = samples.pop(key)
        count = int(row["requests"])
        require(
            len(reqs) == count and sorted(int(x["index"]) for x in reqs) == list(range(count)), key
        )
        for r in reqs:
            require(
                0 < float(r["ttft_s"]) <= float(r["e2e_s"]) <= float(row["wall_s"])
                and float(r["tpot_s"]) > 0,
                key,
            )
        batch = groups[(exp, arm, int(k), int(n), int(c))]
        batch[int(rep)] = (int(n) * count / float(row["wall_s"]), reqs, float(row["memory_mib"]))
    require(not samples, "unmatched latency rows")
    output = {}
    for key, batch in groups.items():
        require(set(batch) == {1, 2, 3}, key)
        ordered = [batch[i] for i in [1, 2, 3]]
        rates = [b[0] for b in ordered]
        item = {"tok_s": median(rates), "rates": rates, "memory_mib": median(b[2] for b in ordered)}
        for field in ("ttft", "tpot", "e2e"):
            values = [[float(x[field + "_s"]) for x in b[1]] for b in ordered]
            for p in (50, 95):
                rounds = [quantile(v, p) for v in values]
                item[field + str(p)] = (
                    quantile(chain.from_iterable(values), p)
                    if key[0] == "deployment"
                    else median(rounds)
                )
                if field == "ttft" and p == 50:
                    item["first"] = rounds
        output[key] = item
    return output


def traffic():
    groups = defaultdict(list)
    for row in read("traffic"):
        groups[row["scenario"], row["arm"], row["run"]].append(row)
    results = defaultdict(list)
    for (scenario, arm, run), batch in groups.items():
        short = [x for x in batch if x["kind"] == "short"]
        long = [x for x in batch if x["kind"] == "long"]
        require(
            (len(short), len(long)) == (16, 4) and len({r["wall_s"] for r in batch}) == 1,
            (scenario, arm, run),
        )
        require(
            all(0 <= float(x["queue_s"]) <= float(x["ttft_s"]) <= float(x["e2e_s"]) for x in batch),
            arm,
        )
        if scenario == "fixed":
            require(
                all(
                    int(x["output_tokens"]) == 128
                    and int(x["input_tokens"]) == (512 if x["kind"] == "short" else 32768)
                    for x in batch
                ),
                scenario,
            )
        timely = [x for x in short if float(x["ttft_s"]) <= 2 and float(x["e2e_s"]) <= 5]
        results[scenario, arm].append(
            [
                len(timely),
                sum(x["correct"] == "1" for x in timely),
                sum(x["correct"] == "1" for x in short),
                quantile([float(x["ttft_s"]) for x in short], 95),
                quantile([float(x["e2e_s"]) for x in short], 95),
                quantile([float(x["e2e_s"]) for x in long], 95),
                sum(int(x["output_tokens"]) for x in batch) / float(batch[0]["wall_s"]),
            ]
        )
    for key, rows in results.items():
        require(len(rows) == 3, key)
        yield (
            key,
            [sum(col) if i < 3 else median(col) for i, col in enumerate(zip(*rows, strict=True))],
        )


def quality():
    groups = defaultdict(dict)
    for row in read("quality"):
        group = groups[row["experiment"], row["arm"], row["task"], row["run"]]
        require(row["item"] not in group and row["pass"] in ("0", "1"), row["arm"])
        group[row["item"]] = row
    for (experiment, arm, task, run), group in sorted(groups.items()):
        if experiment == "serial":
            ref = groups["serial", "stock", task, run]
            require(
                all(x["answer_sha256"] == ref[i]["answer_sha256"] for i, x in group.items()), arm
            )
        yield (experiment, arm, task, run), sum(int(x["pass"]) for x in group.values()), len(group)


def kernels():
    profiles = json.loads((DATA / "profiles.json").read_bytes())
    a, b = [
        max(profiles[key]["kernels"], key=lambda row: int(row["Instances"]))
        for key in ["off", "pair"]
    ]
    require(
        a["Instances"] == b["Instances"]
        and "l40_pair_mmq" in b["Name"]
        and "mul_mat_q" in a["Name"],
        "Nsight",
    )
    print(
        "MMQ calls, microseconds and time change:",
        a["Instances"],
        float(a["Avg (ns)"]) / 1000,
        float(b["Avg (ns)"]) / 1000,
        round(100 * (float(b["Avg (ns)"]) / float(a["Avg (ns)"]) - 1), 2),
        "%",
    )
    micro = defaultdict(dict)
    for r in read("micro"):
        micro[r["seed"], r["skew"], r["K"], r["tokens"], r["J"]][r["variant"]] = r
    require(len(micro) == 144, "micro pairs")
    points = defaultdict(list)
    for (_, _, k, n, j), pair in micro.items():
        ref, opt = pair["base"], pair["pair"]
        require(ref["output_sha256"] == opt["output_sha256"], (k, n, j))
        if int(n) == 32 * int(j):
            points[k, n, j].append(100 * (float(opt["us"]) / float(ref["us"]) - 1))
    print("Bitwise matched output digests:", len(micro))
    for key, vals in sorted(points.items()):
        print("K, tokens, J:", key, round(median(vals), 2), "%")


def additional_results():
    projected = defaultdict(dict)
    for row in read("projection_service"):
        key = (row["input_tokens"], row["concurrency"], row["config"])
        projected[key][int(row["round"])] = float(row["out_tok_s"])
    for length, c, mode in sorted(projected):
        if mode != "policy":
            continue
        before, after = (
            [projected[length, c, cfg][i] for i in (1, 2, 3)] for cfg in ("policy", "kernel")
        )
        print(
            "Triton input, concurrency, throughput change:",
            length,
            c,
            round(median(changes(before, after)), 2),
            "%",
        )
    for length in ("61440", "330752"):
        batch = [
            r for r in read("cache") if r["length"] == length and r["query"] == "changed_question"
        ]
        print(
            "Cache tokens, uncached/cached TTFT (s):",
            length,
            *[round(median(float(r[k]) for r in batch), 3) for k in ("uncached_s", "cached_s")],
        )
    cap = json.loads((DATA / "capacity.json").read_bytes())
    for row in cap["workloads"].values():
        require(median(row["throughput_rounds"]) == row["throughput_median"], "capacity median")
        print(
            "Shared context pool, input, throughput:",
            cap["context_total"],
            row["input_tokens"],
            round(row["throughput_median"], 2),
        )


def main():
    kernels()
    additional_results()
    stats = summarize()
    print(
        "suite arm input output concurrency | tok/s TTFT50_ms TTFT95_ms TPOT50_ms E2E95_ms | paired throughput% TTFT%"
    )
    for key, s in sorted(stats.items()):
        exp, arm, k, n, c = key
        original = {
            "pair": "stock",
            "pairgate": "stock",
            "gsq_iq3_batch": "gsq_iq3",
            "gsq_iq3_mtp": "gsq_iq3",
            "fp8_policy": "fp8_base",
        }.get(arm)
        pct = []
        if original:
            base = stats[exp, original, k, n, c]
            pct = [round(median(changes(base[x], s[x])), 2) for x in ["rates", "first"]]
        print(
            *key,
            "|",
            round(s["tok_s"], 2),
            *[round(s[x] * 1000, 2) for x in ["ttft50", "ttft95", "tpot50", "e2e95"]],
            "|",
            *pct,
        )
    print("Traffic: timely, timely-correct, correct, short TTFT95, short E2E95, long E2E95, tok/s")
    print("Fixed generation is unscored. Latencies in seconds.")
    for key, fields in traffic():
        print(*key, *[round(x, 3) for x in fields])
    for key, passed, n in quality():
        print(*key, f"{passed}/{n}")


if __name__ == "__main__":
    main()
