"""Replay the exact synthetic workload against an isolated local llama.cpp b13084."""

import argparse
import gzip
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen


def post(base, route, payload):
    req = Request(
        base + route,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urlopen(req, timeout=900)


def one(base, ids, n):
    payload = {
        "prompt": ids,
        "n_predict": n,
        "stream": True,
        "ignore_eos": True,
        "temperature": 0,
        "seed": 42,
        "cache_prompt": False,
        "return_tokens": True,
        "return_progress": True,
    }
    start = perf_counter()
    first = last = None
    final = None
    with post(base, "/completion", payload) as resp:
        for raw in resp:
            if not raw.startswith(b"data:"):
                continue
            line = raw[5:].strip()
            if line == b"[DONE]":
                break
            e = json.loads(line)
            if e.get("error"):
                raise RuntimeError(e["error"])
            if e.get("content"):
                last = perf_counter()
                if first is None:
                    first = last
            if e.get("stop"):
                final = e
    stop = perf_counter()
    if first is None or not final or final.get("truncated"):
        raise RuntimeError("Empty, incomplete or truncated stream")
    t = final["timings"]
    if (t["prompt_n"], t["predicted_n"], t["cache_n"]) != (len(ids), n, 0):
        raise RuntimeError("Unexpected prompt, generation or cache count")
    return {
        "ttft_s": first - start,
        "e2e_s": stop - start,
        "tpot_ms": 1000 * (last - first) / (n - 1),
        "drafts": t.get("draft_n", 0),
        "accepted": t.get("draft_n_accepted", 0),
    }


def measure(url, batch, n, warm):
    def loop(prompts, length):
        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(lambda ids: one(url, ids, length), prompts))

    if warm:
        loop(batch[:8], 64)
    start = perf_counter()
    rows = loop(batch, n)
    elapsed = perf_counter() - start
    ttft = sorted(t["ttft_s"] for t in rows)
    return {
        "input_tokens": len(batch[0]),
        "output_tokens": n,
        "count": len(rows),
        "wall_s": elapsed,
        "input_set_sha256": hashlib.sha256(json.dumps(batch).encode()).hexdigest(),
        "tok_s": n * len(rows) / elapsed,
        "ttft_p50": ttft[math.ceil(0.50 * len(rows)) - 1],
        "ttft_p95": ttft[math.ceil(0.95 * len(rows)) - 1],
        "requests": rows,
    }


def structured(url, cases):
    for index, case in enumerate(cases):
        body = {
            "messages": [{"role": "user", "content": case["prompt"]}],
            "temperature": 0,
            "seed": 42,
            "reasoning_effort": "off",
            "cache_prompt": False,
            "max_tokens": 128,
        }
        with post(url, "/v1/chat/completions", body) as answer:
            msg = json.load(answer)["choices"][0]["message"]
        if msg.get("reasoning_content") or msg.get("reasoning"):
            raise RuntimeError("Unexpected reasoning")
        try:
            got = json.loads(msg["content"])
            passed = json.dumps(got, sort_keys=True) == json.dumps(
                case["expected"], sort_keys=True
            )
        except (ValueError, TypeError):
            passed = False
        yield {"case": index, "answer": msg["content"], "passed": passed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=["short", "screen", "long", "json"])
    ap.add_argument("--port", type=int, default=8027)
    ap.add_argument("--output", type=Path, required=True)
    options = ap.parse_args()
    url = f"http://127.0.0.1:{options.port}"
    with gzip.open(
        Path(__file__).with_name("cases.json.gz"), "rt", encoding="utf-8"
    ) as stream:
        fixed = json.load(stream)
    with options.output.open("x", encoding="utf8") as out:
        if options.workload == "json":
            rows = list(structured(url, fixed["strict"]))
            print("strict JSON", sum(row["passed"] for row in rows), "/", len(rows))
            json.dump(rows, out, ensure_ascii=False)
            return
        work = {
            "short": [(300, 300)],
            "screen": [(4096, 128)],
            "long": [(4096, 128), (40960, 300)],
        }
        for k, n in work[options.workload]:
            for trial in (1, 2, 3):
                result = measure(
                    url, fixed[str(k)], n, k == 300 or (k == 4096 and trial == 1)
                )
                result.update(round=trial)
                print(k, trial, round(result["tok_s"], 2), flush=True)
                print(json.dumps(result), file=out, flush=True)


if __name__ == "__main__":
    main()
