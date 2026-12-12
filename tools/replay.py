"""Replay a fixed-token batch or scheduled traffic against a warmed local server."""

import argparse
import gzip
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from serving.admission import BurstGate, Settings
from serving.fifo import LongAdmission
from serving.switching import SwitchingGate

DATA = Path(__file__).resolve().parents[1] / "data"


def inputs():
    with gzip.open(DATA / "inputs.json.gz", "rt") as f:
        return json.load(f)


def completion(url, model, ids, output_length, request_id, timeout=900):
    native = model is None
    payload = {"prompt": ids, "stream": True, "temperature": 0, "seed": 42, "ignore_eos": True}
    if native:
        payload.update(
            n_predict=output_length, cache_prompt=False, return_tokens=True, return_progress=True
        )
    else:
        payload.update(
            model=model, max_tokens=output_length, stream_options={"include_usage": True}
        )
    endpoint = "/completion" if native else "/v1/completions"
    req = urllib.request.Request(
        url.rstrip("/") + endpoint,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    wall = time.time()
    events = []
    counts = None
    complete = False
    with urllib.request.urlopen(req, timeout=timeout) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                complete = True
                break
            packet = json.loads(raw)
            if packet.get("error"):
                raise RuntimeError(packet["error"])
            if native:
                text = packet.get("content")
                if packet.get("stop"):
                    t = packet["timings"]
                    if packet.get("truncated") or t["cache_n"] != 0:
                        raise ValueError("unexpected truncation or prefix reuse")
                    counts = t["prompt_n"], t["predicted_n"]
                    complete = True
            else:
                choices = packet.get("choices", [])
                text = choices[0].get("text") if choices else None
                if usage := packet.get("usage"):
                    counts = usage["prompt_tokens"], usage["completion_tokens"]
            if text:
                events.append({"t_s": time.perf_counter() - start})
    elapsed = time.perf_counter() - start
    if not complete or not events or counts != (len(ids), output_length):
        raise ValueError(f"incomplete stream or wrong token counts: {counts}")
    return {
        "request_id": request_id,
        "ok": True,
        "started_unix": wall,
        "prompt_tokens": len(ids),
        "completion_tokens": output_length,
        "ttft_s": events[0]["t_s"],
        "e2e_s": elapsed,
        "tpot_s": (events[-1]["t_s"] - events[0]["t_s"]) / (output_length - 1),
        "stream_events": events,
    }


def schedule():
    tasks = [(i / 4 + 0.25, i) for i in range(16)] + [(float(i), i + 16) for i in range(4)]
    return sorted(tasks)


def run(opts):
    payload = inputs()
    if opts.mixed:
        client = {
            "direct": completion,
            "one_long": LongAdmission(completion),
            "guarded": BurstGate(completion, Settings(defer_s=7, drain_to=0)),
            "auto": SwitchingGate(completion),
        }[opts.mixed]
        prompts = [payload["mixed"][str(i)] for i in range(20)]
        tasks = schedule()
        output, workers = 128, 20
    else:
        client = completion
        if opts.length == 300:
            with gzip.open(DATA.parent / "lab" / "cases.json.gz", "rt", encoding="utf-8") as f:
                available = json.load(f)["300"]
        else:
            available = payload[str(max(opts.length, 512))]
        if opts.count > len(available) or opts.count < opts.concurrency or opts.output < 2:
            raise ValueError(f"need concurrency <= count <= {len(available)} and output >= 2")
        prompts = [row[: opts.length] for row in available]
        tasks = [(0, i) for i in range(opts.count)]
        output, workers = opts.output, opts.concurrency
    if opts.warmup_batch:
        if opts.mixed or opts.skip_warmup:
            raise ValueError("--warmup-batch needs a fixed-length run with warmup enabled")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            warmups = [
                pool.submit(completion, opts.url, opts.model, ids, 64, "warmup")
                for ids in prompts[:workers]
            ]
            for task in warmups:
                task.result()
    elif not opts.skip_warmup:
        completion(opts.url, opts.model, prompts[-1], 8, "warmup")

    def send(item):
        offset, index = item
        if opts.mixed:
            time.sleep(max(0, begin + offset - time.perf_counter()))
        actual = time.perf_counter() - begin
        row = client(opts.url, opts.model, prompts[index], output, index)
        row["sent_s"] = actual
        if opts.mixed:
            row.update(scheduled_s=offset, kind="short" if index < 16 else "long")
        return row

    begin = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(send, tasks))
    elapsed = time.perf_counter() - begin
    summary = {
        "requests": len(rows),
        "wall_s": elapsed,
        "tok_s": sum(r["completion_tokens"] for r in rows) / elapsed,
    }
    for group in ["short", "long"] if opts.mixed else ["all"]:
        subset = [r for r in rows if r.get("kind", "all") == group]
        summary[group] = {
            f"{field}_p{p}": sorted(x[field] for x in subset)[math.ceil(len(subset) * p / 100) - 1]
            for field in ["ttft_s", "e2e_s", "tpot_s"]
            for p in [50, 95]
        }
        if group == "short":
            summary[group]["timely"] = sum(r["ttft_s"] <= 2 and r["e2e_s"] <= 5 for r in subset)
    return {"summary": summary, "requests": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8027")
    ap.add_argument("--model", help="vLLM model alias. Omit for native llama.cpp.")
    ap.add_argument("--length", type=int, choices=[256, 300, 512, 4096, 32768, 61440], default=4096)
    ap.add_argument("--output", type=int, default=32)
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--concurrency", type=int, choices=[1, 8], default=1)
    ap.add_argument(
        "--mixed",
        choices=["direct", "one_long", "guarded", "auto"],
        help="Override batch settings with scheduled 16 short + 4 long requests",
    )
    ap.add_argument(
        "--warmup-batch", action="store_true", help="Warm each worker with a 64-token response"
    )
    ap.add_argument("--skip-warmup", action="store_true")
    ap.add_argument("--save", type=Path)
    opts = ap.parse_args()
    if opts.save and opts.save.exists():
        ap.error("refusing to overwrite a result file")
    result = run(opts)
    print(json.dumps(result["summary"], indent=2))
    if opts.save:
        opts.save.parent.mkdir(parents=True, exist_ok=True)
        with opts.save.open("x") as fp:
            json.dump(result, fp)


if __name__ == "__main__":
    main()
