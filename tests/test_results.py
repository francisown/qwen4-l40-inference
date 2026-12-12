import io
import json
import unittest
from pathlib import Path
from statistics import median
from unittest.mock import patch

from serving.fifo import LongAdmission
from tools.analyze import DATA, changes, kernels, quality, read, summarize, traffic
from tools.figure import render, timeline
from tools.replay import completion, inputs, schedule


class EvidenceTest(unittest.TestCase):
    def test_accuracy(self):
        values = {k: v for k, v, _ in quality()}
        self.assertEqual(values["deployment", "gsq_iq3", "math", "1"], 191)
        self.assertEqual(values["deployment", "gsq_iq3_mtp", "math", "1"], 189)
        self.assertEqual(values["serial", "pair", "long", "1"], 12)
        summary = {k: v for k, v in traffic()}
        self.assertEqual(summary["fixed", "guarded"][0], 48)
        self.assertEqual(summary["fixed", "one_long"][0], 11)
        # Keep correct-by-deadline and total correct together for each policy.
        self.assertEqual(summary["holdout", "one_long"][1:3], [25, 41])
        self.assertEqual(summary["holdout", "auto"][1:3], [40, 40])

    def test_performance(self):
        d = summarize()
        a, b = [d["deployment", m, 512, 512, 8]["rates"] for m in ("fp8_base", "fp8_policy")]
        self.assertAlmostEqual(median(changes(a, b)), 20.33, places=2)
        a, b = [d["paired", m, 4096, 32, 1]["first"] for m in ("stock", "pair")]
        self.assertAlmostEqual(median(changes(a, b)), -5.66, places=2)
        self.assertEqual(len(read("latency")), 2193)
        self.assertEqual(len(read("traffic")), 480)
        with patch("builtins.print"):
            kernels()

    def test_report_charts(self):
        for filename, draw in (("ttft", render), ("timeline", timeline)):
            for suffix in ("", ".en"):
                path = DATA.parent / "figures" / f"{filename}{suffix}.svg"
                self.assertEqual(draw(en=bool(suffix)), path.read_text(encoding="utf8"))

    def test_deadlines_and_tail(self):
        short = [
            r
            for r in read("traffic")
            if r["scenario"] == "fixed" and r["kind"] == "short" and r["arm"] == "one_long"
        ]
        early = [r for r in short if float(r["ttft_s"]) <= 2]
        self.assertEqual(len(early), 19)
        self.assertEqual(sum(float(r["e2e_s"]) > 5 for r in early), 8)
        for arm, late_count in (("fp8_base", 2), ("fp8_policy", 0)):
            for run in ("1", "2", "3"):
                times = [
                    float(r["ttft_s"])
                    for r in read("latency")
                    if r["arm"] == arm
                    and r["run"] == run
                    and r["input_tokens"] == "512"
                    and r["concurrency"] == "8"
                    and r["experiment"] == "deployment"
                ]
                self.assertEqual(len(times), 16)
                self.assertEqual(sum(t > 2 for t in times), late_count)

    def test_inputs(self):
        prompts = inputs()
        for n in (512, 4096, 32768, 61440):
            self.assertTrue(all(len(x) == n for x in prompts[str(n)]))
        self.assertEqual(len(schedule()), 20)
        for offset, i in schedule():
            self.assertEqual(offset, i - 16 if i >= 16 else (i + 1) / 4)
            self.assertEqual(len(prompts["mixed"][str(i)]), 32768 if i >= 16 else 512)

    def test_dispatch_plans(self):
        plans = json.loads((Path(__file__).parents[1] / "projection/plans.json").read_bytes())
        keys = ("M", "N", "K", "bn", "warps")
        actual = {tuple(x[k] for k in keys) for x in plans}
        expected = {
            tuple(int(x[k]) for k in keys) for x in read("projection") if x["accepted"] == "1"
        }
        self.assertEqual(actual, expected)
        self.assertEqual(len(actual), 18)


class ReplayTest(unittest.TestCase):
    def check_stream(self, objects, model=None):
        stream = io.BytesIO(
            b"".join(b"data: " + json.dumps(x).encode() + b"\n\n" for x in objects)
            + b"data: [DONE]\n"
        )
        with patch("urllib.request.urlopen", return_value=stream):
            return completion("http://127.0.0.1:8027", model, [11, 12], 2, 0)

    def test_native_counts_ignore_text_chunk_boundaries(self):
        frames = [
            {"content": "≠", "tokens": [9]},
            {"stop": True, "timings": {"cache_n": 0, "prompt_n": 2, "predicted_n": 2}},
        ]
        self.assertTrue(self.check_stream(frames)["ok"])
        frames[-1]["timings"]["cache_n"] = 1
        with self.assertRaises(ValueError):
            self.check_stream(frames)

    def test_usage_required(self):
        frames = [{"choices": [{"text": "a"}]}, {"choices": [{"text": "b"}]}]
        with self.assertRaises(ValueError):
            self.check_stream(frames, "qwen")
        frames.append({"usage": {"prompt_tokens": 2, "completion_tokens": 2}})
        self.assertTrue(self.check_stream(frames, "qwen")["ok"])

    def test_fifo_timeout_releases_queue(self):
        gate = LongAdmission(None, threshold=1)
        gate.active = True
        with self.assertRaises(TimeoutError):
            gate("url", "model", [1], 2, 0, timeout=0.001)
        self.assertFalse(gate.waiting)
