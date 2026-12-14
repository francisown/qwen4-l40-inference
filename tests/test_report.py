"""Regression checks for the workload and scoring distinctions in the reports."""

import gzip
import hashlib
import json
import math
import unittest
from pathlib import Path
from xml.etree import ElementTree

from tools.analyze import read
from tools.figure import cdf, mtp, profile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


class ReportChecks(unittest.TestCase):
    def test_inventory_and_question_identity(self):
        manifest = json.loads((DATA / "model_manifest.json").read_bytes())
        lab = ROOT / "lab"
        _, meta = json.loads((lab / "evidence.json").read_bytes())
        with gzip.open(lab / "cases.json.gz", "rt", encoding="utf-8") as stream:
            prompts = [case["prompt"] for case in json.load(stream)["strict"]]
        digest = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
        strict = manifest["strict_json"]
        self.assertEqual(digest, strict["ordered_prompts_sha256"])
        self.assertEqual(len(prompts), strict["case_count"])
        self.assertEqual(manifest["engine"]["llama_server_sha256"], meta["binary"])
        self.assertEqual(manifest["gguf"][:2], meta["model_filenames"])
        self.assertEqual(len(manifest["gguf"]), 6)
        self.assertEqual(len(manifest["fp8"]["shards"]), 33)
        for file in manifest["gguf"] + manifest["fp8"]["shards"]:
            self.assertEqual(len(bytes.fromhex(file["sha256"])), 32)
        quality = [r for r in read("quality") if r["experiment"] == "deployment"]
        for arm, n in strict["deployment_scores"].items():
            rows = [r for r in quality if r["arm"] == arm and r["task"] == "json"]
            self.assertEqual(len(rows), len(prompts))
            self.assertEqual(sum(int(r["pass"]) for r in rows), n)
        for arm, n in [("gsq_iq3", 12), ("ud_iq3", 12), ("ud_q4", 10), ("fp8_base", 10)]:
            rows = [r for r in quality if r["arm"] == arm and r["task"] == "long"]
            self.assertEqual(sum(int(r["pass"]) for r in rows), n)
            self.assertEqual(sum(int(r["strip_fences_pass"]) for r in rows), 12)

    def test_run_size_and_tail(self):
        controls = json.loads((DATA / "controls.json").read_bytes())
        for tokens, count in [(300, 32), (512, 16), (4096, 16), (32768, 8)]:
            for mode in ("on", "off"):
                runs = controls[f"fp8_{mode}.{tokens}"]["runs"]
                self.assertEqual([(r["concurrency"], r["count"]) for r in runs], [(8, count)] * 3)
        times = sorted(
            float(r["ttft_s"])
            for r in read("latency")
            if r["experiment"] == "deployment"
            and r["arm"] == "fp8_policy"
            and r["input_tokens"] == r["output_tokens"] == "512"
            and r["concurrency"] == "8"
        )
        self.assertEqual(len(times), 48)
        self.assertEqual(
            [round(times[math.ceil(len(times) * p) - 1], 3) for p in (0.5, 0.95)], [0.290, 0.504]
        )
        sample = {
            r["arm"]: (round(float(r["ttft_s"]), 2), round(float(r["e2e_s"]), 2))
            for r in read("traffic")
            if r["scenario"] == "fixed" and r["run"] == "2" and r["id"] == "13"
        }
        self.assertEqual(sample["one_long"], (1.76, 6.35))
        self.assertEqual(sample["guarded"], (0.13, 1.84))

    def test_profile_comparison(self):
        """Keep hotspot attribution separate from the width-matched 4K trace."""
        _, meta = json.loads((ROOT / "lab/evidence.json").read_bytes())
        trace = meta["ns"]["profiles/gsq_32k_c8.sqlite"]
        group = trace["categories"]["IQ3_S MMQ"]
        self.assertEqual(group["calls"], 9639)
        self.assertAlmostEqual(group["ms"] / trace["kernel_ms"] * 100, 19.3, places=1)
        captures = json.loads((DATA / "profiles.json").read_bytes())
        means = []
        for arm, name in (("off", "mul_mat_q"), ("pair", "l40_pair_mmq")):
            (row,) = [r for r in captures[arm]["kernels"] if "(ggml_type)21, (int)32," in r["Name"]]
            self.assertIn(name + "<", row["Name"])
            self.assertEqual(int(row["Instances"]), 2016)
            means.append(float(row["Avg (ns)"]) / 1000)
        self.assertEqual([round(t, 1) for t in means], [338.5, 247.7])
        self.assertAlmostEqual((1 - means[1] / means[0]) * 100, 26.8, places=1)

    def test_tradeoff_charts(self):
        for name, render in (("cdf", cdf), ("mtp", mtp), ("profile", profile)):
            for suffix in ("", ".en"):
                svg = render(en=bool(suffix))
                ElementTree.fromstring(svg)
                self.assertEqual(svg, (ROOT / "figures" / f"{name}{suffix}.svg").read_text("utf-8"))
