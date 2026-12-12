"""Check the published MTP, long-prompt and packed-lookup evidence on CPU."""

import contextlib
import gzip
import io
import json
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from lab import verify_results
from tools import replay

ROOT = Path(__file__).resolve().parents[1]


class LabTest(unittest.TestCase):
    def test_evidence(self):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            verify_results.main()
        lines = log.getvalue()
        self.assertIn("Validated 28 series", lines)
        self.assertIn(
            "stock512.40960 -> budget2048.40960 rate +32.8% ttft -26.8% p95 -26.6%", lines
        )
        self.assertIn("fp8_off.32768 -> fp8_on.32768 rate -3.2%", lines)
        self.assertIn("stock2048.4096 -> pair2048.4096 rate -0.8%", lines)

    def test_long_controls_and_scores(self):
        groups, extra = json.loads((ROOT / "lab/evidence.json").read_bytes())
        ref = extra["details"]["stock512"]
        target = extra["details"]["budget2048"]
        self.assertEqual(target["config"], dict(ref["config"], ubatch=2048))
        self.assertEqual(target["backend"], ref["backend"])
        self.assertEqual(target["correct"], 86)
        self.assertEqual(target["answers"], ref["answers"])
        self.assertEqual(groups["budget2048.40960"]["nreq"], 24)
        before, after = [extra["details"][k]["scores"] for k in ("mtp0", "mtp3")]
        self.assertEqual(sum(before), sum(after))
        self.assertEqual(sum(a != b for a, b in zip(before, after)), 2)

    def test_batch_warmup_is_excluded(self):
        with gzip.open(ROOT / "lab/cases.json.gz", "rt", encoding="utf-8") as f:
            prompts = json.load(f)["300"]
        opts = Namespace(
            mixed=None,
            length=300,
            output=300,
            concurrency=8,
            count=32,
            warmup_batch=True,
            skip_warmup=False,
            url="http://127.0.0.1",
            model="qwen",
        )

        def stream(url, model, ids, n, request_id):
            self.assertEqual(model, "qwen")
            self.assertEqual(len(ids), 300)
            if request_id != "warmup":
                self.assertEqual(ids, prompts[request_id])
            return {"completion_tokens": n, "ttft_s": 0.1, "tpot_s": 0.01, "e2e_s": 3.09}

        with patch.object(replay, "completion", side_effect=stream) as completion:
            result = replay.run(opts)
        self.assertEqual([c.args[3] for c in completion.call_args_list], [64] * 8 + [300] * 32)
        self.assertEqual(result["summary"]["requests"], 32)
        self.assertEqual(sum(r["completion_tokens"] for r in result["requests"]), 9600)
