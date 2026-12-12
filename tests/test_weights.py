import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tools.verify_weights import MANIFEST, verify, weight_files


class WeightManifestTests(unittest.TestCase):
    def test_sources_cover_every_measured_weight_once(self):
        manifest = json.loads(MANIFEST.read_bytes())
        sources = manifest["weight_provenance"]["deployments"]
        names = []
        for tag, count in (("fp8", 33), ("gsq_iq3", 2), ("ud_iq3", 2), ("ud_q4", 2)):
            source = sources[tag]
            files = weight_files(manifest, tag)
            self.assertEqual(len(files), count)
            self.assertRegex(source["reference_revision"], r"^[a-f0-9]{40}$")
            self.assertEqual(
                source["commit_url"],
                "https://huggingface.co/"
                + source["repository"]
                + "/commit/"
                + source["reference_revision"],
            )
            names.extend(path.name for path, _ in files)
        self.assertCountEqual(
            names, [t["file"] for t in manifest["gguf"] + manifest["fp8"]["shards"]]
        )

    def test_layouts_and_failures(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = Path("ngram") / "table.gguf"
            expected = {"bytes": 3, "sha256": hashlib.sha256(b"ABC").hexdigest()}
            self.assertEqual(verify(root, path, expected), "missing")
            (root / path.name).write_bytes(b"ABC")
            self.assertEqual(verify(root, path, expected), "ok")
            (root / path.parent).mkdir()
            for data, result in [
                (b"AB", "size mismatch"),
                (b"ABD", "SHA-256 mismatch"),
                (b"ABC", "ok"),
            ]:
                (root / path).write_bytes(data)
                self.assertEqual(verify(root, path, expected), result)
