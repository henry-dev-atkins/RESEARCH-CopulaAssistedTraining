import json
from pathlib import Path
import tempfile
import unittest

from scripts.run_benchmark import load_request


class StandardRunnerTests(unittest.TestCase):
    def test_shipped_request_is_valid(self):
        root = Path(__file__).resolve().parents[1]
        config = load_request(root / "configs" / "runner" / "benchmark_request.json")
        self.assertEqual(config.method, "cat")
        self.assertEqual(config.active_fraction, 0.5)

    def test_request_merges_base_config_and_overrides(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "base.json").write_text(json.dumps({
                "method": "cat", "device": "cpu", "steps": 5,
                "active_fraction": 0.5, "data": "data/demo", "out_dir": "outputs/base",
            }))
            request = root / "request.json"
            request.write_text(json.dumps({
                "base_config": "base.json",
                "overrides": {"active_fraction": 0.1, "out_dir": "temp/run"},
            }))

            config = load_request(request)

        self.assertEqual(config.method, "cat")
        self.assertEqual(config.active_fraction, 0.1)
        self.assertEqual(config.out_dir, "temp/run")
        self.assertEqual(config.data, "data/demo")

    def test_request_rejects_unknown_overrides(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "base.json").write_text(json.dumps({"method": "cat"}))
            request = root / "request.json"
            request.write_text(json.dumps({
                "base_config": "base.json", "overrides": {"unsupported": True},
            }))

            with self.assertRaisesRegex(ValueError, "unknown override"):
                load_request(request)


if __name__ == "__main__":
    unittest.main()
