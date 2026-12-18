"""Only argument/environment checks here; scripts.selfcheck runs real PyTorch."""
import contextlib
import io
from pathlib import Path
import unittest

from scripts.selfcheck import cpu_environment, parse_args, smoke_config
from scripts.train import TrainConfig, validate_config


class SelfcheckArgumentsTests(unittest.TestCase):
    def test_defaults_and_explicit_paths(self):
        defaults = parse_args([])
        self.assertIsNone(defaults.out_dir)
        self.assertEqual(defaults.timeout, 120)
        explicit = parse_args(["--out-dir", "outputs/my-check", "--timeout", "300"])
        self.assertEqual(explicit.out_dir, Path("outputs/my-check"))
        self.assertEqual(explicit.timeout, 300)

    def test_timeout_must_be_positive(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for invalid in ("0", "-1"):
                with self.subTest(invalid=invalid), self.assertRaises(SystemExit):
                    parse_args(["--timeout", invalid])

    def test_tiny_preset_exercises_partial_cat_after_fitting(self):
        config = TrainConfig(**smoke_config(Path("data"), Path("run")))
        validate_config(config)
        self.assertEqual(config.device, "cpu")
        self.assertEqual(config.cpu_threads, 1)
        self.assertEqual(config.steps * config.batch_size * config.accumulation_steps * config.sequence_len, 64)
        self.assertGreaterEqual(config.warmup_steps, 2)
        self.assertGreater(config.steps, config.warmup_steps)
        self.assertLess(config.active_fraction, 1)

    def test_subprocesses_have_bounded_cpu_threads(self):
        environment = cpu_environment()
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            self.assertEqual(environment[name], "1")
        self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "")


if __name__ == "__main__":
    unittest.main()
