from contextlib import redirect_stderr, redirect_stdout
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from nanochat.data import (ByteTokenizer, TokenData, file_sha256, load_tokenizer,
                          read_metadata, verify_dataset, write_token_split)
from scripts.generate import parse_args as parse_generate_args, validate_checkpoint_data
from scripts.prepare_data import parse_args, prepare


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def prepare_demo(self, name="data"):
        path = self.root / name
        with redirect_stdout(io.StringIO()):
            prepare(parse_args(["--source", "demo", "--output", str(path),
                                "--demo-train-docs", "12", "--demo-eval-docs", "5"]))
        return path

    def test_byte_roundtrip_and_eos(self):
        tokenizer = ByteTokenizer()
        text = "Hello, naïve 世界 🌱"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text) + [tokenizer.eos_id]), text)
        self.assertEqual(tokenizer.vocab_size, 257)

    def test_reproducible_separate_splits(self):
        first, second = self.prepare_demo("first"), self.prepare_demo("second")
        first_meta, second_meta = verify_dataset(first), verify_dataset(second)
        self.assertEqual(first_meta, second_meta)
        digests = [m["sha256"] for m in first_meta["splits"].values()]
        self.assertEqual(len(set(digests)), 3)
        self.assertEqual(load_tokenizer(first).vocab_size, 257)

    def test_sampler_resume_and_shift(self):
        path = self.prepare_demo()
        sampler = TokenData(path, 32, 3, 42)
        x, y = sampler.next_numpy_batch()
        self.assertEqual(x.shape, (3, 32))
        self.assertEqual(x.dtype, np.int64)
        self.assertTrue(x.flags.c_contiguous)
        np.testing.assert_array_equal(x[:, 1:], y[:, :-1])
        state = sampler.state_dict()
        expected = sampler.next_numpy_batch()
        restored = TokenData(path, 32, 3, 99)
        restored.load_state_dict(state)
        actual = restored.next_numpy_batch()
        for a, b in zip(expected, actual):
            np.testing.assert_array_equal(a, b)
        with self.assertRaisesRegex(ValueError, "batch geometry"):
            TokenData(path, 16, 3, 99).load_state_dict(state)

    def test_validation_does_not_consume_train_rng(self):
        path = self.prepare_demo()
        train = TokenData(path, 16, 2, 5)
        before = train.state_dict()
        validation = TokenData(path, 16, 2, 0, split="val")
        validation.next_numpy_batch()
        self.assertEqual(before, train.state_dict())
        for a, b in zip(TokenData(path, 16, 2, 0, split="val").next_numpy_batch(),
                        TokenData(path, 16, 2, 0, split="val").next_numpy_batch()):
            np.testing.assert_array_equal(a, b)

    def test_too_short_and_integrity_failure(self):
        path = self.prepare_demo()
        with self.assertRaisesRegex(ValueError, "at least"):
            TokenData(path, 100000, 1, 0)
        token_file = path / "train.bin"
        raw = bytearray(token_file.read_bytes())
        raw[0] ^= 1
        token_file.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            verify_dataset(path)

    def test_offline_text_files_and_duplicate_rejection(self):
        paths = []
        for split in ("train", "val", "test"):
            path = self.root / f"{split}.txt"
            path.write_text(f"First {split} document.\n\nSecond {split} document.\n", encoding="utf-8")
            paths.extend([f"--{split}-file", str(path)])
        output = self.root / "prepared"
        meta = prepare(parse_args(["--source", "files", "--output", str(output)] + paths))
        self.assertEqual(meta["splits"]["train"]["num_documents"], 2)
        with self.assertRaisesRegex(ValueError, "not empty"):
            prepare(parse_args(["--source", "files", "--output", str(output)] + paths))
        (self.root / "test.txt").write_bytes((self.root / "val.txt").read_bytes())
        with self.assertRaisesRegex(ValueError, "identical contents"):
            prepare(parse_args(["--source", "files", "--output", str(self.root / "other")] + paths))

    def test_metadata_schema_rejects_malformed_counts_ids_and_splits(self):
        path = self.prepare_demo()
        original = read_metadata(path)
        cases = [
            (("format_version",), True), (("format_version",), 1.0),
            (("dtype",), ">u2"), (("dtype",), "<f4"),
            (("vocab_size",), True), (("vocab_size",), 257.0), (("vocab_size",), 256),
            (("tokenizer",), []), (("tokenizer", "name"), {}),
            (("tokenizer", "name"), "unknown"), (("tokenizer", "eos_id"), 255),
            (("tokenizer", "eos_id"), True),
            (("tokenizer", "append_eos_per_document"), False),
            (("source",), []), (("source",), None),
            (("splits",), []), (("splits",), {}), (("splits", "../escape"), {}),
            (("splits", "val"), []), (("splits", "train", "num_tokens"), -1),
            (("splits", "train", "num_tokens"), 1),
            (("splits", "train", "num_tokens"), 3.5),
            (("splits", "train", "num_tokens"), True),
            (("splits", "train", "num_documents"), 0),
            (("splits", "train", "num_documents"), 1000000),
            (("splits", "train", "num_documents"), True),
            (("splits", "train", "sha256"), "not-a-hash"),
        ]
        for keys, value in cases:
            malformed = copy.deepcopy(original)
            target = malformed
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = value
            (path / "meta.json").write_text(json.dumps(malformed))
            with self.subTest(keys=keys, value=value), self.assertRaises(ValueError):
                read_metadata(path)
        (path / "meta.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "JSON object"):
            read_metadata(path)

    def test_minimal_v1_metadata_remains_supported(self):
        path = self.prepare_demo()
        meta = read_metadata(path)
        del meta["source"]
        del meta["tokenizer"]["append_eos_per_document"]
        (path / "meta.json").write_text(json.dumps(meta))
        self.assertEqual(verify_dataset(path), meta)

    def test_uint32_token_streams_remain_supported(self):
        path = self.prepare_demo()
        meta = read_metadata(path)
        meta["dtype"] = "<u4"
        for split, info in meta["splits"].items():
            filename = path / f"{split}.bin"
            np.fromfile(filename, dtype="<u2").astype("<u4").tofile(filename)
            info["sha256"] = file_sha256(filename)
        (path / "meta.json").write_text(json.dumps(meta))
        self.assertEqual(verify_dataset(path), meta)
        self.assertEqual(TokenData(path, 16, 1, 0).next_numpy_batch()[0].shape, (1, 16))

    def test_dataset_integrity_checks_token_range_and_document_count(self):
        path = self.prepare_demo()
        token_file = path / "train.bin"
        original_tokens = np.fromfile(token_file, dtype="<u2")
        original_meta = read_metadata(path)
        for token, message in ((257, "Out-of-vocabulary"), (256, "document count")):
            with self.subTest(token=token):
                tokens = original_tokens.copy()
                tokens[0] = token
                tokens.tofile(token_file)
                meta = copy.deepcopy(original_meta)
                meta["splits"]["train"]["sha256"] = file_sha256(token_file)
                (path / "meta.json").write_text(json.dumps(meta))
                with self.assertRaisesRegex(ValueError, message):
                    verify_dataset(path)

    def test_dataset_truncation_is_rejected(self):
        path = self.prepare_demo()
        token_file = path / "val.bin"
        token_file.write_bytes(token_file.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "byte length"):
            verify_dataset(path)

    def test_writer_rejects_lossy_cast_and_reserved_tokens(self):
        for tokens in ([-1], [257], [65536], [1.5], [True], [float("nan")], [256], []):
            with self.subTest(tokens=tokens):
                tokenizer = SimpleNamespace(vocab_size=257, eos_id=256, encode=lambda _: tokens)
                with self.assertRaises(ValueError):
                    write_token_split(self.root / "bad.bin", ["nonblank"], tokenizer)
        with self.assertRaisesRegex(ValueError, "must be a string"):
            write_token_split(self.root / "bad.bin", [None], ByteTokenizer())

    def test_sampler_requires_integer_geometry_and_rejects_bad_sampled_ids(self):
        path = self.prepare_demo()
        for sequence_len, batch_size in ((1.5, 1), (1, 1.5), (True, 1), (1, False), (0, 1)):
            with self.subTest(sequence_len=sequence_len, batch_size=batch_size):
                with self.assertRaisesRegex(ValueError, "positive integers"):
                    TokenData(path, sequence_len, batch_size, 0)
        token_file = path / "train.bin"
        tokens = np.fromfile(token_file, dtype="<u2")
        tokens[0] = 300
        tokens.tofile(token_file)
        sampler = TokenData(path, len(tokens) - 1, 1, 0)
        with self.assertRaisesRegex(ValueError, "Out-of-vocabulary"):
            sampler.next_numpy_batch()

    def test_files_cannot_overwrite_their_own_sources_even_with_force(self):
        output = self.root / "prepared"
        output.mkdir()
        arguments = []
        originals = {}
        for split in ("train", "val", "test"):
            source = output / f"{split}.bin"
            source.write_text(f"The {split} source must survive.\n")
            originals[source] = source.read_bytes()
            arguments += [f"--{split}-file", str(source)]
        with self.assertRaisesRegex(ValueError, "overwrite source"):
            prepare(parse_args(["--source", "files", "--output", str(output), "--force"] + arguments))
        for source, contents in originals.items():
            self.assertEqual(source.read_bytes(), contents)

    def test_failed_force_preparation_preserves_previous_dataset(self):
        output = self.prepare_demo()
        originals = {path.name: path.read_bytes() for path in output.iterdir()}
        arguments = []
        for split in ("train", "val", "test"):
            source = self.root / f"{split}.txt"
            source.write_text("\n" if split == "val" else f"A new {split} document.\n")
            arguments += [f"--{split}-file", str(source)]
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "fewer than two"):
            prepare(parse_args(["--source", "files", "--output", str(output), "--force"] + arguments))
        self.assertEqual({path.name: path.read_bytes() for path in output.iterdir()}, originals)

    def test_identical_tokenized_splits_are_rejected_after_blank_line_filtering(self):
        arguments = []
        for index, split in enumerate(("train", "val", "test")):
            source = self.root / f"{split}.txt"
            source.write_text("Repeated source document.\n" + "\n" * index)
            arguments += [f"--{split}-file", str(source)]
        output = self.root / "bad_splits"
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "identical contents"):
            prepare(parse_args(["--source", "files", "--output", str(output)] + arguments))
        self.assertFalse(output.exists())

    def test_wikitext_keeps_official_splits_separate_with_lazy_iteration(self):
        class DatasetRows(list):
            def __init__(self, split):
                super().__init__([{"text": f"Unique {split} row."}, {"text": "\n"}])
                self._fingerprint = f"fingerprint-{split}"

        dataset = {split: DatasetRows(split) for split in ("train", "validation", "test")}
        fake_module = SimpleNamespace(load_dataset=lambda *a, **kw: dataset)
        output = self.root / "wikitext"
        with patch.dict(sys.modules, {"datasets": fake_module}), \
                patch("scripts.prepare_data.importlib.metadata.version", return_value="test-version"), \
                redirect_stdout(io.StringIO()):
            meta = prepare(parse_args(["--source", "wikitext2", "--output", str(output)]))
        for split, source_split in (("train", "train"), ("val", "validation"), ("test", "test")):
            tokens = np.fromfile(output / f"{split}.bin", dtype="<u2")
            self.assertEqual(ByteTokenizer().decode(tokens), f"Unique {source_split} row.")
            self.assertEqual(meta["splits"][split]["num_documents"], 1)
            self.assertEqual(meta["source"]["fingerprints"][split], f"fingerprint-{source_split}")

    def test_generation_checkpoint_identity_validation_without_torch(self):
        path = self.prepare_demo()
        checkpoint = {"format_version": 1, "model_config": {"vocab_size": 257}, "model": {},
                      "data_fingerprint": hashlib.sha256((path / "meta.json").read_bytes()).hexdigest()}
        self.assertEqual(validate_checkpoint_data(checkpoint, path)["vocab_size"], 257)
        self.assertEqual(validate_checkpoint_data({**checkpoint, "format_version": 2}, path)["vocab_size"], 257)
        for key, value in (("format_version", True), ("format_version", 3), ("model", None),
                           ("model_config", {}), ("data_fingerprint", "0" * 64)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_checkpoint_data({**checkpoint, key: value}, path)
        meta = read_metadata(path)
        meta["source"]["seed"] += 1
        (path / "meta.json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "does not match the checkpoint"):
            validate_checkpoint_data(checkpoint, path)

    def test_generation_rejects_nonfinite_sampling_and_invalid_device(self):
        base = ["--checkpoint", "trusted.pt", "--data", "prepared"]
        for flags in (["--temperature", "nan"], ["--temperature", "inf"],
                      ["--temperature", "-1"], ["--cpu-threads", "0"],
                      ["--max-new-tokens", "-1"], ["--top-k", "-1"], ["--device", "meta"]):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_generate_args(base + flags)
        self.assertEqual(parse_generate_args(base + ["--temperature", "0", "--device", "cuda:0"]).temperature, 0)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_tensor_batch(self):
        import torch

        path = self.prepare_demo()
        x, y = TokenData(path, 16, 2, 0).next_batch("cpu")
        self.assertEqual(x.dtype, torch.long)
        self.assertEqual(y.dtype, torch.long)
        self.assertTrue(x.is_contiguous() and y.is_contiguous())
        self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))


if __name__ == "__main__":
    unittest.main()
