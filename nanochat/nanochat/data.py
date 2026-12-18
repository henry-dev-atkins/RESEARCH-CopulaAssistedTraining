"""Deterministic token files and resumable single-process random batch sampling.

PyTorch is imported only when a batch is requested, so data preparation and
integrity checks also work in lightweight environments without PyTorch.
"""

from __future__ import annotations

import copy
import hashlib
import json
import numbers
from pathlib import Path
import re
from typing import Iterable

import numpy as np


class ByteTokenizer:
    """UTF-8 bytes plus a distinct end-of-document token; useful for smoke tests."""

    name = "byte"
    vocab_size = 257
    eos_id = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, tokens: Iterable[int]) -> str:
        return bytes(int(t) for t in tokens if int(t) != self.eos_id).decode(
            "utf-8", errors="replace"
        )


class GPT2Tokenizer:
    """Fixed GPT-2 BPE. The optional tiktoken dependency downloads its vocabulary."""

    name = "gpt2"

    def __init__(self):
        try:
            import tiktoken
        except ImportError as exc:
            raise RuntimeError("GPT-2 tokenization requires: pip install tiktoken") from exc
        self.encoding = tiktoken.get_encoding("gpt2")
        self.vocab_size = self.encoding.n_vocab
        self.eos_id = self.encoding.eot_token

    def encode(self, text: str) -> list[int]:
        # Treat apparent special-token strings in a source file as ordinary text.
        return self.encoding.encode_ordinary(text)

    def decode(self, tokens: Iterable[int]) -> str:
        return self.encoding.decode([int(t) for t in tokens if int(t) != self.eos_id])


def make_tokenizer(name: str):
    if name == "byte":
        return ByteTokenizer()
    if name == "gpt2":
        return GPT2Tokenizer()
    raise ValueError(f"Unsupported tokenizer: {name!r}; expected byte or gpt2")


def read_metadata(path: str | Path) -> dict:
    path = Path(path)
    with (path / "meta.json").open(encoding="utf-8") as handle:
        meta = json.load(handle)
    if not isinstance(meta, dict):
        raise ValueError("Token dataset metadata must be a JSON object")
    if type(meta.get("format_version")) is not int or meta["format_version"] != 1:
        raise ValueError("Unsupported token dataset format_version")
    if meta.get("dtype") not in ("<u2", "<u4"):
        raise ValueError("Token dataset dtype must be little-endian uint16 or uint32")
    vocab_size = meta.get("vocab_size")
    if type(vocab_size) is not int or not 2 <= vocab_size <= 2**32:
        raise ValueError("Token dataset vocab_size must be an integer between 2 and 2**32")
    if vocab_size > 2 ** (8 * np.dtype(meta["dtype"]).itemsize):
        raise ValueError("Token dataset dtype cannot represent its vocabulary")
    tokenizer = meta.get("tokenizer")
    if not isinstance(tokenizer, dict):
        raise ValueError("Token dataset tokenizer must be an object")
    canonical = {"byte": (257, 256), "gpt2": (50257, 50256)}
    name = tokenizer.get("name")
    if not isinstance(name, str) or name not in canonical:
        raise ValueError("Token dataset tokenizer name must be byte or gpt2")
    eos_id = tokenizer.get("eos_id")
    if type(eos_id) is not int or (vocab_size, eos_id) != canonical[name]:
        raise ValueError("Token dataset vocabulary or eos_id does not match its tokenizer")
    if tokenizer.get("append_eos_per_document", True) is not True:
        raise ValueError("Token dataset must append EOS after every document")
    if name == "gpt2" and tokenizer.get("encoding_name", "gpt2") != "gpt2":
        raise ValueError("GPT-2 token dataset encoding_name must be gpt2")
    source = meta.get("source")
    if "source" in meta and (not isinstance(source, dict)
                               or not isinstance(source.get("name"), str) or not source["name"]):
        raise ValueError("Token dataset source must contain a nonempty name")
    splits = meta.get("splits")
    if not isinstance(splits, dict) or set(splits) != {"train", "val", "test"}:
        raise ValueError("Token dataset must contain exactly train, val, and test splits")
    for split, info in splits.items():
        if not isinstance(info, dict):
            raise ValueError(f"Metadata for split {split!r} must be an object")
        count, documents = info.get("num_tokens"), info.get("num_documents")
        if type(count) is not int or count < 2:
            raise ValueError(f"num_tokens for split {split!r} must be an integer of at least two")
        if type(documents) is not int or documents < 1 or documents * 2 > count:
            raise ValueError(f"num_documents for split {split!r} is invalid for its token count")
        if not isinstance(info.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", info["sha256"]):
            raise ValueError(f"SHA256 for split {split!r} must contain 64 lowercase hex characters")
    return meta


def load_tokenizer(path: str | Path):
    meta = read_metadata(path)
    tokenizer = make_tokenizer(meta["tokenizer"]["name"])
    if tokenizer.vocab_size != meta["vocab_size"] or tokenizer.eos_id != meta["tokenizer"]["eos_id"]:
        raise ValueError("Saved tokenizer metadata does not match the installed tokenizer")
    return tokenizer


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_token_split(path: str | Path, documents: Iterable[str], tokenizer) -> dict:
    """Write one source pass, appending EOS after each nonempty document.

    The stream is not shuffled or split here. Caller supplies already separated
    train/validation/test sources. Memory usage is bounded by one document.
    """
    if type(tokenizer.vocab_size) is not int or not 2 <= tokenizer.vocab_size <= 2**32:
        raise ValueError("Tokenizer vocabulary must be an integer between 2 and 2**32")
    if type(tokenizer.eos_id) is not int or not 0 <= tokenizer.eos_id < tokenizer.vocab_size:
        raise ValueError("Tokenizer eos_id must be an integer within its vocabulary")
    dtype = np.dtype("<u2" if tokenizer.vocab_size <= 65536 else "<u4")
    token_count = document_count = 0
    digest = hashlib.sha256()
    with Path(path).open("wb") as handle:
        for document in documents:
            if not isinstance(document, str):
                raise ValueError("Each source document must be a string")
            if not document.strip():
                continue
            tokens = list(tokenizer.encode(document))
            if not tokens:
                raise ValueError("Tokenizer returned no tokens for a nonblank document")
            if any(not isinstance(token, numbers.Integral) or isinstance(token, (bool, np.bool_))
                   or not 0 <= token < tokenizer.vocab_size for token in tokens):
                raise ValueError("Tokenizer produced a noninteger or out-of-vocabulary token ID")
            if tokenizer.eos_id in tokens:
                raise ValueError("Source text tokenizer emitted the reserved EOS token")
            tokens.append(tokenizer.eos_id)
            raw = np.asarray(tokens, dtype=dtype).tobytes()
            handle.write(raw)
            digest.update(raw)
            token_count += len(tokens)
            document_count += 1
    if token_count < 2:
        raise ValueError(f"Split {Path(path).stem!r} contains fewer than two tokens")
    return {"num_tokens": token_count, "num_documents": document_count, "sha256": digest.hexdigest()}


def verify_dataset(path: str | Path) -> dict:
    """Verify lengths, hashes, token IDs and document counts in a bounded pass."""
    path = Path(path)
    meta = read_metadata(path)
    dtype = np.dtype(meta["dtype"])
    itemsize = dtype.itemsize
    for split, info in meta["splits"].items():
        token_file = path / f"{split}.bin"
        if token_file.stat().st_size != info["num_tokens"] * itemsize:
            raise ValueError(f"Token count / byte length mismatch in split {split!r}")
        digest = hashlib.sha256()
        document_count = 0
        invalid_tokens = False
        with token_file.open("rb") as handle:
            for raw in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(raw)
                tokens = np.frombuffer(raw, dtype=dtype)
                invalid_tokens |= bool(np.any(tokens >= meta["vocab_size"]))
                document_count += int(np.count_nonzero(tokens == meta["tokenizer"]["eos_id"]))
                last_token = int(tokens[-1])
        if digest.hexdigest() != info["sha256"]:
            raise ValueError(f"SHA256 mismatch in split {split!r}")
        if invalid_tokens:
            raise ValueError(f"Out-of-vocabulary token ID in split {split!r}")
        if document_count != info["num_documents"] or last_token != meta["tokenizer"]["eos_id"]:
            raise ValueError(f"EOS / document count mismatch in split {split!r}")
    if len({info["sha256"] for info in meta["splits"].values()}) != 3:
        raise ValueError("Train, validation and test token streams have identical contents")
    return meta


class TokenData:
    """Memmapped tokens with an independent, serializable NumPy sampling RNG."""

    def __init__(self, path, sequence_len, batch_size, seed, split="train"):
        if (type(sequence_len) is not int or type(batch_size) is not int
                or sequence_len < 1 or batch_size < 1):
            raise ValueError("sequence_len and batch_size must be positive integers")
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val, or test")
        self.path = Path(path)
        self.meta = read_metadata(self.path)
        self.sequence_len = int(sequence_len)
        self.batch_size = int(batch_size)
        self.split = split
        self.vocab_size = self.meta["vocab_size"]
        self.num_tokens = self.meta["splits"][split]["num_tokens"]
        dtype = np.dtype(self.meta["dtype"])
        data_path = self.path / f"{split}.bin"
        if data_path.stat().st_size != self.num_tokens * dtype.itemsize:
            raise ValueError(f"Token file length does not match metadata: {data_path}")
        if self.num_tokens <= self.sequence_len:
            raise ValueError(
                f"{split} has {self.num_tokens} tokens; at least {self.sequence_len + 1} "
                "are needed for one sequence and its next-token targets"
            )
        self.tokens = np.memmap(data_path, dtype=dtype, mode="r", shape=(self.num_tokens,))
        self.rng = np.random.default_rng(seed)

    def next_numpy_batch(self):
        """Return contiguous int64 arrays; also supports CPU-only data testing."""
        starts = self.rng.integers(0, self.num_tokens - self.sequence_len, size=self.batch_size)
        positions = starts[:, None] + np.arange(self.sequence_len)[None, :]
        x = np.ascontiguousarray(self.tokens[positions], dtype=np.int64)
        y = np.ascontiguousarray(self.tokens[positions + 1], dtype=np.int64)
        if np.any(x >= self.vocab_size) or np.any(y >= self.vocab_size):
            raise ValueError(f"Out-of-vocabulary token ID sampled from split {self.split!r}")
        return x, y

    def next_batch(self, device):
        import torch

        x, y = self.next_numpy_batch()
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)

    def state_dict(self):
        return {
            "rng": copy.deepcopy(self.rng.bit_generator.state),
            "sequence_len": self.sequence_len,
            "batch_size": self.batch_size,
            "split": self.split,
            "sha256": self.meta["splits"][self.split]["sha256"],
        }

    def load_state_dict(self, state):
        expected = (self.sequence_len, self.batch_size, self.split, self.meta["splits"][self.split]["sha256"])
        actual = tuple(state[k] for k in ("sequence_len", "batch_size", "split", "sha256"))
        if actual != expected:
            raise ValueError("Cannot restore a sampler with different data or batch geometry")
        self.rng.bit_generator.state = copy.deepcopy(state["rng"])
