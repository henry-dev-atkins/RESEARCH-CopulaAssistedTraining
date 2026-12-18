#!/usr/bin/env python3
"""Prepare immutable, checksummed train/validation/test token streams.

Examples:
  python -m scripts.prepare_data --source demo --output data/demo
  python -m scripts.prepare_data --source wikitext2 --tokenizer gpt2 --output data/wikitext2
  python -m scripts.prepare_data --source files --tokenizer gpt2 --output data/corpus \
      --train-file train.txt --val-file validation.txt --test-file test.txt
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import random
import sys
import tempfile

# Also allow the explicit file invocation advertised by many terminal examples.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanochat.data import file_sha256, make_tokenizer, verify_dataset, write_token_split


def text_documents(path):
    """Each nonblank UTF-8 line is a document; retain its original newline."""
    with Path(path).open(encoding="utf-8") as handle:
        yield from handle


def dataset_documents(rows):
    """Bind one dataset split before lazy iteration starts."""
    for row in rows:
        yield row["text"]


def demo_documents(split, count, seed):
    """A disjoint, deterministic synthetic corpus, only for exercising the code."""
    rng = random.Random(seed)
    objects = ("book", "lamp", "stone", "boat", "flower", "key", "cup", "clock")
    colors = ("red", "blue", "green", "gold", "white", "black")
    places = ("garden", "harbor", "library", "forest", "market", "school")
    for index in range(count):
        obj, color, place = rng.choice(objects), rng.choice(colors), rng.choice(places)
        number = rng.randrange(2, 100)
        yield (
            f"Record {split}-{index:06d}. In the {place}, a {color} {obj} was found. "
            f"There were {number} items in the box and {number + 1} items after one was added. "
            f"Question: What color was the {obj}? Answer: {color}. "
            f"Question: Where was the {obj}? Answer: the {place}.\n"
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=("demo", "wikitext2", "files"), default="demo")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", choices=("byte", "gpt2"), default="byte")
    parser.add_argument("--train-file", type=Path)
    parser.add_argument("--val-file", type=Path)
    parser.add_argument("--test-file", type=Path)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--demo-train-docs", type=int, default=4000)
    parser.add_argument("--demo-eval-docs", type=int, default=400)
    parser.add_argument("--dataset-revision", default=None, help="Optional Hugging Face dataset git revision")
    parser.add_argument("--force", action="store_true", help="Replace token files in an existing prepared output directory")
    parser.add_argument("--verify", action="store_true", help="Verify existing --output checksums and exit")
    return parser.parse_args(argv)


def prepare(args):
    output = args.output.resolve()
    if args.verify:
        meta = verify_dataset(output)
        print(f"Verified {output}: " + ", ".join(f"{s}={m['num_tokens']:,}" for s, m in meta["splits"].items()))
        return meta
    if output.exists() and not output.is_dir():
        raise ValueError(f"Output path must be a directory: {output}")
    if output.exists() and any(output.iterdir()) and not args.force:
        raise ValueError(f"Output directory is not empty: {output}; use a new path or --force")
    tokenizer = make_tokenizer(args.tokenizer)
    source_metadata = {"name": args.source}
    if args.source == "demo":
        if args.demo_train_docs < 1 or args.demo_eval_docs < 1:
            raise ValueError("Demo document counts must be positive")
        source_metadata.update({"seed": args.seed, "scientific_benchmark": False,
                                "description": "Synthetic smoke-test corpus; not evidence of language-model quality"})
        streams = {
            "train": demo_documents("train", args.demo_train_docs, args.seed),
            "val": demo_documents("val", args.demo_eval_docs, args.seed + 1),
            "test": demo_documents("test", args.demo_eval_docs, args.seed + 2),
        }
    elif args.source == "files":
        paths = {"train": args.train_file, "val": args.val_file, "test": args.test_file}
        if any(p is None for p in paths.values()):
            raise ValueError("--source files requires --train-file, --val-file, and --test-file")
        if len({p.resolve() for p in paths.values()}) != 3:
            raise ValueError("Train, validation and test must be distinct files")
        destinations = [output / name for name in ("train.bin", "val.bin", "test.bin", "meta.json")]
        for source in paths.values():
            if not source.is_file():
                raise ValueError(f"Source path must be a file: {source}")
            if any(source.resolve() == target.resolve()
                   or (target.exists() and source.samefile(target)) for target in destinations):
                raise ValueError(f"Output would overwrite source file: {source}; use a different --output")
        files = {split: {"filename": p.name, "sha256": file_sha256(p)} for split, p in paths.items()}
        if len({f["sha256"] for f in files.values()}) != 3:
            raise ValueError("Train, validation and test sources must not have identical contents")
        source_metadata.update({"files": files, "document_unit": "nonblank UTF-8 line",
                                "split_policy": "User-supplied splits; no automatic random splitting"})
        streams = {split: text_documents(p) for split, p in paths.items()}
    else:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError("WikiText-2 preparation requires: pip install datasets tiktoken") from exc
        dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", revision=args.dataset_revision)
        mapping = {"train": "train", "val": "validation", "test": "test"}
        source_metadata.update({
            "dataset_id": "Salesforce/wikitext", "dataset_config": "wikitext-2-raw-v1",
            "revision_requested": args.dataset_revision,
            "datasets_version": importlib.metadata.version("datasets"),
            "fingerprints": {s: dataset[n]._fingerprint for s, n in mapping.items()},
            "split_policy": "Official train/validation/test splits; no resplitting",
            "document_unit": "nonblank dataset text row",
        })
        streams = {s: dataset_documents(dataset[n]) for s, n in mapping.items()}
    tokenizer_meta = {"name": tokenizer.name, "eos_id": tokenizer.eos_id,
                      "append_eos_per_document": True}
    if args.tokenizer == "gpt2":
        tokenizer_meta["tiktoken_version"] = importlib.metadata.version("tiktoken")
        tokenizer_meta["encoding_name"] = "gpt2"
    meta = {
        "format_version": 1, "dtype": "<u2" if tokenizer.vocab_size <= 65536 else "<u4",
        "vocab_size": tokenizer.vocab_size, "tokenizer": tokenizer_meta,
        "source": source_metadata, "splits": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-prepare-", dir=output.parent) as temp:
        staging = Path(temp)
        for split, documents in streams.items():
            meta["splits"][split] = write_token_split(staging / f"{split}.bin", documents, tokenizer)
            print(f"{split}: {meta['splits'][split]['num_tokens']:,} tokens, "
                  f"{meta['splits'][split]['num_documents']:,} documents")
        (staging / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # Verify before publishing metadata; failed preparation preserves prior files.
        verify_dataset(staging)
        output.mkdir(parents=True, exist_ok=True)
        for filename in ("train.bin", "val.bin", "test.bin", "meta.json"):
            if (output / filename).is_dir():
                raise ValueError(f"Prepared file destination is a directory: {output / filename}")
        for filename in ("train.bin", "val.bin", "test.bin", "meta.json"):
            (staging / filename).replace(output / filename)
    print(f"Prepared {output}")
    if args.source == "demo":
        print("Synthetic smoke data only: use real held-out data for research conclusions.")
    return meta


def main(argv=None):
    args = parse_args(argv)
    try:
        prepare(args)
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
