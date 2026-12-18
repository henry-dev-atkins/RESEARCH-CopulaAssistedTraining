"""Prepare declared datasets and write one verified data manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DATA_ROOT = Path("data")
MANIFEST_FORMAT_VERSION = "cat_prepared_data_v1"
SUPPORTED_DATASETS: tuple[str, ...] = (
    "mnist",
    "fashion_mnist",
    "cifar10",
    "wikitext2",
    "movielens100k",
    "glue",
)
VISION_RAW_FILES: tuple[str, ...] = (
    "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte",
)
MNIST_REQUIRED_RAW_FILES: tuple[str, ...] = (
    *(f"MNIST/raw/{name}" for name in VISION_RAW_FILES),
    "MNIST/provenance.json",
)
FASHION_MNIST_REQUIRED_FILES: tuple[str, ...] = (
    *(f"FashionMNIST/raw/{name}" for name in VISION_RAW_FILES),
    "FashionMNIST/provenance.json",
)
CIFAR10_REQUIRED_FILES: tuple[str, ...] = (
    "cifar-10-batches-py/data_batch_1",
    "cifar-10-batches-py/data_batch_2",
    "cifar-10-batches-py/data_batch_3",
    "cifar-10-batches-py/data_batch_4",
    "cifar-10-batches-py/data_batch_5",
    "cifar-10-batches-py/test_batch",
    "cifar-10-batches-py/batches.meta",
    "CIFAR10/provenance.json",
)
WIKITEXT2_REQUIRED_FILES: tuple[str, ...] = (
    "wikitext2/train.jsonl",
    "wikitext2/validation.jsonl",
    "wikitext2/test.jsonl",
    "wikitext2/dataset_info.json",
)
MOVIELENS100K_REQUIRED_FILES: tuple[str, ...] = (
    "ml-100k/u1.base",
    "ml-100k/u1.test",
    "ml-100k/u.user",
    "ml-100k/u.item",
    "ml-100k/u.genre",
    "ml-100k/u.occupation",
    "movielens100k/provenance.json",
)
GLUE_TASKS: tuple[str, ...] = ("sst2", "mrpc", "cola", "rte")
GLUE_REQUIRED_FILES: tuple[str, ...] = (
    "glue/dataset_info.json",
    "glue/bert-base-uncased-tokenizer.json",
    "glue/bert-base-uncased/config.json",
    "glue/bert-base-uncased/model.safetensors",
    "glue/bert-base-uncased/tokenizer.json",
    "glue/bert-base-uncased/tokenizer_config.json",
    "glue/bert-base-uncased/special_tokens_map.json",
    "glue/bert-base-uncased/vocab.txt",
    *(f"glue/{task}/{split}.jsonl" for task in GLUE_TASKS for split in ("train", "validation")),
    *(f"glue/{task}/{split}.pt" for task in GLUE_TASKS for split in ("train", "validation")),
)
MOVIELENS100K_REPOSITORY = "includeno/movielens-100k"
MOVIELENS100K_REVISION = "4f9df57"
MOVIELENS100K_SOURCE_FILES: tuple[str, ...] = (
    "u1.base",
    "u1.test",
    "u.user",
    "u.item",
    "u.genre",
    "u.occupation",
)
WIKITEXT_DATASET = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKITEXT_SPLIT_COUNTS = {"train": 36_718, "validation": 3_760, "test": 4_358}
GLUE_DATASET = "nyu-mll/glue"
GLUE_REVISION = "cd696e28db6a60fe07ef14fb22f3b8d1b4615671"
GLUE_BERT_CHECKPOINT = "google-bert/bert-base-uncased"
GLUE_BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"


@dataclass(frozen=True)
class PreparedDataset:
    """Describe one verified prepared dataset revision."""

    name: str
    revision: str
    relative_paths: tuple[str, ...]
    sha256: dict[str, str]


@dataclass(frozen=True)
class DatasetManifestSpec:
    """Closed manifest contract for one supported prepared dataset."""

    revision_prefix: str
    relative_paths: tuple[str, ...]


@dataclass(frozen=True)
class DownloadOptions:
    """Shared preparation deadline."""

    jobs: int = 1
    max_minutes: float = 10.0
    deadline_monotonic: float | None = None


class DatasetPreparationError(RuntimeError):
    """Raised when a requested dataset cannot be prepared or verified."""


DATASET_MANIFEST_SPECS: dict[str, DatasetManifestSpec] = {
    "mnist": DatasetManifestSpec("torchvision-mnist-", MNIST_REQUIRED_RAW_FILES),
    "fashion_mnist": DatasetManifestSpec("torchvision-fashion-mnist-", FASHION_MNIST_REQUIRED_FILES),
    "cifar10": DatasetManifestSpec("torchvision-cifar10-", CIFAR10_REQUIRED_FILES),
    "wikitext2": DatasetManifestSpec("huggingface-wikitext2-", WIKITEXT2_REQUIRED_FILES),
    "movielens100k": DatasetManifestSpec("huggingface-includeno-movielens-100k-", MOVIELENS100K_REQUIRED_FILES),
    "glue": DatasetManifestSpec("huggingface-glue-bert-base-uncased-", GLUE_REQUIRED_FILES),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def _hash_relative_paths(root: Path, relative_paths: Sequence[str]) -> dict[str, str]:
    digests: dict[str, str] = {}
    for relative_path in relative_paths:
        path = root / relative_path
        if not path.is_file():
            raise DatasetPreparationError(f"Prepared-data file is missing: {relative_path}.")
        digests[relative_path] = sha256_file(path)
    return digests


def _check_deadline(options: DownloadOptions, context: str) -> None:
    if options.deadline_monotonic is None:
        return
    if time.monotonic() > options.deadline_monotonic:
        raise DatasetPreparationError(
            f"Data preparation exceeded the {options.max_minutes:g} minute deadline before {context}."
        )


def prepare_dataset(
    name: str,
    root: Path,
    options: DownloadOptions | None = None,
) -> PreparedDataset:
    options = options or DownloadOptions()
    _check_deadline(options, name)
    preparers: dict[str, Callable[[Path, DownloadOptions], PreparedDataset]] = {
        "mnist": prepare_mnist,
        "fashion_mnist": prepare_fashion_mnist,
        "cifar10": prepare_cifar10,
        "wikitext2": prepare_wikitext2,
        "movielens100k": prepare_movielens100k,
        "glue": prepare_glue,
    }
    if name not in preparers:
        raise DatasetPreparationError(f"Unsupported dataset preparation request: {name!r}.")
    try:
        return preparers[name](root, options)
    except DatasetPreparationError:
        raise
    except Exception as exc:
        raise DatasetPreparationError(f"{name} preparation failed: {exc}.") from exc


def prepare_mnist(root: Path, options: DownloadOptions | None = None) -> PreparedDataset:
    return _prepare_torchvision_image_dataset(
        root,
        options or DownloadOptions(),
        name="mnist",
        class_name="MNIST",
        expected_train=60_000,
        expected_test=10_000,
        required_paths=MNIST_REQUIRED_RAW_FILES,
    )


def prepare_fashion_mnist(root: Path, options: DownloadOptions | None = None) -> PreparedDataset:
    return _prepare_torchvision_image_dataset(
        root,
        options or DownloadOptions(),
        name="fashion_mnist",
        class_name="FashionMNIST",
        expected_train=60_000,
        expected_test=10_000,
        required_paths=FASHION_MNIST_REQUIRED_FILES,
    )


def prepare_cifar10(root: Path, options: DownloadOptions | None = None) -> PreparedDataset:
    options = options or DownloadOptions()
    try:
        import torchvision
        from torchvision import datasets, transforms
    except ModuleNotFoundError as exc:
        raise DatasetPreparationError("torchvision is required to prepare cifar10.") from exc

    root.mkdir(parents=True, exist_ok=True)
    transform = transforms.ToTensor()
    _check_deadline(options, "cifar10 train download")
    train = datasets.CIFAR10(root=str(root), train=True, transform=transform, download=True)
    _check_deadline(options, "cifar10 test download")
    test = datasets.CIFAR10(root=str(root), train=False, transform=transform, download=True)
    if len(train) != 50_000 or len(test) != 10_000:
        raise DatasetPreparationError(f"cifar10 split length mismatch: train={len(train)} test={len(test)}.")
    _write_vision_provenance(
        root / "CIFAR10/provenance.json",
        dataset="cifar10",
        torchvision_version=torchvision.__version__,
        train=train,
        test=test,
        digest_root=root,
        digest_files=CIFAR10_REQUIRED_FILES[:-1],
    )
    return PreparedDataset(
        name="cifar10",
        revision=f"torchvision-cifar10-{torchvision.__version__}-canonical-{len(train)}-{len(test)}",
        relative_paths=CIFAR10_REQUIRED_FILES,
        sha256=_hash_relative_paths(root, CIFAR10_REQUIRED_FILES),
    )


def _prepare_torchvision_image_dataset(
    root: Path,
    options: DownloadOptions,
    *,
    name: str,
    class_name: str,
    expected_train: int,
    expected_test: int,
    required_paths: tuple[str, ...],
) -> PreparedDataset:
    try:
        import torchvision
        from torchvision import datasets, transforms
    except ModuleNotFoundError as exc:
        raise DatasetPreparationError(f"torchvision is required to prepare {name}.") from exc

    root.mkdir(parents=True, exist_ok=True)
    dataset_class = getattr(datasets, class_name)
    transform = transforms.ToTensor()
    raw_files = [root / path for path in required_paths[:-1]]
    present = [path.exists() or path.is_symlink() for path in raw_files]
    if any(present) and not all(path.is_file() for path in raw_files):
        raise DatasetPreparationError(f"{name} raw files are incomplete; existing files were preserved.")
    if not any(present):
        raw_dir = raw_files[0].parent
        if raw_dir.is_symlink() or (raw_dir.exists() and (not raw_dir.is_dir() or any(raw_dir.iterdir()))):
            raise DatasetPreparationError(f"{name} raw directory is not empty; existing files were preserved.")
    _check_deadline(options, f"{name} train download")
    try:
        train = dataset_class(root=str(root), train=True, transform=transform, download=True)
    except RuntimeError as exc:
        if not any(present) and not all(path.is_file() for path in raw_files):
            raise DatasetPreparationError(f"{name} raw download is incomplete; existing files were preserved.") from exc
        raise
    if not any(present) and not all(path.is_file() for path in raw_files):
        _check_deadline(options, f"{name} raw download")
        train.download()
    if not all(path.is_file() for path in raw_files):
        raise DatasetPreparationError(f"{name} raw download is incomplete; existing files were preserved.")
    _check_deadline(options, f"{name} test download")
    test = dataset_class(root=str(root), train=False, transform=transform, download=True)
    _verify_image_tensors(root, name, required_paths, train, test, expected_train, expected_test)
    _write_vision_provenance(
        root / str(required_paths[-1]),
        dataset=name,
        torchvision_version=torchvision.__version__,
        train=train,
        test=test,
        digest_root=root,
        digest_files=required_paths[:-1],
    )
    return PreparedDataset(
        name=name,
        revision=f"torchvision-{name.replace('_', '-')}-{torchvision.__version__}-canonical-{len(train)}-{len(test)}",
        relative_paths=required_paths,
        sha256=_hash_relative_paths(root, required_paths),
    )


def _verify_image_tensors(root: Path, name: str, paths: Sequence[str], train: Any, test: Any,
                          train_count: int, test_count: int) -> None:
    """Check both loaded CPU image splits against their complete raw IDX files."""
    import torch
    from torchvision.datasets.mnist import read_image_file, read_label_file

    for dataset, split, count, image_path, label_path in (
            (train, "train", train_count, root / paths[0], root / paths[1]),
            (test, "test", test_count, root / paths[2], root / paths[3]),
            ):
        images, labels = getattr(dataset, "data", None), getattr(dataset, "targets", None)
        if (not isinstance(images, torch.Tensor) or images.device.type != "cpu"
                or images.dtype != torch.uint8 or tuple(images.shape) != (count, 28, 28)
                or not images.is_contiguous() or not isinstance(labels, torch.Tensor)
                or labels.device.type != "cpu" or labels.dtype != torch.int64
                or tuple(labels.shape) != (count,) or not labels.is_contiguous()):
            raise DatasetPreparationError(f"{name} {split} loaded tensor metadata is invalid.")
        if int(labels.min().item()) < 0 or int(labels.max().item()) > 9:
            raise DatasetPreparationError(f"{name} {split} loaded labels are invalid.")
        try:
            if image_path.stat().st_size != 16 + count * 28 * 28 or label_path.stat().st_size != 8 + count:
                raise ValueError("invalid IDX file size")
            raw_images = read_image_file(str(image_path))
            raw_labels = read_label_file(str(label_path))
        except (OSError, ValueError, TypeError, AssertionError, RuntimeError) as exc:
            raise DatasetPreparationError(f"{name} {split} raw IDX files are invalid.") from exc
        if (tuple(raw_images.shape) != (count, 28, 28) or tuple(raw_labels.shape) != (count,)
                or not torch.equal(images, raw_images) or not torch.equal(labels, raw_labels)):
            raise DatasetPreparationError(f"{name} {split} loaded tensors differ from raw IDX files.")


def _write_vision_provenance(
    path: Path,
    *,
    dataset: str,
    torchvision_version: str,
    train: Any,
    test: Any,
    digest_root: Path,
    digest_files: Sequence[str],
) -> None:
    downloaded_file_digests = {
        relative_path: sha256_file(digest_root / relative_path)
        for relative_path in sorted(digest_files)
    }
    write_json(
        path,
        {
            "dataset": dataset,
            "torchvision_version": torchvision_version,
            "class_order": list(getattr(train, "classes", ())),
            "downloaded_file_digests": downloaded_file_digests,
            "train_examples": len(train),
            "test_examples": len(test),
        },
    )


def prepare_wikitext2(root: Path, options: DownloadOptions | None = None) -> PreparedDataset:
    options = options or DownloadOptions()
    _set_hf_cache_env(root)
    try:
        import datasets as hf_datasets
        from huggingface_hub import hf_hub_download
        import pyarrow as pa
        import pyarrow.parquet as parquet
    except ModuleNotFoundError as exc:
        raise DatasetPreparationError("datasets is required to prepare WikiText-2.") from exc

    split_counts: dict[str, int] = {}
    parquet_sha256: dict[str, str] = {}
    split_rows: dict[str, list[dict[str, Any]]] = {}
    for split, expected_count in WIKITEXT_SPLIT_COUNTS.items():
        _check_deadline(options, f"wikitext2 {split}")
        path = Path(hf_hub_download(
            repo_id=WIKITEXT_DATASET,
            repo_type="dataset",
            revision=WIKITEXT_REVISION,
            filename=f"{WIKITEXT_CONFIG}/{split}-00000-of-00001.parquet",
            cache_dir=str(root / ".hf_cache" / "hub"),
        ))
        source_bytes = path.read_bytes()
        digest = hashlib.sha256(source_bytes).hexdigest()
        rows = parquet.read_table(pa.BufferReader(source_bytes)).to_pylist()
        if len(rows) != expected_count or any(not isinstance(row.get("text"), str) for row in rows):
            raise DatasetPreparationError(f"WikiText-2 {split} rows do not match the pinned dataset.")
        split_counts[split] = len(rows)
        parquet_sha256[split] = digest
        split_rows[split] = rows
    for split, rows in split_rows.items():
        write_jsonl(root / f"wikitext2/{split}.jsonl", rows)
    write_json(
        root / "wikitext2/dataset_info.json",
        {
            "dataset": WIKITEXT_DATASET,
            "config": WIKITEXT_CONFIG,
            "dataset_revision": WIKITEXT_REVISION,
            "datasets_version": hf_datasets.__version__,
            "split_counts": split_counts,
            "parquet_sha256": parquet_sha256,
        },
    )
    return PreparedDataset(
        name="wikitext2",
        revision=f"huggingface-wikitext2-{WIKITEXT_REVISION}-{hf_datasets.__version__}",
        relative_paths=WIKITEXT2_REQUIRED_FILES,
        sha256=_hash_relative_paths(root, WIKITEXT2_REQUIRED_FILES),
    )


def prepare_movielens100k(root: Path, options: DownloadOptions | None = None) -> PreparedDataset:
    options = options or DownloadOptions()
    root.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
    except ModuleNotFoundError as exc:
        raise DatasetPreparationError("huggingface_hub is required to prepare movielens100k.") from exc

    raw_root = root / "ml-100k"
    raw_root.mkdir(parents=True, exist_ok=True)
    cache_dir = root / ".hf_cache"
    for filename in MOVIELENS100K_SOURCE_FILES:
        _check_deadline(options, f"movielens100k {filename} download")
        try:
            source = Path(hf_hub_download(
                repo_id=MOVIELENS100K_REPOSITORY,
                repo_type="dataset",
                filename=filename,
                revision=MOVIELENS100K_REVISION,
                cache_dir=str(cache_dir),
            ))
        except Exception as exc:
            raise DatasetPreparationError(
                f"MovieLens source file download failed for {filename}."
            ) from exc
        destination = raw_root / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    base_count = _count_lines(root / "ml-100k/u1.base")
    test_count = _count_lines(root / "ml-100k/u1.test")
    if base_count != 80_000 or test_count != 20_000:
        raise DatasetPreparationError(
            f"MovieLens u1 split length mismatch: base={base_count} test={test_count}."
        )
    write_json(
        root / "movielens100k/provenance.json",
        {
            "dataset": "MovieLens-100K",
            "dataset_repository": MOVIELENS100K_REPOSITORY,
            "dataset_revision": MOVIELENS100K_REVISION,
            "protocol": "api-u1-base-u1-test",
            "base_interactions": base_count,
            "test_interactions": test_count,
            "file_sha256": _hash_relative_paths(
                root,
                tuple(f"ml-100k/{filename}" for filename in MOVIELENS100K_SOURCE_FILES),
            ),
        },
    )
    return PreparedDataset(
        name="movielens100k",
        revision=(
            f"huggingface-{MOVIELENS100K_REPOSITORY.replace('/', '-')}-"
            f"{MOVIELENS100K_REVISION}-u1-base-u1-test"
        ),
        relative_paths=MOVIELENS100K_REQUIRED_FILES,
        sha256=_hash_relative_paths(root, MOVIELENS100K_REQUIRED_FILES),
    )


def _count_lines(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def prepare_glue(root: Path, options: DownloadOptions | None = None) -> PreparedDataset:
    options = options or DownloadOptions()
    _set_hf_cache_env(root)
    try:
        import datasets as hf_datasets
        import torch
        import transformers
        from transformers import AutoConfig, AutoModel, AutoTokenizer
    except ModuleNotFoundError as exc:
        raise DatasetPreparationError(
            "datasets, torch, and transformers are required to prepare GLUE."
        ) from exc

    checkpoint_dir = root / "glue/bert-base-uncased"
    cache_dir = root / ".hf_cache"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    _check_deadline(options, "glue BERT config")
    AutoConfig.from_pretrained(
        GLUE_BERT_CHECKPOINT,
        revision=GLUE_BERT_REVISION,
        cache_dir=str(cache_dir),
    ).save_pretrained(checkpoint_dir)
    _check_deadline(options, "glue BERT model")
    AutoModel.from_pretrained(
        GLUE_BERT_CHECKPOINT,
        revision=GLUE_BERT_REVISION,
        cache_dir=str(cache_dir),
    ).save_pretrained(
        checkpoint_dir,
        safe_serialization=True,
    )
    _check_deadline(options, "glue tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(
        GLUE_BERT_CHECKPOINT,
        revision=GLUE_BERT_REVISION,
        cache_dir=str(cache_dir),
    )
    tokenizer.save_pretrained(checkpoint_dir)
    special_tokens_path = checkpoint_dir / "special_tokens_map.json"
    if not special_tokens_path.is_file():
        write_json(special_tokens_path, dict(getattr(tokenizer, "special_tokens_map", {})))
    vocab_path = checkpoint_dir / "vocab.txt"
    if not vocab_path.is_file():
        vocab = tokenizer.get_vocab()
        ordered_tokens = sorted(vocab, key=lambda token: int(vocab[token]))
        vocab_path.write_text("\n".join(ordered_tokens) + "\n", encoding="utf-8")

    split_counts: dict[str, dict[str, int]] = {}
    for task in GLUE_TASKS:
        split_counts[task] = {}
        for split in ("train", "validation"):
            _check_deadline(options, f"glue {task} {split}")
            dataset = hf_datasets.load_dataset(
                GLUE_DATASET,
                data_dir=task,
                cache_dir=str(cache_dir),
                split=split,
                revision=GLUE_REVISION,
            )
            rows = [_tokenized_glue_row(task, dict(row), tokenizer) for row in dataset]
            split_counts[task][split] = len(rows)
            write_jsonl(root / f"glue/{task}/{split}.jsonl", rows)
            _write_glue_tensor_cache(root / f"glue/{task}/{split}.pt", rows, torch)
    write_json(
        root / "glue/bert-base-uncased-tokenizer.json",
        {
            "tokenizer": GLUE_BERT_CHECKPOINT,
            "checkpoint": GLUE_BERT_CHECKPOINT,
            "checkpoint_revision": GLUE_BERT_REVISION,
            "transformers_version": transformers.__version__,
            "tokenizer_class": tokenizer.__class__.__name__,
            "vocab_size": int(tokenizer.vocab_size),
            "model_max_length": int(tokenizer.model_max_length),
        },
    )
    write_json(
        root / "glue/dataset_info.json",
        {
            "dataset": GLUE_DATASET,
            "dataset_revision": GLUE_REVISION,
            "tasks": list(GLUE_TASKS),
            "datasets_version": hf_datasets.__version__,
            "split_counts": split_counts,
        },
    )
    return PreparedDataset(
        name="glue",
        revision=(
            f"huggingface-glue-bert-base-uncased-{GLUE_REVISION}-"
            f"{GLUE_BERT_REVISION}-{hf_datasets.__version__}-{transformers.__version__}"
        ),
        relative_paths=GLUE_REQUIRED_FILES,
        sha256=_hash_relative_paths(root, GLUE_REQUIRED_FILES),
    )


def _tokenized_glue_row(task: str, row: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    """Tokenise one labelled GLUE row without substituting tokenizer outputs."""

    for field, maximum in (("idx", 2**63 - 1), ("label", 1)):
        value = row.get(field)
        if type(value) is not int or value < 0 or value > maximum:
            raise DatasetPreparationError(f"Invalid GLUE {task} source {field}: {value!r}.")
    if task in {"mrpc", "rte"}:
        encoded = tokenizer(
            row["sentence1"],
            row["sentence2"],
            truncation=True,
            padding="max_length",
            max_length=128,
        )
    elif task in {"sst2", "cola"}:
        encoded = tokenizer(
            row["sentence"],
            truncation=True,
            padding="max_length",
            max_length=128,
        )
    else:
        raise DatasetPreparationError(f"Unsupported GLUE task: {task}.")
    if not isinstance(encoded, Mapping):
        raise DatasetPreparationError(f"GLUE {task} tokenizer output must be a mapping.")
    for field, maximum in (("input_ids", 30_521), ("attention_mask", 1), ("token_type_ids", 1)):
        values = encoded.get(field)
        if (not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or len(values) != 128
                or any(type(value) is not int or value < 0 or value > maximum for value in values)):
            raise DatasetPreparationError(f"GLUE {task} tokenizer produced invalid {field} for row {row['idx']}.")
    return {
        "idx": row["idx"],
        "label": row["label"],
        "input_ids": list(encoded["input_ids"]),
        "token_type_ids": list(encoded["token_type_ids"]),
        "attention_mask": list(encoded["attention_mask"]),
    }


def _set_hf_cache_env(root: Path) -> None:
    cache_root = root / ".hf_cache"
    os.environ["HF_HOME"] = str(cache_root)
    os.environ["HF_HUB_CACHE"] = str(cache_root / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(cache_root / "datasets")
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


def _write_glue_tensor_cache(path: Path, rows: Sequence[Mapping[str, Any]], torch_module: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch_module.save(
        {
            "input_ids": torch_module.tensor([row["input_ids"] for row in rows], dtype=torch_module.int64),
            "token_type_ids": torch_module.tensor(
                [row["token_type_ids"] for row in rows],
                dtype=torch_module.int64,
            ),
            "attention_mask": torch_module.tensor(
                [row["attention_mask"] for row in rows],
                dtype=torch_module.int64,
            ),
            "labels": torch_module.tensor([row["label"] for row in rows], dtype=torch_module.int64),
            "example_ids": torch_module.tensor([row["idx"] for row in rows], dtype=torch_module.int64),
        },
        path,
    )


def verify_manifest_payload(payload: Mapping[str, Any], root: Path) -> tuple[PreparedDataset, ...]:
    if payload.get("format_version") != MANIFEST_FORMAT_VERSION:
        raise DatasetPreparationError("Prepared-data manifest format_version is invalid.")
    entries = payload.get("datasets")
    if not isinstance(entries, list):
        raise DatasetPreparationError("Prepared-data manifest datasets must be a list.")

    seen_names: set[str] = set()
    prepared: list[PreparedDataset] = []
    for raw_entry in entries:
        if not isinstance(raw_entry, Mapping):
            raise DatasetPreparationError("Prepared-data manifest entry must be an object.")
        entry = _verify_manifest_entry(raw_entry, root)
        if entry.name in seen_names:
            raise DatasetPreparationError(f"Duplicate prepared dataset in manifest: {entry.name}.")
        seen_names.add(entry.name)
        prepared.append(entry)
    return tuple(prepared)


def _verify_manifest_entry(raw_entry: Mapping[str, Any], root: Path) -> PreparedDataset:
    name = raw_entry.get("name")
    revision = raw_entry.get("revision")
    relative_paths = raw_entry.get("relative_paths")
    sha256 = raw_entry.get("sha256")
    if not isinstance(name, str) or name not in DATASET_MANIFEST_SPECS:
        raise DatasetPreparationError(f"Unsupported prepared dataset in manifest: {name!r}.")
    spec = DATASET_MANIFEST_SPECS[name]
    if not isinstance(revision, str) or not revision.startswith(spec.revision_prefix):
        raise DatasetPreparationError(f"{name} manifest revision is invalid.")
    if not isinstance(relative_paths, list | tuple) or tuple(relative_paths) != spec.relative_paths:
        raise DatasetPreparationError(f"{name} manifest relative_paths do not match required files.")
    if not isinstance(sha256, Mapping) or set(sha256) != set(spec.relative_paths):
        raise DatasetPreparationError(f"{name} manifest sha256 keys do not match required files.")
    digest_by_path: dict[str, str] = {}
    for relative_path in spec.relative_paths:
        path = Path(relative_path)
        if path.is_absolute() or ".." in path.parts:
            raise DatasetPreparationError(f"Unsafe prepared-data relative path: {relative_path}.")
        full_path = root / relative_path
        if not full_path.is_file():
            raise DatasetPreparationError(f"Prepared-data file is missing: {relative_path}.")
        actual_digest = sha256_file(full_path)
        expected_digest = sha256[relative_path]
        if not isinstance(expected_digest, str) or actual_digest != expected_digest:
            raise DatasetPreparationError(f"Prepared-data SHA-256 mismatch: {relative_path}.")
        digest_by_path[relative_path] = actual_digest
    return PreparedDataset(
        name=name,
        revision=revision,
        relative_paths=tuple(relative_paths),
        sha256=digest_by_path,
    )


def read_manifest(path: Path) -> tuple[PreparedDataset, ...]:
    try:
        path.lstat()
    except FileNotFoundError:
        return ()
    except OSError as exc:
        raise DatasetPreparationError(f"Prepared-data manifest cannot be inspected: {path}.") from exc
    try:
        mode = path.stat().st_mode
    except OSError as exc:
        raise DatasetPreparationError(f"Prepared-data manifest cannot be inspected: {path}.") from exc
    if not stat.S_ISREG(mode):
        raise DatasetPreparationError(f"Prepared-data manifest is not a regular file: {path}.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetPreparationError(f"Prepared-data manifest is unreadable: {path}.") from exc
    if not isinstance(payload, Mapping):
        raise DatasetPreparationError("Prepared-data manifest must be an object.")
    return verify_manifest_payload(payload, path.parent)


def _reuse_metadata(root: Path, relative: str) -> Mapping[str, Any]:
    """Read a verified JSON metadata object for reuse."""
    try:
        payload = json.loads((root / relative).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetPreparationError(f"Prepared-data metadata is unreadable: {relative}.") from exc
    if not isinstance(payload, Mapping):
        raise DatasetPreparationError(f"Prepared-data metadata must be an object: {relative}.")
    return payload


def _verify_reusable(entry: PreparedDataset, root: Path) -> None:
    """Check the consumer metadata and retained inputs before reuse."""
    name = entry.name
    if name in {"mnist", "fashion_mnist", "cifar10"}:
        info = _reuse_metadata(root, entry.relative_paths[-1])
        version = info.get("torchvision_version")
        raw_hashes = {path: entry.sha256[path] for path in entry.relative_paths[:-1]}
        if (info.get("dataset") != name or not isinstance(version, str) or not version
                or info.get("downloaded_file_digests") != raw_hashes):
            raise DatasetPreparationError(f"{name} prepared-data provenance is invalid.")
        if name in {"mnist", "fashion_mnist"}:
            from torchvision import datasets, transforms

            dataset_class = datasets.MNIST if name == "mnist" else datasets.FashionMNIST
            try:
                train = dataset_class(root=str(root), train=True, transform=transforms.ToTensor(), download=False)
                test = dataset_class(root=str(root), train=False, transform=transforms.ToTensor(), download=False)
                _verify_image_tensors(root, name, entry.relative_paths, train, test, 60_000, 10_000)
            except DatasetPreparationError:
                raise
            except (OSError, ValueError, TypeError, AssertionError, RuntimeError) as exc:
                raise DatasetPreparationError(f"{name} prepared data cannot be loaded.") from exc
    elif name == "wikitext2":
        prefix = f"huggingface-wikitext2-{WIKITEXT_REVISION}-"
        info = _reuse_metadata(root, "wikitext2/dataset_info.json")
        hashes = info.get("parquet_sha256")
        if (not entry.revision.startswith(prefix) or not entry.revision[len(prefix):]
                or info.get("dataset") != WIKITEXT_DATASET or info.get("config") != WIKITEXT_CONFIG
                or info.get("dataset_revision") != WIKITEXT_REVISION
                or info.get("split_counts") != WIKITEXT_SPLIT_COUNTS
                or not isinstance(hashes, Mapping) or set(hashes) != set(WIKITEXT_SPLIT_COUNTS)
                or any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
                       for value in hashes.values())):
            raise DatasetPreparationError("WikiText-2 prepared-data metadata or revision is invalid.")
    elif name == "glue":
        prefix = f"huggingface-glue-bert-base-uncased-{GLUE_REVISION}-{GLUE_BERT_REVISION}-"
        versions = entry.revision[len(prefix):].split("-", 1) if entry.revision.startswith(prefix) else []
        info = _reuse_metadata(root, "glue/dataset_info.json")
        tokenizer = _reuse_metadata(root, "glue/bert-base-uncased-tokenizer.json")
        counts = info.get("split_counts")
        tasks = info.get("tasks")
        expected = {"tokenizer": GLUE_BERT_CHECKPOINT, "checkpoint": GLUE_BERT_CHECKPOINT,
                    "checkpoint_revision": GLUE_BERT_REVISION, "vocab_size": 30522}
        if (len(versions) != 2 or not all(versions)
                or info.get("dataset") != GLUE_DATASET or info.get("dataset_revision") != GLUE_REVISION
                or not isinstance(tasks, list) or any(task not in tasks for task in GLUE_TASKS)
                or not isinstance(counts, Mapping)
                or any(not isinstance(counts.get(task), Mapping)
                       or any(type(counts[task].get(split)) is not int or counts[task][split] <= 0
                              for split in ("train", "validation")) for task in GLUE_TASKS)
                or any(type(tokenizer.get(key)) is not type(value) or tokenizer[key] != value
                       for key, value in expected.items())):
            raise DatasetPreparationError("GLUE prepared-data metadata or revision is invalid.")
    elif name == "movielens100k":
        info = _reuse_metadata(root, "movielens100k/provenance.json")
        expected = {"dataset": "MovieLens-100K", "dataset_repository": MOVIELENS100K_REPOSITORY,
                    "dataset_revision": MOVIELENS100K_REVISION, "protocol": "api-u1-base-u1-test",
                    "base_interactions": 80000, "test_interactions": 20000}
        file_hashes = info.get("file_sha256")
        expected_files = {f"ml-100k/{filename}" for filename in MOVIELENS100K_SOURCE_FILES}
        if (any(type(info.get(key)) is not type(value) or info[key] != value for key, value in expected.items())
                or not isinstance(file_hashes, Mapping) or set(file_hashes) != expected_files
                or any(file_hashes[path] != entry.sha256[path] for path in expected_files)):
            raise DatasetPreparationError("MovieLens provenance is invalid.")
        for relative_path in expected_files:
            path = root / relative_path
            if not path.is_file() or sha256_file(path) != file_hashes[relative_path]:
                raise DatasetPreparationError(f"MovieLens file digest mismatch: {relative_path}.")


def write_manifest(entries: Sequence[PreparedDataset], destination: Path) -> None:
    ordered_entries = sorted(entries, key=lambda entry: SUPPORTED_DATASETS.index(entry.name))
    payload = {
        "format_version": MANIFEST_FORMAT_VERSION,
        "datasets": [asdict(entry) for entry in ordered_entries],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    verify_manifest_payload(payload, destination.parent)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=(*SUPPORTED_DATASETS, "all"))
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--max-minutes", type=float, default=10.0)
    return parser


def _requested_datasets(raw_names: Sequence[str]) -> tuple[str, ...]:
    if "all" in raw_names:
        return SUPPORTED_DATASETS
    names: list[str] = []
    for name in raw_names:
        if name not in names:
            names.append(name)
    return tuple(names)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.jobs < 1:
        raise DatasetPreparationError("--jobs must be at least 1.")
    if args.max_minutes <= 0:
        raise DatasetPreparationError("--max-minutes must be positive.")

    options = DownloadOptions(
        jobs=args.jobs,
        max_minutes=float(args.max_minutes),
        deadline_monotonic=time.monotonic() + float(args.max_minutes) * 60.0,
    )
    requested = _requested_datasets(args.datasets)
    existing = {entry.name: entry for entry in read_manifest(args.root / "manifest.json")}
    for name in requested:
        if name in existing:
            _verify_reusable(existing[name], args.root)
    missing = [name for name in requested if name not in existing]
    if not missing:
        return 0
    prepared = dict(existing)
    for name in missing:
        _check_deadline(options, name)
        prepared[name] = prepare_dataset(name, args.root, options)
    _check_deadline(options, "manifest write")
    write_manifest(tuple(prepared.values()), args.root / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
