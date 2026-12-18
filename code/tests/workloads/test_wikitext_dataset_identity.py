"""Host checks for the prepared WikiText source identity."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from cat.common import CATConfigurationError
from experiments.workloads.wikitext2 import _verify_prepared_wikitext
from scripts import prep_data


def test_wikitext_same_mtime_parquet_replacement_uses_new_bytes(monkeypatch):
    import huggingface_hub
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(tempfile.mkdtemp(prefix="w", dir="temp"))
    sources = root / "source"
    sources.mkdir()
    for split, count in prep_data.WIKITEXT_SPLIT_COUNTS.items():
        pq.write_table(pa.table({"text": [f"{split} original"] * count}), sources / f"{split}.parquet")

    def download(**kwargs):
        return str(sources / (Path(kwargs["filename"]).name.split("-", 1)[0] + ".parquet"))

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    prep_data.prepare_wikitext2(root)
    info_path = root / "wikitext2/dataset_info.json"
    old_digest = json.loads(info_path.read_text(encoding="utf-8"))["parquet_sha256"]["train"]
    train = sources / "train.parquet"
    stamp = train.stat().st_mtime_ns
    pq.write_table(pa.table({"text": ["train replaced"] * prep_data.WIKITEXT_SPLIT_COUNTS["train"]}), train)
    os.utime(train, ns=(stamp, stamp))
    new_digest = hashlib.sha256(train.read_bytes()).hexdigest()
    assert train.stat().st_mtime_ns == stamp and new_digest != old_digest
    prep_data.prepare_wikitext2(root)
    info = json.loads(info_path.read_text(encoding="utf-8"))
    first_row = json.loads((root / "wikitext2/train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert info["parquet_sha256"]["train"] == new_digest
    assert first_row["text"] == "train replaced"


def _prepared(root, identity):
    directory = root / "wikitext2"
    directory.mkdir()
    for split in ("train", "validation", "test"):
        (directory / f"{split}.jsonl").write_text('{"text":"sample"}\n', encoding="utf-8")
    info = {
        "dataset": prep_data.WIKITEXT_DATASET,
        "config": prep_data.WIKITEXT_CONFIG,
        "dataset_revision": prep_data.WIKITEXT_REVISION,
        "split_counts": {"train": 36718, "validation": 3760, "test": 4358},
    }
    if identity is not None:
        info["parquet_sha256"] = identity
    (directory / "dataset_info.json").write_text(json.dumps(info), encoding="utf-8")
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
              for name in prep_data.WIKITEXT2_REQUIRED_FILES}
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"format_version": "cat_prepared_data_v1", "datasets": [
        {"name": "wikitext2", "sha256": hashes}
    ]}), encoding="utf-8")
    return manifest


@pytest.mark.parametrize("identity", [None, {}, {"train": "a" * 64},
                                  {"train": "a" * 64, "validation": "g" * 64, "test": "b" * 64},
                                  {"train": "a" * 64, "validation": "A" * 64, "test": "b" * 64}])
def test_missing_or_invalid_source_identity_is_rejected(tmp_path, identity):
    manifest = _prepared(tmp_path, identity)
    with pytest.raises(CATConfigurationError, match="[Pp]arquet"):
        _verify_prepared_wikitext(tmp_path, manifest)


def test_valid_source_identity_and_manifest_are_accepted(tmp_path):
    manifest = _prepared(tmp_path, {split: "a" * 64 for split in ("train", "validation", "test")})
    _verify_prepared_wikitext(tmp_path, manifest)
    (tmp_path / "wikitext2/train.jsonl").write_text("changed", encoding="utf-8")
    with pytest.raises(CATConfigurationError, match="SHA-256"):
        _verify_prepared_wikitext(tmp_path, manifest)


@pytest.mark.parametrize("failure", ["invalid", "count", "missing", "text"])
def test_preparation_rejects_invalid_missing_or_wrong_sized_source(tmp_path, monkeypatch, failure):
    import huggingface_hub
    import pyarrow as pa
    import pyarrow.parquet as pq

    def download(**kwargs):
        path = tmp_path / kwargs["filename"]
        if failure == "missing":
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if failure == "invalid":
            path.write_bytes(b"invalid")
        else:
            split = path.name.split("-", 1)[0]
            count = prep_data.WIKITEXT_SPLIT_COUNTS[split] - (failure == "count")
            pq.write_table(pa.table({"text": [None if failure == "text" else "row"] * count}), path)
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    with pytest.raises((prep_data.DatasetPreparationError, FileNotFoundError, pa.ArrowInvalid)):
        prep_data.prepare_wikitext2(tmp_path, SimpleNamespace(deadline_monotonic=None))
