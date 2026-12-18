"""CPU checks for the literal full-BERT GLUE paper inventory."""

import ast
from collections import Counter
import json
from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[2]
TASKS = ("cola", "mrpc", "rte", "sst2")
CONDITIONS = (
    "baseline_torch",
    "dense_conditional_adam",
    "cat_all_active_lre_random_gradient_tensor",
    "cat_ar0p1_lre_max_var_gradient_tensor",
    "cat_ar0p1_lre_random_gradient_tensor",
    "cat_ar0p1_zero_random_gradient_tensor",
)


def _config(path: Path) -> dict:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _notebook_lists() -> dict[str, list[str]]:
    notebook = json.loads((ROOT / "notebooks/use_cases/bert_glue_full.ipynb").read_text(encoding="utf-8"))
    result = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in {"TOMLS", "EXECUTION_TOMLS"}:
                    assert name not in result
                    result[name] = ast.literal_eval(node.value)
    return result


def test_full_inventory_is_closed_and_unique() -> None:
    root = ROOT / "configs/paper-suite/bert_glue_full"
    paths = set(root.rglob("experiment.toml"))
    expected = {
        root / f"{task}_{condition}" / f"seed{seed}" / "experiment.toml"
        for task in TASKS for condition in CONDITIONS for seed in range(3)
    }
    assert len(paths) == 72
    assert paths == expected
    identities = []
    for path in sorted(paths):
        config = _config(path)
        config["experiment"].pop("name")
        identities.append(json.dumps(config, sort_keys=True))
    assert len(set(identities)) == len(identities)
    relative = [path.relative_to(ROOT).as_posix() for path in paths]
    lists = _notebook_lists()
    assert set(lists) == {"TOMLS", "EXECUTION_TOMLS"}
    for entries in lists.values():
        assert Counter(entries) == Counter(relative)
    assert len(list((ROOT / "configs/paper-suite/bert_glue_houlsby_peft").rglob("experiment.toml"))) == 288


def test_matched_zero_and_lre_schedule_inputs() -> None:
    root = ROOT / "configs/paper-suite/bert_glue_full"
    for task in TASKS:
        for seed in range(3):
            configs = [
                _config(root / f"{task}_cat_ar0p1_{estimator}_random_gradient_tensor" / f"seed{seed}" / "experiment.toml")
                for estimator in ("zero", "lre")
            ]
            zero, lre = configs
            assert zero["CAT"]["selector"] == lre["CAT"]["selector"]
            assert zero["CAT"]["selector"]["name"] == "random_sparse_architectural"
            for key in ("active_ratio", "warmup_steps", "closure", "compute_level"):
                assert zero["CAT"][key] == lre["CAT"][key]
            for key in ("data", "optimizer", "training", "protocol"):
                assert zero[key] == lre[key]
            assert zero["experiment"]["seed"] == lre["experiment"]["seed"] == seed
