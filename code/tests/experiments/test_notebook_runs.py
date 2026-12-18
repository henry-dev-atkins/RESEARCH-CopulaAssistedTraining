"""Tests for explicit notebook configuration failure handling."""

from __future__ import annotations

import pytest

from experiments.notebook_runs import raise_notebook_failures, run_explicit_configs


def test_run_explicit_configs_continues_after_one_failure() -> None:
    """A failed config does not prevent later literal configs from running."""

    seen: list[str] = []

    def run_one(config_path: str) -> str:
        seen.append(config_path)
        if config_path == "bad.toml":
            raise RuntimeError("estimator error 36")
        return f"result:{config_path}"

    results, failures = run_explicit_configs(("bad.toml", "good.toml"), run_one)

    assert seen == ["bad.toml", "good.toml"]
    assert results == {"good.toml": "result:good.toml"}
    assert failures == {"bad.toml": "RuntimeError: estimator error 36"}


def test_raise_notebook_failures_reports_all_paths() -> None:
    """Aggregate failure reporting names every failed literal config."""

    with pytest.raises(RuntimeError, match=r"2 notebook configuration\(s\) failed") as caught:
        raise_notebook_failures({"one.toml": "first", "two.toml": "second"})

    assert "one.toml: first" in str(caught.value)
    assert "two.toml: second" in str(caught.value)


def test_raise_notebook_failures_accepts_empty_failures() -> None:
    """Successful explicit runs do not raise an aggregate error."""

    raise_notebook_failures({})


def test_raise_notebook_failures_preserves_type_errors() -> None:
    """Malformed structured evidence retains its TypeError classification."""

    with pytest.raises(TypeError, match="malformed provenance"):
        raise_notebook_failures({"config.toml": "TypeError: malformed provenance"})


def test_raise_notebook_failures_preserves_key_errors() -> None:
    """Missing structured provenance keys retain their KeyError classification."""

    with pytest.raises(KeyError, match="resolved_toml_sha256"):
        raise_notebook_failures({"config.toml": "KeyError: 'resolved_toml_sha256'"})
