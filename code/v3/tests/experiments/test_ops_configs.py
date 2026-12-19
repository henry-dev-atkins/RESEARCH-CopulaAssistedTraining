from pathlib import Path


def test_archived_operational_inputs_are_not_active() -> None:
    root = Path("GPU_env")
    assert not (root / "env.toml").exists()
    assert not (root / "nsys" / "qualify.toml").exists()
