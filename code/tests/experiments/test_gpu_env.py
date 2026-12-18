from pathlib import Path

from scripts import prep_env


def test_prepare_parser_supports_check_and_private_continuation() -> None:
    parser = prep_env.build_parser()
    assert parser.parse_args(["--check"]).check
    assert parser.parse_args(["--_continue"])._continue


def test_prepare_parser_rejects_obsolete_positional_config() -> None:
    parser = prep_env.build_parser()
    try:
        parser.parse_args(["GPU_env/env.toml"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("obsolete positional configuration must be rejected")


def test_preparation_report_path_is_repository_local() -> None:
    assert prep_env.PREPARATION_REPORT == Path(prep_env.REPO_ROOT) / "outputs" / "preparation.json"
