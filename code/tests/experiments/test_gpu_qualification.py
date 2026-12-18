from scripts import qualify_gpu


def test_direct_nsys_parser_contract() -> None:
    args = qualify_gpu.build_parser().parse_args([
        "--nsys-source-config", "configs/test-suite/linear_mnist/baseline_torch/experiment.toml",
        "--result-dir", "GPU_env/nsys/qualification_artifacts/WS-023",
        "--nsys-executable", "nsys",
    ])
    assert args.nsys_source_config.endswith("experiment.toml")
    assert args.result_dir.endswith("WS-023")


def test_direct_nsys_output_containment() -> None:
    try:
        qualify_gpu._validate_nsys_output_root("../outside", message="escape")
    except qualify_gpu.GPUEnvironmentError:
        return
    raise AssertionError("path escape was accepted")
