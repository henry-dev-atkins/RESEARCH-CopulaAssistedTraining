from scripts import qualify_gpu
from experiments.nsys_qualification import _transfer_class


def test_nsys_route_rejects_absolute_result_root() -> None:
    try:
        qualify_gpu._validate_nsys_output_root("C:/outside", message="escape")
    except qualify_gpu.GPUEnvironmentError:
        return
    raise AssertionError("absolute result path was accepted")


def test_nsys_2026_socmetrics_is_telemetry_not_data_transfer() -> None:
    assert _transfer_class("SocMetrics") == "telemetry"
