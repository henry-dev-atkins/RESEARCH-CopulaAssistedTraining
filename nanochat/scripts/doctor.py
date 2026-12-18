"""Check the local installation without installing or downloading anything."""
import importlib.util
import json
import platform
import sys


def main():
    report = {"python": platform.python_version(), "torch_installed": importlib.util.find_spec("torch") is not None,
              "numpy_installed": importlib.util.find_spec("numpy") is not None,
              "pytest_installed": importlib.util.find_spec("pytest") is not None}
    if report["torch_installed"]:
        import torch
        report.update(torch=torch.__version__, cuda_available=torch.cuda.is_available(), cuda=torch.version.cuda)
        if torch.cuda.is_available():
            report.update(device=torch.cuda.get_device_name(), memory_gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
                          bfloat16=torch.cuda.is_bf16_supported())
    print(json.dumps(report, indent=2))
    return 0 if report["torch_installed"] and report["numpy_installed"] else 1


if __name__ == "__main__":
    sys.exit(main())
