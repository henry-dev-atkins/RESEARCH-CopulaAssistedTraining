distributed_emulator_suite = [
  {
    "optimizer_type": "CatOptimiser",
    "parameters": {
      "learning_rate": 0.01,
      "a_t_pct": 0.05,
      "T0_input": 100,
      "r_max": 1
    },
    "epochs": 20,
    "dataset": "CIFAR10",
    "model_architecture": "SmallCNN",
    "repeat_id": 1,
    "emulator": {
      "mode": "distributed",
      "num_virtual_workers": 4,
      "zero_stage": 3,
      "bandwidth_bytes_per_s": 8000000000,
      "latency_s": 0.0002,
      "overlap_compute_pct": 0.5,
      "staleness_K": 5
    }
  },
  {
    "optimizer_type": "CatOptimiser",
    "parameters": {
      "learning_rate": 0.01,
      "a_t_pct": 0.10,
      "T0_input": 250,
      "r_max": 2
    },
    "epochs": 20,
    "dataset": "CIFAR10",
    "model_architecture": "SmallCNN",
    "repeat_id": 2,
    "emulator": {
      "mode": "distributed",
      "num_virtual_workers": 8,
      "zero_stage": 2,
      "bandwidth_bytes_per_s": 20000000000,
      "latency_s": 0.00005,
      "overlap_compute_pct": 0.0,
      "staleness_K": 1
    }
  }
]