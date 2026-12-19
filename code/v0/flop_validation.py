# flop_validation.py
# Paste-over replacement.
#
# Fixes:
#  1) Backward NVTX capture across autograd worker threads:
#       -> In NCU child, force torch.autograd.set_multithreading_enabled(False)
#          so loss.backward() executes on the same thread as NVTX BACKWARD push/pop.
#  2) Remove duplicate "Metrics saved..." prints (Metrics.save() already prints).
#  3) Strict NCU error reporting (no silent failures).
#
# Notes:
#  - Uses NVTX push/pop ranges: FORWARD, BACKWARD, OPTIMIZER
#  - Executed FLOPs from ncu:
#       prefer flop_count_sp if available, else SASS fp32 ops:
#         FLOPs = 2*FFMA + FADD + FMUL  (using ".sum")
#  - Parent does timing sweep; child does only NCU workload.

import os
import sys
import csv
import json
import re
import subprocess
import statistics
from contextlib import contextmanager
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from CAT import LowRankEstimator
from experiment_log import Metrics
from runner import get_mnist_dataloaders, accuracy, backward_flop_calc, nonCAT_optimiser_flops
from flop_counting import compute_forward_flops

SEED = 123

OUT_DIR = "results/flop_validation_out"
DATA_DIR = "data"

DEVICE = "cuda"
DTYPE = torch.float32

BATCH_SIZE = 512
NUM_WORKERS = 0
DROP_LAST = True

# Timing
WARMUP_STEPS = 20
MEASURE_STEPS = 50
REPEATS_TIMING = 3

# NCU runs
REPEATS_NCU = 3

# NCU child workload window (keep small; NCU is slow)
NCU_CHILD_WARMUP_STEPS = 10
NCU_CHILD_PROFILE_STEPS = 2

# Model
INPUT_DIM = 28 * 28
HIDDEN_DIMS = [1024, 512, 256, 128]
NUM_CLASSES = 10

ACTIVE_SWEEP = [
                ["head"],
                ["layer3", "head"],
                ["layer2", "layer3", "head"],
                ["layer1", "layer2", "layer3", "head"],
                ["layer0", "layer1", "layer2", "layer3", "head"],  # full
                ]

LR = 1e-3
WEIGHT_DECAY = 0.01
BETAS = (0.9, 0.95)

EST_RMAX = 8
EST_UPDATE_METHOD = "ns"
EST_MOMENTUM = 0.9

# Nsight Compute
# NOTE: This path must be correct...it fucked me around for so long.
NCU_BIN = r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.4.0\target\windows-desktop-win7-x64\ncu.exe"
NCU_TARGET_PROCESSES = "all"
NCU_REPLAY_MODE = "kernel"
NCU_LAUNCH_SKIP = 0
NCU_LAUNCH_COUNT = 999999999


# Added this for robustness after encountering broken captures in practice.
MIN_UNIQUE_KERNELS = 2
MIN_TOTAL_FP32_FLOPS = 1e5  # head-only backward should still exceed this

def configure_precision_and_determinism():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)



@contextmanager
def nvtx_range(name: str):
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()



def get_mnist_loader(train: bool = True):
    """
    Wrapper around runners get_mnist_dataloaders
    """
    train_loader, test_loader, _ = get_mnist_dataloaders(data_dir=DATA_DIR, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
    return train_loader if train else test_loader



class MLPBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, with_relu: bool = True):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim, bias=True)
        self.with_relu = with_relu

    def forward(self, x):
        x = self.fc(x)
        if self.with_relu:
            x = F.relu(x)
        return x



class BlockwiseMLP(nn.Module): 
    def __init__(self):
        super().__init__()
        dims = [INPUT_DIM] + list(HIDDEN_DIMS)
        self.blocks = nn.ModuleDict()
        for i in range(len(HIDDEN_DIMS)):
            self.blocks[f"layer{i}"] = MLPBlock(dims[i], dims[i + 1], with_relu=True)
        self.blocks["head"] = MLPBlock(dims[-1], NUM_CLASSES, with_relu=False)
        self.block_order = list(self.blocks.keys())

    def forward_partial(self, x, active_blocks_set: set):
        """
        True partial backprop:
          - inactive blocks run under no_grad, then detach => no autograd graph
          - active blocks run normally => their backward kernels execute
        """
        x = x.view(x.size(0), -1)
        for name in self.block_order:
            blk = self.blocks[name]
            if name in active_blocks_set:
                x = blk(x)
            else:
                with torch.no_grad():
                    x = blk(x)
                x = x.detach()
        return x

    def forward(self, x):
        # Full forward (all blocks active). This is ONLY for FLOP counting hooks / sanity.
        return self.forward_partial(x, set(self.block_order))



@torch.no_grad()
def accuracy_topk(logits, targets, topk=(1, 5)):
    return accuracy(logits, targets, topk=topk)


def flatten_param_layout(model: nn.Module):
    params = []
    offset = 0
    block_to_param_ranges = {}
    for bname, blk in model.blocks.items():
        ranges = []
        for p in blk.parameters():
            if not p.requires_grad:
                continue
            sz = p.numel()
            params.append(p)
            ranges.append((offset, sz))
            offset += sz
        block_to_param_ranges[bname] = ranges
    return params, offset, block_to_param_ranges


def active_indices_from_blocks(block_to_param_ranges, active_blocks_set: set, total_params: int, device):
    active_list = []
    for b in active_blocks_set:
        for off, sz in block_to_param_ranges[b]:
            active_list.append(torch.arange(off, off + sz, device=device, dtype=torch.long))
    if not active_list:
        raise RuntimeError("Active set is empty.")
    ActiveSet = torch.cat(active_list)
    all_idx = torch.arange(total_params, device=device, dtype=torch.long)
    mask = torch.ones(total_params, device=device, dtype=torch.bool)
    mask[ActiveSet] = False
    SampledSet = all_idx[mask]
    return ActiveSet, SampledSet



class EstimatorWrapper:
    def __init__(self, total_params: int, device):
        self.total = total_params
        self.device = device
        self.est = LowRankEstimator(
                                    total=total_params,
                                    r_max=EST_RMAX,
                                    update_method=EST_UPDATE_METHOD,
                                    momentum=EST_MOMENTUM,
                                    device=device,
                                    )


    @torch.no_grad()
    def warmup_update_full(self, grad_vec_full: torch.Tensor):
        all_idx = torch.arange(self.total, device=self.device, dtype=torch.long)
        return int(self.est.update(grad_vec_full, all_idx, update_all=True))


    @torch.no_grad()
    def update_and_estimate(self, ActiveSet, SampledSet, grad_vec_full: torch.Tensor, step_count: int):
        flops = {"selection_cost": 0, "update_cost": 0, "estimation_cost": 0, "lr_adaptation_flops": 0}
        g_est = torch.zeros_like(grad_vec_full)
        g_A = grad_vec_full[ActiveSet]
        flops["update_cost"] += int(self.est.update(g_A, ActiveSet))
        g_T, est_cost = self.est.estimate(ActiveSet, SampledSet, g_A, int(step_count))
        flops["estimation_cost"] += int(est_cost)
        g_est[ActiveSet] = g_A
        if SampledSet.numel() > 0:
            g_est[SampledSet] = g_T
        return g_est, flops



class CudaTimers:
    def __init__(self):
        self.enabled = torch.cuda.is_available()
        if self.enabled:
            self.e_step_s = torch.cuda.Event(enable_timing=True)
            self.e_step_e = torch.cuda.Event(enable_timing=True)
            self.e_fwd_s = torch.cuda.Event(enable_timing=True)
            self.e_fwd_e = torch.cuda.Event(enable_timing=True)
            self.e_bwd_s = torch.cuda.Event(enable_timing=True)
            self.e_bwd_e = torch.cuda.Event(enable_timing=True)
            self.e_opt_s = torch.cuda.Event(enable_timing=True)
            self.e_opt_e = torch.cuda.Event(enable_timing=True)


    def _elapsed_ms(self, s, e):
        torch.cuda.synchronize()
        return float(s.elapsed_time(e))


    def record_step_start(self):  self.e_step_s.record() if self.enabled else None
    def record_step_end(self):    self.e_step_e.record() if self.enabled else None
    def record_fwd_start(self):   self.e_fwd_s.record() if self.enabled else None
    def record_fwd_end(self):     self.e_fwd_e.record() if self.enabled else None
    def record_bwd_start(self):   self.e_bwd_s.record() if self.enabled else None
    def record_bwd_end(self):     self.e_bwd_e.record() if self.enabled else None
    def record_opt_start(self):   self.e_opt_s.record() if self.enabled else None
    def record_opt_end(self):     self.e_opt_e.record() if self.enabled else None


    def get_times_ms(self):
        if not self.enabled:
            return {"step_ms": None, "forward_ms": None, "backward_ms": None, "opt_ms": None}
        return {
                "step_ms": self._elapsed_ms(self.e_step_s, self.e_step_e),
                "forward_ms": self._elapsed_ms(self.e_fwd_s, self.e_fwd_e),
                "backward_ms": self._elapsed_ms(self.e_bwd_s, self.e_bwd_e),
                "opt_ms": self._elapsed_ms(self.e_opt_s, self.e_opt_e),
                }



def run_timing_pass(config_name: str, active_blocks: list, repeat_id: int):
    loader = get_mnist_loader(train=True)
    model = BlockwiseMLP().to(DEVICE, dtype=DTYPE)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR)

    params, total_params, block_to_param_ranges = flatten_param_layout(model)
    estimator = EstimatorWrapper(total_params=total_params, device=torch.device(DEVICE))

    flop_cache = {}
    sample_x, _ = next(iter(loader))
    sample_x = sample_x.to(DEVICE, non_blocking=True)

    total_fwd_full = compute_forward_flops(model, sample_x, cache=flop_cache)
    opt_flops_full = nonCAT_optimiser_flops(model, optimizer)
    if opt_flops_full is None:
        opt_flops_full = 0

    step_log_path = os.path.join(OUT_DIR, config_name, f"step_log_repeat{repeat_id}.csv")
    metrics = Metrics({"name": config_name, "output_path": step_log_path})

    timers = CudaTimers()

    active_set = set(active_blocks)
    ActiveSet, SampledSet = active_indices_from_blocks(
                                                    block_to_param_ranges, 
                                                    active_set, 
                                                    total_params, 
                                                    device=torch.device(DEVICE)
                                                    )
    At_ratio = float(ActiveSet.numel()) / float(total_params)
    it = iter(loader)

    # Warmup (full backprop)
    for _ in range(WARMUP_STEPS):
        x, y = next(it)
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model.forward_partial(x, set(model.block_order))
        loss = F.cross_entropy(logits, y)
        loss.backward()

        grad_vec = torch.zeros(total_params, device=DEVICE, dtype=torch.float32)
        off = 0
        for p in params:
            sz = p.numel()
            if p.grad is not None:
                grad_vec[off:off + sz] = p.grad.detach().view(-1)
            off += sz

        estimator.warmup_update_full(grad_vec)
        optimizer.step()

    # Measure
    step_rows = []
    it = iter(loader)
    for step in range(MEASURE_STEPS):
        x, y = next(it)
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        timers.record_step_start()

        timers.record_fwd_start()
        with nvtx_range("FORWARD"):
            logits = model.forward_partial(x, active_set)
            loss = F.cross_entropy(logits, y)
        timers.record_fwd_end()

        timers.record_bwd_start()
        with nvtx_range("BACKWARD"):
            loss.backward()
        timers.record_bwd_end()

        grad_vec_full = torch.zeros(total_params, device=DEVICE, dtype=torch.float32)
        off = 0
        for p in params:
            sz = p.numel()
            if p.grad is not None:
                grad_vec_full[off:off + sz] = p.grad.detach().view(-1)
            off += sz

        timers.record_opt_start()
        with nvtx_range("OPTIMIZER"):
            g_est, est_flops = estimator.update_and_estimate(ActiveSet, SampledSet, grad_vec_full, step_count=step)
            off = 0
            for p in params:
                sz = p.numel()
                p.grad = g_est[off:off + sz].view_as(p).detach().clone()
                off += sz
            optimizer.step()
        timers.record_opt_end()

        timers.record_step_end()
        times = timers.get_times_ms()

        acc1, acc5 = accuracy_topk(logits, y, topk=(1, 5))

        algo_forward = total_fwd_full
        # Estimate backward FLOPs by scaling the full-backprop estimate by the active-parameter ratio.
        algo_backward = int(backward_flop_calc(total_fwd_full, optimizer) * At_ratio)
        algo_opt = opt_flops_full + int(
                                        est_flops["update_cost"]
                                        + est_flops["estimation_cost"]
                                        + est_flops.get("selection_cost", 0)
                                        + est_flops.get("lr_adaptation_flops", 0)
                                        )

        row = {
                "step": step,
                "train_loss": float(loss.item()),
                "train_acc1": float(acc1),
                "train_acc5": float(acc5),
                "step_time": float(times["step_ms"] / 1000.0) if times["step_ms"] is not None else None,
                "forward_time": float(times["forward_ms"] / 1000.0) if times["forward_ms"] is not None else None,
                "forward_flops": int(algo_forward),
                "backward_time": float(times["backward_ms"] / 1000.0) if times["backward_ms"] is not None else None,
                "backward_flops": int(algo_backward),
                "opt_time": float(times["opt_ms"] / 1000.0) if times["opt_ms"] is not None else None,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "optimiser_flops": int(algo_opt),
                "At_ratio": At_ratio,
                "active_params": int(ActiveSet.numel()),
                "total_params": int(total_params),
                }
        for k, v in est_flops.items():
            row[f"CAT_OptFLOP_{k}"] = int(v)

        step_rows.append(row)
        metrics.append(row)

    metrics.save()  # Metrics class prints "Metrics saved..." already.

    def med(key):
        vals = [r[key] for r in step_rows if r[key] is not None]
        return float(statistics.median(vals)) if vals else None

    return {
            "config": config_name,
            "active_blocks": "+".join(active_blocks),
            "At_ratio": At_ratio,
            "active_params": int(ActiveSet.numel()),
            "total_params": int(total_params),

            "algo_forward_flops_per_step": float(statistics.median([r["forward_flops"] for r in step_rows])),
            "algo_backward_flops_per_step": float(statistics.median([r["backward_flops"] for r in step_rows])),
            "algo_optimizer_flops_per_step": float(statistics.median([r["optimiser_flops"] for r in step_rows])),
            "algo_total_flops_per_step": float(statistics.median([r["forward_flops"] + r["backward_flops"] + r["optimiser_flops"] for r in step_rows])),

            "cuda_step_time_s_median": med("step_time"),
            "cuda_forward_time_s_median": med("forward_time"),
            "cuda_backward_time_s_median": med("backward_time"),
            "cuda_opt_time_s_median": med("opt_time"),

            "train_loss_median": float(statistics.median([r["train_loss"] for r in step_rows])),
            "train_acc1_median": float(statistics.median([r["train_acc1"] for r in step_rows])),
            "train_acc5_median": float(statistics.median([r["train_acc5"] for r in step_rows])),
            }



class NcuFailure(RuntimeError):
    pass

def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def _write_text(path: str, text: str):
    with open(path, "w", encoding="utf-8", errors="ignore") as f:
        f.write(text)

def _run_cmd_capture(cmd, env=None):
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    except FileNotFoundError as e:
        raise NcuFailure(f"FileNotFoundError executing: {cmd[0]}\nFull cmd: {cmd}\n{e}") from e
    return p.returncode, (p.stdout or ""), (p.stderr or "")

def ncu_check_available_or_raise():
    if NCU_BIN.lower() != "ncu" and (not os.path.exists(NCU_BIN)):
        raise NcuFailure(f"NCU_BIN does not exist: {NCU_BIN}")
    rc, out, err = _run_cmd_capture([NCU_BIN, "--version"])
    if rc != 0:
        raise NcuFailure(f"ncu --version failed rc={rc}\nSTDOUT:\n{out}\nSTDERR:\n{err}")

def ncu_query_metrics_or_raise():
    rc, out, err = _run_cmd_capture([NCU_BIN, "--query-metrics"])
    blob = (out + "\n" + err).strip()
    if rc != 0:
        raise NcuFailure(f"ncu --query-metrics failed rc={rc}\nOUTPUT:\n{blob[:4000]}")
    return blob

def parse_metric_names_from_query(text: str):
    names = set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("==", "#")):
            continue
        tok = line.split()[0].strip()
        if tok:
            names.add(tok)
    return names

def choose_ncu_metrics_or_raise():
    avail = parse_metric_names_from_query(ncu_query_metrics_or_raise())
    if "flop_count_sp" in avail:
        return ["flop_count_sp"], "flop_count_sp"

    def first_present(cands):
        for c in cands:
            if c in avail:
                return c
        return None

    ffma = first_present(["smsp__sass_thread_inst_executed_op_ffma_pred_on", "sm__sass_thread_inst_executed_op_ffma_pred_on"])
    fadd = first_present(["smsp__sass_thread_inst_executed_op_fadd_pred_on", "sm__sass_thread_inst_executed_op_fadd_pred_on"])
    fmul = first_present(["smsp__sass_thread_inst_executed_op_fmul_pred_on", "sm__sass_thread_inst_executed_op_fmul_pred_on"])

    metrics = [m for m in (ffma, fadd, fmul) if m is not None]
    if not metrics:
        sample = "\n".join(sorted([m for m in avail if "sass_thread_inst_executed_op_f" in m][:80]))
        raise NcuFailure(
                        "No supported FLOP metrics found.\n"
                        "Need either flop_count_sp or SASS ffma/fadd/fmul.\n"
                        f"Example available:\n{sample}"
                        )
    return metrics, "sass_fp32_ops"

def _parse_num(s: str) -> float:
    s = (s or "").strip().replace(",", "")
    if s == "":
        return 0.0
    try:
        return float(s)
    except Exception:
        s2 = re.sub(r"[^0-9eE\+\-\.]", "", s)
        return float(s2) if s2 else 0.0

def _read_ncu_csv_robust(path: str):
    if not os.path.exists(path):
        raise NcuFailure(f"Expected ncu CSV not found: {path}")
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()

    start = None
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith('"ID",') or s.startswith("ID,"):
            start = i
            break
    if start is None:
        raise NcuFailure(f"Could not locate CSV header in {path}. First 2000 chars:\n{''.join(lines)[:2000]}")

    import io
    rdr = csv.reader(io.StringIO("\n".join(lines[start:])))
    rows = list(rdr)
    if not rows:
        raise NcuFailure(f"CSV parsed empty: {path}")
    return rows[0], rows[1:]

def parse_executed_fp32_flops_from_report_or_raise(report_csv: str, requested_metrics: list, mode: str):
    header, rows = _read_ncu_csv_robust(report_csv)
    col = {h: i for i, h in enumerate(header)}
    for need in ("Kernel Name", "Metric Name", "Metric Value"):
        if need not in col:
            raise NcuFailure(f"Missing column '{need}' in ncu CSV {report_csv}. Columns: {list(col.keys())}")

    j_kernel = col["Kernel Name"]
    j_name = col["Metric Name"]
    j_val = col["Metric Value"]

    unique_kernels = set()
    sample_kernels = []
    sums = {m: 0.0 for m in requested_metrics}

    for r in rows:
        if len(r) != len(header):
            continue
        kname = (r[j_kernel] or "").strip()
        if kname:
            unique_kernels.add(kname)
            if len(sample_kernels) < 20 and kname not in sample_kernels:
                sample_kernels.append(kname)

        mname = (r[j_name] or "").strip()
        mval = _parse_num(r[j_val])

        if mode == "flop_count_sp":
            if mname == "flop_count_sp" or mname == "flop_count_sp.sum":
                sums["flop_count_sp"] += mval
            continue

        if not mname.endswith(".sum"):
            continue
        for base in requested_metrics:
            if mname == base + ".sum":
                sums[base] += mval

    # Set a minimum of 1 kerlenel as its a symptom of broken capture
    if len(unique_kernels) < MIN_UNIQUE_KERNELS:
        raise NcuFailure(
                        f"Capture looks broken: only {len(unique_kernels)} unique kernels in {report_csv}.\n"
                        f"Sample kernels:\n  - " + "\n  - ".join(sample_kernels)
                        )

    if mode == "flop_count_sp":
        fp32 = float(sums.get("flop_count_sp", 0.0))
        if fp32 < MIN_TOTAL_FP32_FLOPS:
            raise NcuFailure(f"Executed flop_count_sp too small ({fp32}) in {report_csv}")
        return fp32, len(unique_kernels)

    ffma = 0.0; fadd = 0.0; fmul = 0.0
    for k, v in sums.items():
        if "op_ffma" in k:
            ffma = float(v)
        elif "op_fadd" in k:
            fadd = float(v)
        elif "op_fmul" in k:
            fmul = float(v)
    # two x ffma based on my standard definition of FLOPs 
    fp32 = 2.0 * ffma + fadd + fmul
    if fp32 < MIN_TOTAL_FP32_FLOPS:
        raise NcuFailure(f"Executed SASS FP32 FLOPs too small ({fp32}) in {report_csv}. Raw sums: {sums}")
    return float(fp32), len(unique_kernels)

def run_ncu_for_config_and_range_or_raise(script_path: str, config_name: str, active_blocks: list,
                                         nvtx_range_name: str, requested_metrics: list, mode: str,repeat_id:int):
    _ensure_dir(os.path.join(OUT_DIR, "ncu_reports"))
    safe = f"{config_name}__{nvtx_range_name}__rep{repeat_id}"

    report_csv = os.path.join(OUT_DIR, "ncu_reports", f"{safe}.csv")
    stdout_path = os.path.join(OUT_DIR, "ncu_reports", f"{safe}.stdout.txt")
    stderr_path = os.path.join(OUT_DIR, "ncu_reports", f"{safe}.stderr.txt")

    env = os.environ.copy()
    env["FLOP_VALIDATION_CHILD"] = "1"
    env["FLOP_VALIDATION_CHILD_ACTIVE_BLOCKS"] = ",".join(active_blocks)
    env["FLOP_VALIDATION_CHILD_NVTX_RANGE"] = nvtx_range_name
    env["FLOP_VALIDATION_CHILD_WARMUP_STEPS"] = str(NCU_CHILD_WARMUP_STEPS)
    env["FLOP_VALIDATION_CHILD_PROFILE_STEPS"] = str(NCU_CHILD_PROFILE_STEPS)

    # Push/Pop selection config: single range => "BACKWARD/" (per Nsight Compute CLI docs)
    nvtx_expr = f"{nvtx_range_name}/"

    cmd = [
            NCU_BIN,
            "--target-processes", NCU_TARGET_PROCESSES,
            "--nvtx",
            "--nvtx-include", nvtx_expr,
            "--launch-skip", str(NCU_LAUNCH_SKIP),
            "--launch-count", str(NCU_LAUNCH_COUNT),
            "--metrics", ",".join(requested_metrics),
            "--csv",
            "--log-file", report_csv,
            ]
    if NCU_REPLAY_MODE is not None:
        cmd += ["--replay-mode", str(NCU_REPLAY_MODE)]

    cmd += [os.path.abspath(sys.executable), os.path.abspath(script_path)]

    print(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), "- Running NCU for:", safe)
    print("\nNCU CMD:", cmd)
    print(f"NCU: {safe} -> {report_csv}")

    rc, out, err = _run_cmd_capture(cmd, env=env)
    _write_text(stdout_path, out)
    _write_text(stderr_path, err)

    if rc != 0:
        raise NcuFailure(
                        f"ncu failed rc={rc} for {safe}\n\n"
                        f"Command:\n{cmd}\n\n"
                        f"Saved stdout: {stdout_path}\nSaved stderr: {stderr_path}\n\n"
                        f"STDERR(first 4000 chars):\n{err[:4000]}\n\n"
                        f"STDOUT(first 4000 chars):\n{out[:4000]}"
                        )

    fp32_total, uniq = parse_executed_fp32_flops_from_report_or_raise(report_csv, requested_metrics, mode)
    return {
            "executed_fp32_flops_total": fp32_total,
            "executed_fp32_flops_per_step": fp32_total / float(max(1, NCU_CHILD_PROFILE_STEPS)),
            "unique_kernels": int(uniq),
            "report_csv": report_csv,
            "stdout": stdout_path,
            "stderr": stderr_path,
            }

def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except Exception:
        return default

def run_child_for_ncu():
    configure_precision_and_determinism()
    torch.set_grad_enabled(True)
    torch.autograd.set_multithreading_enabled(False)

    active_blocks = os.environ.get("FLOP_VALIDATION_CHILD_ACTIVE_BLOCKS", "head").split(",")
    target_range = os.environ.get("FLOP_VALIDATION_CHILD_NVTX_RANGE", "BACKWARD").strip().upper()

    warmup_steps = _env_int("FLOP_VALIDATION_CHILD_WARMUP_STEPS", NCU_CHILD_WARMUP_STEPS)
    profile_steps = _env_int("FLOP_VALIDATION_CHILD_PROFILE_STEPS", NCU_CHILD_PROFILE_STEPS)

    loader = get_mnist_loader(train=True)
    model = BlockwiseMLP().to(DEVICE, dtype=DTYPE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY)

    params, total_params, block_to_param_ranges = flatten_param_layout(model)
    estimator = EstimatorWrapper(total_params=total_params, device=torch.device(DEVICE))

    active_set = set(active_blocks)
    ActiveSet, SampledSet = active_indices_from_blocks(
                                                        block_to_param_ranges, 
                                                        active_set, 
                                                        total_params, 
                                                        device=torch.device(DEVICE)
                                                        )

    it = iter(loader)

    # Warmup: full backprop. Helps with caching kernels
    for _ in range(warmup_steps):
        x, y = next(it)
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model.forward_partial(x, set(model.block_order))
        loss = F.cross_entropy(logits, y)
        loss.backward()

        grad_vec = torch.zeros(total_params, device=DEVICE, dtype=torch.float32)
        off = 0
        for p in params:
            sz = p.numel()
            if p.grad is not None:
                grad_vec[off:off + sz] = p.grad.detach().view(-1)
            off += sz

        estimator.warmup_update_full(grad_vec)
        optimizer.step()

    # Profiling window: push/pop range surrounds the target
    it = iter(loader)
    for step in range(profile_steps):
        x, y = next(it)
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if target_range == "FORWARD":
            with nvtx_range("FORWARD"):
                logits = model.forward_partial(x, active_set)
                loss = F.cross_entropy(logits, y)
        else:
            logits = model.forward_partial(x, active_set)
            loss = F.cross_entropy(logits, y)

        if target_range == "BACKWARD":
            with nvtx_range("BACKWARD"):
                loss.backward()
        else:
            loss.backward()

        grad_vec_full = torch.zeros(total_params, device=DEVICE, dtype=torch.float32)
        off = 0
        for p in params:
            sz = p.numel()
            if p.grad is not None:
                grad_vec_full[off:off + sz] = p.grad.detach().view(-1)
            off += sz

        if target_range == "OPTIMIZER":
            with nvtx_range("OPTIMIZER"):
                g_est, _ = estimator.update_and_estimate(ActiveSet, SampledSet, grad_vec_full, step_count=step)
                off = 0
                for p in params:
                    sz = p.numel()
                    p.grad = g_est[off:off + sz].view_as(p).detach().clone()
                    off += sz
                optimizer.step()
        else:
            g_est, _ = estimator.update_and_estimate(ActiveSet, SampledSet, grad_vec_full, step_count=step)
            off = 0
            for p in params:
                sz = p.numel()
                p.grad = g_est[off:off + sz].view_as(p).detach().clone()
                off += sz
            optimizer.step()

    if torch.cuda.is_available():
        torch.cuda.synchronize()



def main_parent():
    configure_precision_and_determinism()
    os.makedirs(OUT_DIR, exist_ok=True)

    timing_rows = []
    for active_blocks in ACTIVE_SWEEP:
        cfg = "+".join(active_blocks)
        os.makedirs(os.path.join(OUT_DIR, cfg), exist_ok=True)
        reps = [run_timing_pass(cfg, active_blocks, r) for r in range(REPEATS_TIMING)]

        def med(key):
            vals = [d[key] for d in reps if d.get(key) is not None]
            return float(statistics.median(vals)) if vals else None

        timing_rows.append({
                            "config": cfg,
                            "active_blocks": "+".join(active_blocks),
                            "At_ratio": med("At_ratio"),
                            "active_params": int(statistics.median([d["active_params"] for d in reps])),
                            "total_params": int(statistics.median([d["total_params"] for d in reps])),
                            "algo_forward_flops_per_step": med("algo_forward_flops_per_step"),
                            "algo_backward_flops_per_step": med("algo_backward_flops_per_step"),
                            "algo_optimizer_flops_per_step": med("algo_optimizer_flops_per_step"),
                            "algo_total_flops_per_step": med("algo_total_flops_per_step"),
                            "cuda_step_time_s_median": med("cuda_step_time_s_median"),
                            "cuda_forward_time_s_median": med("cuda_forward_time_s_median"),
                            "cuda_backward_time_s_median": med("cuda_backward_time_s_median"),
                            "cuda_opt_time_s_median": med("cuda_opt_time_s_median"),
                            "train_loss_median": med("train_loss_median"),
                            "train_acc1_median": med("train_acc1_median"),
                            "train_acc5_median": med("train_acc5_median"),
                            })

    summary = {
                "meta": {
                        "seed": SEED,
                        "device": DEVICE,
                        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                        "torch_version": torch.__version__,
                        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
                        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
                        "tf32_matmul_allowed": bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else None,
                        "tf32_cudnn_allowed": bool(torch.backends.cudnn.allow_tf32) if torch.cuda.is_available() else None,
                        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark) if torch.cuda.is_available() else None,
                        "batch_size": BATCH_SIZE,
                        "warmup_steps": WARMUP_STEPS,
                        "measure_steps": MEASURE_STEPS,
                        "repeats_timing": REPEATS_TIMING,
                        "repeats_ncu": REPEATS_NCU,
                        "ncu_child_warmup_steps": NCU_CHILD_WARMUP_STEPS,
                        "ncu_child_profile_steps": NCU_CHILD_PROFILE_STEPS,
                        "mlp_hidden_dims": HIDDEN_DIMS,
                        "optimizer": "AdamW",
                        "lr": LR,
                        "betas": list(BETAS),
                        "weight_decay": WEIGHT_DECAY,
                        "ncu_bin": NCU_BIN,
                        "ncu_target_processes": NCU_TARGET_PROCESSES,
                        "ncu_replay_mode": NCU_REPLAY_MODE,
                        "ncu_launch_skip": NCU_LAUNCH_SKIP,
                        "ncu_launch_count": NCU_LAUNCH_COUNT,
                        "nvtx_ranges": ["FORWARD", "BACKWARD", "OPTIMIZER"],
                        "flop_convention": "Executed FP32 FLOPs: flop_count_sp if available else from SASS: FFMA=2, FADD=1, FMUL=1 using '.sum'.",
                        "ncu_note": "NCU child forces torch.autograd.set_multithreading_enabled(False) so BACKWARD NVTX range encloses actual backward kernel launches.",
                        },
                "rows": timing_rows,
                }

    if not torch.cuda.is_available():
        raise RuntimeError("RUN_NCU_SELF_PROFILE=True but CUDA is not available.")

    ncu_check_available_or_raise()
    requested_metrics, mode = choose_ncu_metrics_or_raise()
    summary["meta"]["ncu_metrics_requested"] = requested_metrics
    summary["meta"]["ncu_metric_mode"] = mode

    script_path = os.path.abspath(__file__)

    for row in summary["rows"]:
        cfg = row["config"]
        active_blocks = row["active_blocks"].split("+")

                # BACKWARD
        bw_runs = []
        for rep in range(REPEATS_NCU):
            bw_runs.append(
                run_ncu_for_config_and_range_or_raise(
                    script_path,
                    cfg,
                    active_blocks,
                    "BACKWARD",
                    requested_metrics,
                    mode,
                    repeat_id=rep,
                )
            )
        row["ncu_backward_report_csvs"] = [r["report_csv"] for r in bw_runs]  # keep all repeats
        row["ncu_backward_unique_kernels"] = int(statistics.median([r["unique_kernels"] for r in bw_runs]))
        row["executed_backward_flops_per_step"] = float(
            statistics.median([r["executed_fp32_flops_per_step"] for r in bw_runs])
        )

        # FORWARD
        fw_runs = []
        for rep in range(REPEATS_NCU):
            fw_runs.append(
                run_ncu_for_config_and_range_or_raise(
                    script_path,
                    cfg,
                    active_blocks,
                    "FORWARD",
                    requested_metrics,
                    mode,
                    repeat_id=rep,
                )
            )
        row["ncu_forward_report_csvs"] = [r["report_csv"] for r in fw_runs]  # keep all repeats
        row["ncu_forward_unique_kernels"] = int(statistics.median([r["unique_kernels"] for r in fw_runs]))
        row["executed_forward_flops_per_step"] = float(
            statistics.median([r["executed_fp32_flops_per_step"] for r in fw_runs])
            )

        # OPTIMIZER
        op_runs = []
        for rep in range(REPEATS_NCU):
            op_runs.append(
                run_ncu_for_config_and_range_or_raise(
                    script_path,
                    cfg,
                    active_blocks,
                    "OPTIMIZER",
                    requested_metrics,
                    mode,
                    repeat_id=rep,
                )
            )
        row["ncu_optimizer_report_csvs"] = [r["report_csv"] for r in op_runs]  # keep all repeats
        row["ncu_optimizer_unique_kernels"] = int(statistics.median([r["unique_kernels"] for r in op_runs]))
        row["executed_optimizer_flops_per_step"] = float(
            statistics.median([r["executed_fp32_flops_per_step"] for r in op_runs])
            )

        
    # Ratios vs full
    full_cfg = "+".join(ACTIVE_SWEEP[-1])
    full_row = None
    for r in summary["rows"]:
        if r["config"] == full_cfg:
            full_row = r
            break
    if full_row is None:
        raise RuntimeError("Could not find full baseline row.")

    def safe_ratio(x, y):
        if x is None or y is None or y == 0:
            return None
        return float(x) / float(y)

    for r in summary["rows"]:
        r["algo_backward_ratio_vs_full"] = safe_ratio(r["algo_backward_flops_per_step"], full_row["algo_backward_flops_per_step"])
        r["algo_total_ratio_vs_full"] = safe_ratio(r["algo_total_flops_per_step"], full_row["algo_total_flops_per_step"])
        r["time_ratio_vs_full"] = safe_ratio(r["cuda_step_time_s_median"], full_row["cuda_step_time_s_median"])

        r["executed_backward_ratio_vs_full"] = safe_ratio(r.get("executed_backward_flops_per_step"), full_row.get("executed_backward_flops_per_step"))
        r["executed_forward_ratio_vs_full"] = safe_ratio(r.get("executed_forward_flops_per_step"), full_row.get("executed_forward_flops_per_step"))
        r["executed_optimizer_ratio_vs_full"] = safe_ratio(r.get("executed_optimizer_flops_per_step"), full_row.get("executed_optimizer_flops_per_step"))

    out_json = os.path.join(OUT_DIR, "summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    out_csv = os.path.join(OUT_DIR, "summary.csv")
    keys = []
    for r in summary["rows"]:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in summary["rows"]:
            w.writerow(r)

    print(f"\nWrote: {out_json}")
    print(f"Wrote: {out_csv}")




if __name__ == "__main__":
    if os.environ.get("FLOP_VALIDATION_CHILD", "") == "1":
        run_child_for_ncu()
    else:
        main_parent()
    

