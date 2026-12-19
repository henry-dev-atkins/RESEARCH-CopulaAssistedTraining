import os
print(os.environ.get("CUDA_VISIBLE_DEVICES"))

spark.conf.set("spark.task.resource.gpu.amount", 1)

import os, time, math, itertools
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, DistributedSampler

from pyspark.ml.torch.distributor import TorchDistributor
import numpy as np

from pyspark.sql import functions as F
from pyspark.sql import types as T
from functools import reduce
from pyspark.sql.window import Window

from dataclasses import dataclass
from typing import List
from torchvision import datasets, transforms

def _normalize_for_driver(p: str | None) -> str | None:
    if not p: return p
    if p.startswith("dbfs:/"):
        return "/dbfs/" + p[len("dbfs:/"):].lstrip("/")
    if p.startswith("/FileStore/"):
        return "/dbfs" + p
    return p

# ==========================
# CONFIG: edit me
# ==========================
EXPERIMENT_NAME = "exp_ViT"
BASE_OUT_DIR = "dbfs:/FileStore/shared_uploads/hatkins@expediagroup.com/Misc/CopulaAssistedTraining"
NUM_PROCESSES = 4
REPEATS = 3  # number of repeats for each config

# Shared training knobs
EPOCHS = 25
BATCH_SIZE = 500
VAL_BS = 500
LR = 1e-3
WD = 1e-2


@dataclass
class CATConfig:
    CAT_RANK: List[int] = (1,)
    CAT_T_TRANSMIT: List[int] = (10, 50)
    CAT_WARMUP_STEPS: List[int] = (100, 500)
    REORTHO_EVERY: List[int] = (100, 500)
    CAT_FP16_U: List[int] = (1,)
    CHUNK_R: List[int] = (1,)

CAT_CFG = CATConfig()


# ==========================
# CIFAR-10 dataloaders (distributed-safe)
# ==========================
CIFAR_ROOT = f"{BASE_OUT_DIR}/cifar10"
CIFAR_ROOT_FUSE = _normalize_for_driver(CIFAR_ROOT)
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD  = (0.2470, 0.2435, 0.2616)

def build_cifar10_loaders(rank, world, batch_size, val_bs, num_workers=4, pin_memory=True):
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])

    root = CIFAR_ROOT_FUSE
    os.makedirs(root, exist_ok=True)

    # Download only on rank 0 to avoid races
    if rank == 0:
        _ = datasets.CIFAR10(root=root, train=True,  download=True)
        _ = datasets.CIFAR10(root=root, train=False, download=True)
    if world > 1 and dist.is_initialized():
        dist.barrier(device_ids=[torch.cuda.current_device()])

    train_set = datasets.CIFAR10(root=root, train=True,  download=False, transform=train_tf)
    val_set   = datasets.CIFAR10(root=root, train=False, download=False, transform=test_tf)

    train_sampler = DistributedSampler(train_set, num_replicas=world, rank=rank, shuffle=True,  drop_last=False)
    val_sampler   = DistributedSampler(val_set,   num_replicas=world, rank=rank, shuffle=False, drop_last=False)

    train_loader = DataLoader(train_set, batch_size=batch_size, sampler=train_sampler,
                              num_workers=num_workers, pin_memory=pin_memory, persistent_workers=(num_workers>0))
    val_loader   = DataLoader(val_set,   batch_size=val_bs,   sampler=val_sampler,
                              num_workers=num_workers, pin_memory=pin_memory, persistent_workers=(num_workers>0))
    return train_loader, val_loader, 10


class PatchEmbed(nn.Module):
    """Simple patchify + linear proj via Conv2d (ViT-style)."""
    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=512):
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        self.grid = img_size // patch_size
        self.num_patches = self.grid * self.grid
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):  # x: [B,3,H,W]
        x = self.proj(x)                  # [B, embed_dim, H/ps, W/ps]
        x = x.flatten(2).transpose(1, 2)  # [B, N, embed_dim]
        return x

class TransformerBlock(nn.Module):
    def __init__(self, dim=512, num_heads=None, mlp_ratio=8, heads=None):
        super().__init__()
        # allow either arg name; prefer num_heads
        if num_heads is None and heads is not None:
            num_heads = heads
        if num_heads is None:
            num_heads = 16

        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.n1 = nn.LayerNorm(dim)
        self.n2 = nn.LayerNorm(dim)
        mlp = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp), nn.GELU(), nn.Linear(mlp, dim)
        )

    def forward(self, x):
        a, _ = self.attn(x, x, x)
        x = self.n1(x + a)
        m = self.mlp(x)
        return self.n2(x + m)

class SimpleViT(nn.Module):
    """
    Minimal ViT-ish model reusing your TransformerBlock (batch_first attention).
    - No class token; we do mean pooling over tokens.
    - Positional embedding is a learnable table for N tokens.
    """
    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=512, num_layers=4, num_heads=16, mlp_ratio=8, num_classes=10):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        N = self.patch_embed.num_patches

        self.pos_embed = nn.Parameter(torch.zeros(1, N, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # reuse your TransformerBlock but set the dims/heads to match embed_dim
        self.layers = nn.ModuleList([
            TransformerBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):  # x: [B, 3, 32, 32]
        x = self.patch_embed(x)            # [B, N, D]
        x = x + self.pos_embed             # [B, N, D]
        for layer in self.layers:
            x = layer(x)                   # [B, N, D]
        x = self.norm(x).mean(dim=1)       # mean-pool over tokens -> [B, D]
        return self.head(x)                # [B, num_classes]





# ==========================
# Common helpers
# ==========================

def _fill_meta(row_dict: dict, cfg: dict, meta_cols: list[str]) -> None:
    """
    Populate row_dict with meta columns from cfg.
    meta_cols look like: ["cfg_CAT_RANK", "cfg_CAT_T_TRANSMIT", ...]
    cfg has bare keys without the 'cfg_' prefix (e.g., "CAT_RANK", ...).
    """
    for col in meta_cols:
        if col.startswith("cfg_"):
            base = col[4:]  # strip "cfg_"
        else:
            base = col
        row_dict[col] = cfg.get(base, "")

def _ensure_dir(p: str):
    d = os.path.dirname(p)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

def _driver_write_csv(rows, header, out_uri):
    import pandas as pd
    fuse_path = _normalize_for_driver(out_uri)
    _ensure_dir(fuse_path)
    pd.DataFrame(rows, columns=header).to_csv(fuse_path, index=False)
    print(f"[driver] wrote CSV: {fuse_path}")
    return fuse_path

def _dtype_size_bytes(dtype: torch.dtype) -> int:
    if dtype in (torch.float32, torch.int32): return 4
    if dtype in (torch.float16, torch.bfloat16, torch.int16): return 2
    if dtype in (torch.float64, torch.int64): return 8
    if dtype in (torch.uint8, torch.int8, torch.bool): return 1
    return torch.finfo(dtype).bits // 8 if dtype.is_floating_point else 4

def _estimate_grad_payload_bytes(model: nn.Module) -> int:
    total = 0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.numel() * _dtype_size_bytes(p.grad.dtype)
    return int(total)

def _gather_stats_to_rank0(local_stats: dict, rank: int, world_size: int):
    if world_size == 1:
        return [local_stats]
    objs = [None for _ in range(world_size)] if rank == 0 else None
    dist.gather_object(local_stats, object_gather_list=objs, dst=0)
    return objs

def setup():
    if 'RANK' not in os.environ or 'WORLD_SIZE' not in os.environ:
        raise ValueError("RANK and WORLD_SIZE must be set.")
    rank = int(os.environ['RANK'])
    world = int(os.environ['WORLD_SIZE'])
    # On Databricks TorchDistributor each worker usually sees one GPU -> LOCAL_RANK==0
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))

    if not torch.cuda.is_available():
        raise ValueError("CUDA not available.")

    # Pick device FIRST
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    # Init PG (newer PyTorch accepts torch.device for device_id)
    if world > 1 and not dist.is_initialized():
        try:
            dist.init_process_group(
                backend='nccl',
                rank=rank,
                world_size=world,
                device_id=device,         # <-- pass torch.device, not int
            )
        except TypeError:
            # Older versions don't support device_id; still OK because we set the CUDA device already
            dist.init_process_group(
                backend='nccl',
                rank=rank,
                world_size=world,
            )

    # Optional: “warm up” NCCL so it learns our CUDA device
    _ = torch.ones(1, device=device)
    dist.all_reduce(_) if world > 1 else None

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device) # FIXME: This increases barrier time; investigate
    return rank, world, device

def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()


# ==========================
# FSDP training (buffered)
# ==========================
from torch.distributed._composable.fsdp import fully_shard

def apply_fsdp2(model, world_size):
    if world_size <= 1:
        raise ValueError("World size must be > 1 for FSDP2.")
    for layer in model.layers:
        fully_shard(layer)
    fully_shard(model)
    return model

def fsdp_train_fn(num_epochs, lr, wd, batch_size, val_bs, repeat:int, meta_cols:list):
    def main():
        rank, world_size, device = setup()

        base_cols = ["method","repeat"] + meta_cols + [
            "phase","epoch","batch_idx","samples","samples_per_sec",
            "loss","train_acc","val_loss","val_acc",
            "step_time_s","fw_time_s","bw_time_s","opt_time_s","barrier_time_s"
        ]
        for r in range(world_size):
            base_cols += [f"mem_mb_rank{r}", f"mem_reserved_mb_rank{r}", f"comm_bytes_est_rank{r}"]
        header = base_cols
        rows_buffer = [] if rank == 0 else None

        train_loader, val_loader, num_classes = build_cifar10_loaders(
                rank, world_size, batch_size, val_bs, num_workers=4, pin_memory=True
                )

        model = SimpleViT(img_size=32, patch_size=4, in_chans=3,
                        embed_dim=512, num_layers=4, num_heads=16, mlp_ratio=8,
                        num_classes=num_classes).to(device)

        model = apply_fsdp2(model, world_size)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

        if rank == 0:
            print(f"[FSDP] params: {sum(p.numel() for p in model.parameters()):,} | repeat={repeat}")
            print("[FSDP] buffered logging (driver writes CSV at end).")

        for epoch in range(num_epochs):
            if hasattr(train_loader, "sampler") and hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)
            model.train()

            for batch_idx, (data, target) in enumerate(train_loader):
                iter_start = time.time()
                data = data.to(device, non_blocking=True); target = target.to(device, non_blocking=True)

                fw_t = time.time()
                out = model(data)
                loss = nn.functional.cross_entropy(out, target)
                fw_time = time.time() - fw_t

                with torch.no_grad():
                    acc = (out.argmax(1) == target).float().mean().item()

                bw_t = time.time()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                bw_time = time.time() - bw_t

                comm_bytes_est = _estimate_grad_payload_bytes(model)

                opt_t = time.time()
                optimizer.step()
                opt_time = time.time() - opt_t

                torch.cuda.synchronize(device) # FIXME: This increases barrier time; investigate
                bar_t = time.time()
                dist.barrier(device_ids=[torch.cuda.current_device()])
                barrier_time = time.time() - bar_t

                torch.cuda.synchronize(device) # FIXME: This increases barrier time; investigate
                peak_alloc = torch.cuda.max_memory_allocated(device) / (1024**2)
                peak_resv  = torch.cuda.max_memory_reserved(device) / (1024**2)
                torch.cuda.reset_peak_memory_stats(device)

                step_time = time.time() - iter_start
                samples = data.size(0)
                sps = samples / step_time if step_time > 0 else float('inf')

                local = {"mem_mb": round(peak_alloc,2), "mem_reserved_mb": round(peak_resv,2), "comm_bytes_est": int(comm_bytes_est)}
                gathered = _gather_stats_to_rank0(local, rank, world_size)

                if rank == 0:
                    # start row with method/meta
                    row = OrderedDict(method="FSDP", repeat=repeat)
                    for k in meta_cols: row[k] = ""  # FSDP has no CAT cfg; leave empty
                    row.update(dict(
                        phase="train", epoch=epoch, batch_idx=batch_idx, samples=samples,
                        samples_per_sec=round(sps,3), loss=float(loss.item()), train_acc=float(acc),
                        val_loss="", val_acc="", step_time_s=round(step_time,4), fw_time_s=round(fw_time,4),
                        bw_time_s=round(bw_time,4), opt_time_s=round(opt_time,4), barrier_time_s=round(barrier_time,4)
                    ))
                    for r in range(world_size):
                        st = gathered[r]
                        row[f"mem_mb_rank{r}"] = st["mem_mb"]
                        row[f"mem_reserved_mb_rank{r}"] = st["mem_reserved_mb"]
                        row[f"comm_bytes_est_rank{r}"] = st["comm_bytes_est"]
                    rows_buffer.append(dict(row))

            # validation
            dist.barrier(device_ids=[torch.cuda.current_device()])
            model.eval()
            v_loss_sum = torch.tensor(0.0, device=device); v_cnt = torch.tensor(0.0, device=device); v_cor = torch.tensor(0.0, device=device)
            with torch.no_grad():
                for vdata, vtarget in val_loader:
                    vdata=vdata.to(device, non_blocking=True); vtarget=vtarget.to(device, non_blocking=True)
                    vout=model(vdata); vloss=nn.functional.cross_entropy(vout, vtarget)
                    v_loss_sum += vloss * vdata.size(0); v_cnt += vdata.size(0); v_cor += (vout.argmax(1)==vtarget).sum()
            dist.all_reduce(v_loss_sum); dist.all_reduce(v_cnt); dist.all_reduce(v_cor)
            vcount=int(v_cnt.item()); vloss=(v_loss_sum/max(vcount,1)).item(); vacc=(v_cor/max(vcount,1)).item()

            if rank == 0:
                row = OrderedDict(method="FSDP", repeat=repeat)
                for k in meta_cols: row[k] = ""
                row.update(dict(phase="val", epoch=epoch, batch_idx="", samples=vcount, samples_per_sec="",
                                loss="", train_acc="", val_loss=float(vloss), val_acc=float(vacc),
                                step_time_s="", fw_time_s="", bw_time_s="", opt_time_s="", barrier_time_s=""))
                for r in range(world_size):
                    row[f"mem_mb_rank{r}"] = ""
                    row[f"mem_reserved_mb_rank{r}"] = ""
                    row[f"comm_bytes_est_rank{r}"] = ""
                rows_buffer.append(dict(row))
                print(f"[FSDP] epoch {epoch+1}/{num_epochs} val_loss {vloss:.4f} val_acc {vacc:.3f}")

            dist.barrier(device_ids=[torch.cuda.current_device()])
            model.train()

        if dist.is_initialized(): 
            dist.barrier(device_ids=[torch.cuda.current_device()])
        cleanup()

        if rank == 0:
            return {"header": header, "rows": rows_buffer}
        else:
            return {}
    return main()

# ==========================
# CAT (Mode B) training (buffered)
# ==========================
# Minimal imports for CAT pieces
def build_shard_indices(d:int, world:int, rank:int, device):
    per = math.ceil(d / world)
    start = min(rank * per, d)
    end   = min((rank + 1) * per, d)
    return torch.arange(start, end, dtype=torch.long, device=device)

def flatten_params(model):
    params = [p for p in model.parameters()]
    shapes = [p.shape for p in params]
    numels = [p.numel() for p in params]
    idxs, s = [], 0
    for n in numels:
        idxs.append((s, s+n)); s += n
    flat = torch.cat([p.view(-1) for p in params], dim=0)
    return flat, shapes, idxs, params

def split_params_by_flat_span(params):
    spans, off = [], 0
    for p in params:
        n = p.numel()
        spans.append((p, off, off+n))
        off += n
    return spans

def local_param_list(params, A_idx):
    spans = split_params_by_flat_span(params)
    A_start, A_end = int(A_idx[0].item()), int(A_idx[-1].item()+1)
    return [p for (p,s,e) in spans if not (e <= A_start or s >= A_end)]

def pack_local_grad_slice(params, grads_local, A_idx, d, device):
    gA = torch.zeros(A_idx.numel(), device=device, dtype=torch.float32)
    off = 0; a0, a1 = int(A_idx[0]), int(A_idx[-1] + 1)
    for p, g in zip(params, grads_local):
        n = p.numel(); s, e = off, off + n
        if g is not None:
            L, R = max(s, a0), min(e, a1)
            if L < R:
                gA[L-a0:R-a0] = g.view(-1)[L-s:R-s]
        off = e
    gA[~torch.isfinite(gA)] = 0.0
    return gA

def init_U(d, r, device):
    if r <= 0: return None
    U = torch.randn(d, r, device=device, dtype=torch.float32)
    U = torch.linalg.qr(U, mode='reduced').Q.contiguous()
    return U

def orthonormalize_U(U, fp16_flag:int):
    U32 = U.float()
    U32 = torch.linalg.qr(U32, mode='reduced').Q.contiguous()
    return (U32.half().contiguous() if fp16_flag else U32)

def safe_solve_spd(A, b):
    A = A.float(); b = b.float()
    A = 0.5*(A + A.T)
    tr = torch.trace(A); r = A.shape[0]
    lam = max(1e-6, (tr.item()/max(r,1))*1e-6)
    for _ in range(6):
        try:
            L, info = torch.linalg.cholesky_ex(A + lam*torch.eye(r, device=A.device))
            if info.item() == 0:
                c = torch.cholesky_solve(b.unsqueeze(1), L).squeeze(1)
                c[~torch.isfinite(c)] = 0.0
                return c
        except RuntimeError:
            pass
        lam *= 10.0
    c, *_ = torch.linalg.lstsq(A + lam*torch.eye(r, device=A.device), b)
    c[~torch.isfinite(c)] = 0.0
    return c

class UBroadcaster:
    """
    Chunked async broadcast of U's columns.
    Guarantees contiguity on *all* ranks by broadcasting into a temp contiguous buffer
    and copying into U_next on receivers after the work completes.
    """
    def __init__(self, device):
        self.stream = torch.cuda.Stream(device=device)
        self.pending = []  # list of (work, c0, c1, buf, is_receiver)
        self.U_next = None
        self.device = device

    def start(self, U, d, r, chunk_r):
        """
        Kick off non-blocking broadcasts for column chunks.
        - On rank 0: broadcast from a contiguous slice buffer.
        - On others: broadcast into a freshly-allocated contiguous buffer (same dtype),
          then copy into self.U_next[:, c0:c1] after completion in finish_and_swap().
        """
        self.pending = []
        dtype = U.dtype
        if self.U_next is None or self.U_next.shape != (d, r) or self.U_next.dtype != dtype:
            self.U_next = torch.empty((d, r), device=U.device, dtype=dtype)

        with torch.cuda.stream(self.stream):
            for c0 in range(0, r, chunk_r):
                c1 = min(c0 + chunk_r, r)
                width = c1 - c0

                if dist.get_rank() == 0:
                    # sender: contiguous source buffer
                    buf = U[:, c0:c1].contiguous()
                    is_receiver = False
                else:
                    # receiver: contiguous destination buffer (same dtype, contiguous)
                    buf = torch.empty((d, width), device=U.device, dtype=dtype)
                    is_receiver = True

                # non-blocking broadcast into buf
                work = dist.broadcast(buf, src=0, async_op=True)
                self.pending.append((work, c0, c1, buf, is_receiver))

    def finish_and_swap(self, est, fp16_flag: int):
        """
        Wait for all chunk broadcasts. Receivers copy each completed buf
        into the correct non-contiguous slice of U_next, then swap est['U'].
        Returns total bytes of U (for metering) once per refresh.
        # FIXME: This increases barrier time; Instead, skip sync here and contiue with stale U until next refresh?
        """
        if not self.pending:
            return 0

        # Ensure all broadcasts complete (on the dedicated stream)
        for (work, c0, c1, buf, is_receiver) in self.pending:
            work.wait()
            if is_receiver:
                # Copy contiguous buf -> non-contiguous view (safe & fast)
                self.U_next[:, c0:c1].copy_(buf)

        # Make sure broadcast stream's work is visible to default stream
        torch.cuda.current_stream().wait_stream(self.stream)

        # Swap in the new U on receivers
        if dist.get_rank() != 0:
            est["U"] = self.U_next  # shape/dtype already matched in start()

        nbytes = est["U"].numel() * (2 if (est["U"].dtype == torch.float16 and fp16_flag) else 4)
        self.pending = []
        return nbytes


def cat_train_fn(num_epochs, lr, wd, batch_size, val_bs, repeat:int, cfg:dict, meta_cols:list):
    """
    cfg: dict with keys:
      CAT_RANK, CAT_T_TRANSMIT, CAT_WARMUP_STEPS, REORTHO_EVERY, CAT_FP16_U, CHUNK_R
    """
    def main():
        rank, world, device = setup()

        # headers include metadata for grouping later
        base_cols = ["method","repeat"] + meta_cols + [
            "phase","epoch","batch_idx","samples","samples_per_sec",
            "loss","train_acc","val_loss","val_acc",
            "step_time_s","fw_time_s","bw_time_s","opt_time_s","barrier_time_s"
        ]
        for r in range(world):
            base_cols += [f"mem_mb_rank{r}", f"mem_reserved_mb_rank{r}", f"comm_bytes_est_rank{r}"]
        header = base_cols
        rows_buf = [] if rank == 0 else None

        tr_loader, va_loader, num_classes = build_cifar10_loaders(
            rank, world, batch_size, val_bs, num_workers=4, pin_memory=True
            )

        # Vision transformer
        model = SimpleViT(img_size=32, patch_size=4, in_chans=3,
                        embed_dim=512, num_layers=4, num_heads=16, mlp_ratio=8,
                        num_classes=num_classes).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

        flat0, shapes, idxs, params = flatten_params(model)
        d = flat0.numel()
        A_idx = build_shard_indices(d, world, rank, device)
        all_params = list(model.parameters())
        local_params = local_param_list(all_params, A_idx)

        r = int(cfg["CAT_RANK"])
        U = init_U(d, r, device) if r > 0 else None
        if U is not None and int(cfg["CAT_FP16_U"]) == 1:
            U = U.half().contiguous()
        est = {"U": U}
        ub = UBroadcaster(device=device)

        if rank == 0:
            print(f"[CAT] params: d={d:,} | repeat={repeat} | cfg={cfg}")

        g_full = torch.empty(d, device=device, dtype=torch.float32)
        g_hat  = torch.empty(d, device=device, dtype=torch.float32)
        global_step = 0

        for epoch in range(num_epochs):
            if hasattr(tr_loader, "sampler") and hasattr(tr_loader.sampler, "set_epoch"):
                tr_loader.sampler.set_epoch(epoch)
            model.train()

            for bidx, (data, target) in enumerate(tr_loader):
                it0 = time.time()
                data = data.to(device, non_blocking=True); target = target.to(device, non_blocking=True)

                # shard-only backward
                for p in all_params: p.requires_grad_(False)
                for p in local_params: p.requires_grad_(True)

                fw_t = time.time()
                out = model(data)
                loss = criterion(out, target)
                fw_time = time.time() - fw_t

                with torch.no_grad():
                    acc = (out.argmax(1) == target).float().mean().item()

                bw_t = time.time()
                grads_local = torch.autograd.grad(loss, local_params, allow_unused=True, retain_graph=False, create_graph=False)
                bw_time = time.time() - bw_t

                gA = pack_local_grad_slice(local_params, grads_local, A_idx, d, device)

                # sketches + solve + reconstruct
                if r > 0:
                    U_loc = est["U"].float(); U_A = U_loc[A_idx, :]
                    B_i = U_A.T @ U_A
                    b_i = U_A.T @ gA
                    B_i[~torch.isfinite(B_i)] = 0.0; b_i[~torch.isfinite(b_i)] = 0.0
                    dist.all_reduce(B_i); dist.all_reduce(b_i)
                    c = safe_solve_spd(B_i, b_i)
                    g_hat.copy_((est["U"].float() @ c).to(torch.float32))
                else:
                    g_hat.zero_()

                g_hat[~torch.isfinite(g_hat)] = 0.0
                g_full.copy_(g_hat); g_full[A_idx] = gA

                # load grad and step
                off = 0
                for p in all_params:
                    n = p.numel(); sl = g_full[off:off+n].view_as(p)
                    if p.grad is None: p.grad = sl.detach().clone()
                    else:              p.grad.copy_(sl)
                    off += n
                opt_t = time.time()
                optimizer.step()
                opt_time = time.time() - opt_t
                for p in all_params: p.requires_grad_(True)

                # estimator hygiene + chunked broadcast
                if rank == 0 and r > 0 and (global_step % int(cfg["REORTHO_EVERY"]) == 0):
                    est["U"] = orthonormalize_U(est["U"], int(cfg["CAT_FP16_U"]))
                broadcast_bytes = 0
                if r > 0 and (global_step >= int(cfg["CAT_WARMUP_STEPS"])) and (global_step % int(cfg["CAT_T_TRANSMIT"]) == 0):
                    ub.start(est["U"], d, r, int(cfg["CHUNK_R"]))
                if ub.pending:
                    broadcast_bytes = ub.finish_and_swap(est, int(cfg["CAT_FP16_U"]))

                # metrics
                torch.cuda.synchronize(device) # FIXME: This increases barrier time; investigate
                step_time = time.time() - it0
                samples = data.size(0)
                sps = samples / step_time if step_time > 0 else float('inf')

                torch.cuda.synchronize(device) # FIXME: This increases barrier time; investigate
                bar_t = time.time()
                dist.barrier(device_ids=[torch.cuda.current_device()])
                barrier_time = time.time() - bar_t

                peak_alloc = torch.cuda.max_memory_allocated(device) / (1024**2)
                peak_resv  = torch.cuda.max_memory_reserved(device) / (1024**2)
                torch.cuda.reset_peak_memory_stats(device)

                sketch_bytes = (r*r + r) * 4 if r > 0 else 0
                comm_bytes_est = sketch_bytes + (broadcast_bytes if broadcast_bytes else 0)

                local_stats = {"mem_mb": round(peak_alloc,2), "mem_reserved_mb": round(peak_resv,2), "comm_bytes_est": int(comm_bytes_est)}
                objs_stats = [None for _ in range(world)] if rank == 0 else None
                dist.gather_object(local_stats, object_gather_list=objs_stats, dst=0)

                if rank == 0 and rows_buf is not None:
                    row = OrderedDict(method="CAT", repeat=repeat)
                    _fill_meta(row, cfg, meta_cols)
                    row.update(dict(
                        phase="train", epoch=epoch, batch_idx=bidx, samples=samples, samples_per_sec=round(sps,3),
                        loss=float(loss.item()), train_acc=float(acc), val_loss="", val_acc="",
                        step_time_s=round(step_time,4), fw_time_s=round(fw_time,4), bw_time_s=round(bw_time,4),
                        opt_time_s=round(opt_time,4), barrier_time_s=round(barrier_time,4)
                    ))
                    for rr in range(world):
                        st = objs_stats[rr]
                        row[f"mem_mb_rank{rr}"] = st["mem_mb"]
                        row[f"mem_reserved_mb_rank{rr}"] = st["mem_reserved_mb"]
                        row[f"comm_bytes_est_rank{rr}"] = st["comm_bytes_est"]
                    rows_buf.append(dict(row))
                print(f"[CAT] epoch {epoch+1}/{num_epochs} val_loss {loss:.4f} val_acc {acc:.3f}")
                global_step += 1

            # validation (all ranks)
            dist.barrier(device_ids=[torch.cuda.current_device()])
            model.eval()
            v_loss_sum = torch.tensor(0.0, device=device); v_cnt = torch.tensor(0.0, device=device); v_cor = torch.tensor(0.0, device=device)
            with torch.no_grad():
                for vdata, vtarget in va_loader:
                    vdata=vdata.to(device, non_blocking=True); vtarget=vtarget.to(device, non_blocking=True)
                    vout=model(vdata); vloss=criterion(vout, vtarget)
                    v_loss_sum += vloss * vdata.size(0); v_cnt += vdata.size(0); v_cor += (vout.argmax(1)==vtarget).sum()
            dist.all_reduce(v_loss_sum); dist.all_reduce(v_cnt); dist.all_reduce(v_cor)
            vcount=int(v_cnt.item()); vloss=(v_loss_sum/max(vcount,1)).item(); vacc=(v_cor/max(vcount,1)).item()

            if rank == 0 and rows_buf is not None:
                row = OrderedDict(method="CAT", repeat=repeat)
                _fill_meta(row, cfg, meta_cols)
                row.update(dict(
                    phase="val", epoch=epoch, batch_idx="", samples=vcount, samples_per_sec="",
                    loss="", train_acc="", val_loss=float(vloss), val_acc=float(vacc),
                    step_time_s="", fw_time_s="", bw_time_s="", opt_time_s="", barrier_time_s=""
                ))
                for rr in range(world):
                    row[f"mem_mb_rank{rr}"] = ""
                    row[f"mem_reserved_mb_rank{rr}"] = ""
                    row[f"comm_bytes_est_rank{rr}"] = ""
                rows_buf.append(dict(row))
                print(f"[CAT] epoch {epoch+1}/{num_epochs} val_loss {vloss:.4f} val_acc {vacc:.3f}")

            dist.barrier(device_ids=[torch.cuda.current_device()])
            model.train()

        if dist.is_initialized(): 
            dist.barrier(device_ids=[torch.cuda.current_device()])
        cleanup()
        if rank == 0:
            return {"header": header, "rows": rows_buf}
        else:
            return {}
    return main()

# ==========================
# Parameter grid + run
# ==========================
def cat_param_grid(cfg: CATConfig):
    keys = ["CAT_RANK","CAT_T_TRANSMIT","CAT_WARMUP_STEPS","REORTHO_EVERY","CAT_FP16_U","CHUNK_R"]
    lists = [getattr(cfg, k) if isinstance(getattr(cfg, k), (list, tuple)) else [getattr(cfg, k)] for k in keys]
    for vals in itertools.product(*lists):
        d = dict(zip(keys, [int(v) for v in vals]))
        yield d

def cat_filename_for(cfg:dict, repeat:int):
    return f"CAT_r{cfg['CAT_RANK']}_T{cfg['CAT_T_TRANSMIT']}_W{cfg['CAT_WARMUP_STEPS']}_reo{cfg['REORTHO_EVERY']}_fp16{cfg['CAT_FP16_U']}_chunk{cfg['CHUNK_R']}_rep{repeat}.csv"

def fsdp_filename_for(repeat:int):
    return f"FSDP_rep{repeat}.csv"

# meta columns to persist in CSV rows
META_COLS = ["cfg_CAT_RANK","cfg_CAT_T_TRANSMIT","cfg_CAT_WARMUP_STEPS","cfg_REORTHO_EVERY","cfg_CAT_FP16_U","cfg_CHUNK_R"]

def cfg_to_meta(cfg:dict):
    return {
        "cfg_CAT_RANK": cfg["CAT_RANK"],
        "cfg_CAT_T_TRANSMIT": cfg["CAT_T_TRANSMIT"],
        "cfg_CAT_WARMUP_STEPS": cfg["CAT_WARMUP_STEPS"],
        "cfg_REORTHO_EVERY": cfg["REORTHO_EVERY"],
        "cfg_CAT_FP16_U": cfg["CAT_FP16_U"],
        "cfg_CHUNK_R": cfg["CHUNK_R"],
    }

# output directory
ts = time.strftime("%Y%m%d_%H%M%S")
exp_dir = f"{BASE_OUT_DIR}/{EXPERIMENT_NAME}_{ts}"
print(f"[driver] Output dir: {exp_dir}")
print(f"Available GPUs in cluster: {torch.cuda.device_count()}")

# Run loops
all_csv_paths = []

# FSDP repeats (baseline)
for rep in range(1, REPEATS+1):
    print(f"\n=== Running FSDP repeat {rep}/{REPEATS} ===")
    runner = TorchDistributor(num_processes=NUM_PROCESSES, local_mode=False, use_gpu=True)
    result = runner.run(lambda: fsdp_train_fn(EPOCHS, LR, WD, BATCH_SIZE, VAL_BS, rep, META_COLS))
    if "rows" in result:
        out_uri = f"{exp_dir}/{fsdp_filename_for(rep)}"
        _driver_write_csv(result["rows"], result["header"], out_uri)
        all_csv_paths.append(out_uri)
    else:
        print("[driver] FSDP returned no rows.")

# CAT grid × repeats
for cfg in cat_param_grid(CAT_CFG):
    for rep in range(1, REPEATS+1):
        print(f"\n=== Running CAT cfg={cfg} repeat {rep}/{REPEATS} ===")
        # env (not strictly necessary now, we pass args)
        runner = TorchDistributor(num_processes=NUM_PROCESSES, local_mode=False, use_gpu=True)
        meta_dict = cfg_to_meta(cfg)
        # capture cfg for closure
        result = runner.run(lambda cfg=cfg, rep=rep: cat_train_fn(EPOCHS, LR, WD, BATCH_SIZE, VAL_BS, rep, cfg, META_COLS))
        if "rows" in result:
            # inject meta columns if missing (safety)
            for row in result["rows"]:
                row.setdefault("method","CAT")
                row.setdefault("repeat", rep)
                for k,v in meta_dict.items():
                    row.setdefault(k, v)
            out_uri = f"{exp_dir}/{cat_filename_for(cfg, rep)}"
            _driver_write_csv(result["rows"], result["header"], out_uri)
            all_csv_paths.append(out_uri)
        else:
            print("[driver] CAT returned no rows.")

print(f"\n[driver] Wrote {len(all_csv_paths)} logs under {exp_dir}")

# ==========================
# Analysis grouped by CAT config (cfg_key) and FSDP method
# ==========================
from functools import reduce
from pyspark.sql import functions as F
from pyspark.sql.window import Window

def _infer_ranks(df):
    ranks = []
    for c in df.columns:
        if c.startswith("mem_mb_rank"):
            try: ranks.append(int(c.split("mem_mb_rank")[1]))
            except: pass
    return sorted(set(ranks))

def _cast_double(df, colname):
    return df.withColumn(colname, F.when(F.col(colname)=="", None).otherwise(F.col(colname)).cast("double"))

def _with_numeric_core(df):
    cols_double = ["samples_per_sec","loss","train_acc","val_loss","val_acc",
                   "step_time_s","fw_time_s","bw_time_s","opt_time_s","barrier_time_s"]
    for c in cols_double:
        if c in df.columns: df = _cast_double(df, c)
    for c in ["epoch","batch_idx","samples","repeat",
              "cfg_CAT_RANK","cfg_CAT_T_TRANSMIT","cfg_CAT_WARMUP_STEPS",
              "cfg_REORTHO_EVERY","cfg_CAT_FP16_U","cfg_CHUNK_R"]:
        if c in df.columns:
            df = df.withColumn(c, F.when(F.col(c)=="", None).otherwise(F.col(c)).cast("int"))
    return df

def _with_comm_mem(df, ranks):
    # total comm across ranks per row
    comm_cols = [F.coalesce(F.col(f"comm_bytes_est_rank{r}").cast("long"), F.lit(0)) for r in ranks]
    comm_total = reduce(lambda a,b: a+b, comm_cols) if comm_cols else F.lit(0)
    df = df.withColumn("comm_bytes_total", comm_total)

    # peak mem: take greatest across ranks
    def _greatest_safe(prefix):
        cols = [F.col(f"{prefix}{r}").cast("double") for r in ranks if f"{prefix}{r}" in df.columns]
        return F.greatest(*cols) if cols else F.lit(None)
    df = df.withColumn("mem_peak_mb", _greatest_safe("mem_mb_rank"))
    df = df.withColumn("mem_reserved_peak_mb", _greatest_safe("mem_reserved_mb_rank"))
    return df

def _step_metrics_only(df):
    return df.filter(F.col("phase")=="train")

def _make_cfg_key_cols(df):
    """
    Build a single cfg_key string for grouping the CAT configs,
    and 'FSDP' for the FSDP baseline.
    """
    # stringify CAT cfg parts with safe defaults
    key_str = F.concat_ws("_",
        F.concat(F.lit("r="),   F.coalesce(F.col("cfg_CAT_RANK"),          F.lit(-1))),
        F.concat(F.lit("T="),   F.coalesce(F.col("cfg_CAT_T_TRANSMIT"),    F.lit(-1))),
        F.concat(F.lit("W="),   F.coalesce(F.col("cfg_CAT_WARMUP_STEPS"),  F.lit(-1))),
        F.concat(F.lit("reo="), F.coalesce(F.col("cfg_REORTHO_EVERY"),     F.lit(-1))),
        F.concat(F.lit("fp16="),F.coalesce(F.col("cfg_CAT_FP16_U"),        F.lit(-1))),
        F.concat(F.lit("chunk="),F.coalesce(F.col("cfg_CHUNK_R"),          F.lit(-1)))
    )
    return (df
        .withColumn("cfg_key",
            F.when(F.col("method")=="CAT", key_str)
             .otherwise(F.lit("FSDP"))
        )
    )

def summarize_run(df_raw):
    """Summarize a single run (unique method + repeat + cfg_key)."""
    ranks = _infer_ranks(df_raw)
    df = _with_numeric_core(df_raw)
    df = _with_comm_mem(df, ranks)
    df = _make_cfg_key_cols(df)

    train = _step_metrics_only(df)
    train = train.withColumn(
        "bytes_per_sample",
        F.when(F.col("samples")>0, F.col("comm_bytes_total")/F.col("samples")).otherwise(None)
    )

    aggs = train.agg(
        F.count(F.lit(1)).alias("train_steps"),
        F.sum(F.coalesce(F.col("samples"), F.lit(0))).alias("samples_total"),
        F.avg("barrier_time_s").alias("barrier_s_mean"),
        F.expr("percentile_approx(barrier_time_s, 0.95)").alias("barrier_s_p95"),
        F.avg("comm_bytes_total").alias("comm_bytes_per_step_mean"),
        F.sum("comm_bytes_total").alias("comm_bytes_total_sum"),
        F.avg("bytes_per_sample").alias("bytes_per_sample_mean"),
        F.max("mem_peak_mb").alias("mem_peak_mb_max"),
        F.avg("mem_peak_mb").alias("mem_peak_mb_mean"),
        F.avg("samples_per_sec").alias("samples_per_sec_mean"),
        F.avg("step_time_s").alias("step_time_s_mean"),
        F.expr("percentile_approx(step_time_s, 0.95)").alias("step_time_s_p95"),
        F.expr("last(loss, true)").alias("train_loss_last")
    )

    val = df.filter(F.col("phase")=="val")
    val_agg = val.agg(
        F.expr("last(val_loss, true)").alias("val_loss_last"),
        F.expr("last(val_acc,  true)").alias("val_acc_last"),
        F.max("val_acc").alias("val_acc_best"),
        F.min("val_loss").alias("val_loss_best")
    )

    out = aggs.crossJoin(val_agg)

    # carry identifiers for grouping
    id_cols = ["method","repeat","cfg_key",
               "cfg_CAT_RANK","cfg_CAT_T_TRANSMIT","cfg_CAT_WARMUP_STEPS",
               "cfg_REORTHO_EVERY","cfg_CAT_FP16_U","cfg_CHUNK_R"]
    # ensure columns exist
    for c in id_cols:
        if c not in df.columns:
            df = df.withColumn(c, F.lit(None))
    id_df = df.select(*[F.first(c, ignorenulls=True).alias(c) for c in id_cols]).limit(1)
    out = out.crossJoin(id_df)

    out = (out
           .withColumn("comm_total_GB", F.col("comm_bytes_total_sum")/F.lit(1e9))
           .withColumn("comm_per_step_KB", F.col("comm_bytes_per_step_mean")/F.lit(1024.0))
          )
    return out

# ----- Read & identify runs -----
all_df = spark.read.csv(f"{exp_dir}/*.csv", header=True)
# Build a run key that distinguishes repeats *and* cfg_key
# (cfg_key comes from summarize_run, but we still split by the raw cfg columns here)
run_key = ["method","repeat",
           "cfg_CAT_RANK","cfg_CAT_T_TRANSMIT","cfg_CAT_WARMUP_STEPS",
           "cfg_REORTHO_EVERY","cfg_CAT_FP16_U","cfg_CHUNK_R"]

distinct_runs = all_df.select(*run_key).dropDuplicates()

def summarize_all_runs(df):
    keys = [tuple(r[c] for c in run_key) for r in distinct_runs.collect()]
    summaries = None
    for key in keys:
        cond = None
        for c, v in zip(run_key, key):
            cond = (F.col(c).eqNullSafe(v) if cond is None else (cond & F.col(c).eqNullSafe(v)))
        sub = all_df.filter(cond)
        s = summarize_run(sub)
        # Stamp the raw key back (s already has method/repeat via summarize_run, but keep consistent)
        for c, v in zip(run_key, key):
            s = s.withColumn(c, F.lit(v))
        summaries = s if summaries is None else summaries.unionByName(s, allowMissingColumns=True)
    return summaries

per_run = summarize_all_runs(all_df).cache()

# ----- Aggregate across repeats, grouped by (method, cfg_key) -----
group_cols = ["method","cfg_key"]
metric_cols = [
    "barrier_s_mean","barrier_s_p95",
    "comm_total_GB","comm_per_step_KB","bytes_per_sample_mean",
    "mem_peak_mb_max","mem_peak_mb_mean",
    "samples_per_sec_mean","step_time_s_mean","step_time_s_p95",
    "val_acc_best","val_loss_best","val_acc_last","val_loss_last","train_loss_last"
]

agg_exprs_mean = [F.avg(c).alias(f"{c}_mean") for c in metric_cols]
agg_exprs_std  = [F.stddev_samp(c).alias(f"{c}_std") for c in metric_cols]
agg_exprs = agg_exprs_mean + agg_exprs_std + [F.countDistinct("repeat").alias("repeats")]

summary = (per_run
           .groupBy(*group_cols)
           .agg(*agg_exprs,
                # also keep a representative copy of cfg columns for CAT groups (FSDP will be null)
                F.first("cfg_CAT_RANK", ignorenulls=True).alias("cfg_CAT_RANK"),
                F.first("cfg_CAT_T_TRANSMIT", ignorenulls=True).alias("cfg_CAT_T_TRANSMIT"),
                F.first("cfg_CAT_WARMUP_STEPS", ignorenulls=True).alias("cfg_CAT_WARMUP_STEPS"),
                F.first("cfg_REORTHO_EVERY", ignorenulls=True).alias("cfg_REORTHO_EVERY"),
                F.first("cfg_CAT_FP16_U", ignorenulls=True).alias("cfg_CAT_FP16_U"),
                F.first("cfg_CHUNK_R", ignorenulls=True).alias("cfg_CHUNK_R"),
           )
           .orderBy("method","cfg_key")
          )

print(f"\n[driver] Aggregated across repeats (grouped by method + cfg_key). Output dir: {exp_dir}")
try:
    display(summary)
except:
    summary.show(truncate=False)