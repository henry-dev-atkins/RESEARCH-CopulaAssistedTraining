"""
Emulator module for Distributed Training and Mixture of Experts (MoE).

This module provides the EmulatorContext class to manage the emulation of
Distributed Training and MoE scenarios on a single GPU.
"""

from typing import Dict, Any, Optional, Tuple, List
import time
import math
import random

class EmulatorContext:
    """
    Context manager for Distributed Training and MoE emulation.

    This class handles the emulation of communication, memory, and timing
    metrics for Distributed Training and Mixture of Experts (MoE) scenarios.

    It implements: start_step, before_step, record_active_set, after_step,
    finalize_step, and small helpers to partition parameters into shards or
    experts for MoE routing.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the emulator context with the given configuration.

        Args:
            config: Dictionary containing emulator configuration. The config
                    can contain either a 'distributed' block, a 'moe' block,
                    or both. Example (distributed):
                    { 'distributed': { 'N_vw': 4, 'ZeRO_mode': 'ZeRO-2',
                                       'latency': 0.0001, 'bandwidth': 1e9,
                                       'overlap_compute_pct': 0.5 } }
        """
        self.config = config or {}
        # Support both nested and flat config formats. If top-level keys for
        # distributed emulator are present (latency/bandwidth/N_vw/etc), use
        # them as the distributed block for backward compatibility.
        if 'distributed' not in self.config and any(k in self.config for k in ('latency', 'bandwidth', 'N_vw', 'ZeRO_mode', 'overlap_compute_pct')):
            # Map known flat keys into the distributed block
            self.config['distributed'] = {
                'N_vw': self.config.get('N_vw', self.config.get('num_virtual_workers', 1)),
                'ZeRO_mode': self.config.get('ZeRO_mode', self.config.get('zero_stage', 'ZeRO-2')),
                'latency': self.config.get('latency', self.config.get('latency_s', 0.0)),
                'bandwidth': self.config.get('bandwidth', self.config.get('bandwidth_bytes_per_s', 1e9)),
                'overlap_compute_pct': self.config.get('overlap_compute_pct', self.config.get('comm_overlap_compute_pct', 0.0)),
                'staleness_K': self.config.get('staleness_K', self.config.get('staleness', 1))
            }
        # Default distributed config
        dist_cfg = self.config.get("distributed") or {}
        self.mode = "disabled"
        if dist_cfg:
            self.mode = "distributed"
        moe_cfg = self.config.get("moe") or {}
        if moe_cfg:
            # prefer explicit moe mode when present
            self.mode = "moe"

        # Distributed parameters
        self.N_vw = int(dist_cfg.get("N_vw", 1))
        self.zero_stage = dist_cfg.get("ZeRO_mode", "ZeRO-2")
        # latency is stored in seconds
        self.latency = float(dist_cfg.get("latency", 0.0))
        # bandwidth in bytes/sec
        self.bandwidth = float(dist_cfg.get("bandwidth", 1e9))
        # overlap percent can be given as 0-1 or 0-100; normalize to 0-1
        overlap = dist_cfg.get("overlap_compute_pct", 0.0)
        self.overlap_compute_pct = (overlap / 100.0) if overlap > 1.0 else float(overlap)

        # MoE parameters
        self.router_type = moe_cfg.get("router", "top-1")
        self.capacity_factor = float(moe_cfg.get("capacity_factor", 1.0))
        self.num_experts = int(moe_cfg.get("num_experts", 1))
        self.staleness = int(moe_cfg.get("staleness", 1))
        # MoE drop/overflow policy
        self.drop_policy = moe_cfg.get('drop_policy', 'drop')
        # Communication model coefficients (tunable)
        # c_g, c_p for ZeRO-3 gather/scatter coefficients; alpha for ZeRO-2 optimizer-state factor
        comm_cfg = dist_cfg.get('comm_coeffs', {}) if isinstance(dist_cfg, dict) else {}
        # Calibrated defaults: slight overhead for gather phase, parameter fetch cost nominal
        self._c_g = float(comm_cfg.get('c_g', 1.2))
        self._c_p = float(comm_cfg.get('c_p', 1.0))
        self._alpha = float(comm_cfg.get('alpha', 1.0))
        # messages baseline factor per collective phase
        self._msgs_per_shard = int(dist_cfg.get('msgs_per_shard', 1))

        # Internal per-step accumulators
        self._bytes_sent = 0
        self._bytes_recv = 0
        self._msgs = 0
        self._active_param_count = 0
        self._total_params = 0
        self._last_comm_time_raw = 0.0
        # step counter for staleness handling
        self._step_counter = 0
        self._staleness_K = int(dist_cfg.get('staleness_K', 1))

        # Expert parameter partitioning cache (expert -> (start_idx, end_idx))
        self._expert_param_ranges = []

    def start_step(self, step_ctx: Optional[Dict[str, Any]] = None):
        """Start a new step. Reset per-step accumulators."""
        self._bytes_sent = 0
        self._bytes_recv = 0
        self._msgs = 0
        self._active_param_count = 0
        self._last_comm_time_raw = 0.0
        if step_ctx:
            # Allow passing batch_size or other metadata if desired
            self._step_ctx = step_ctx
        else:
            self._step_ctx = {}
        # increment step counter each time we start a step
        self._step_counter += 1

    def before_step(self):
        """Perform any setup required before a training step.

        This method intentionally does not sleep; sleeping for communication
        is done in finalize_step to account for compute/comm overlap.
        """
        # noop for now
        return

    def record_active_set(self, active_param_count: int, total_params: int, dtype_bytes: int = 4):
        """Record the active set size for this step and compute comm estimates.

        Args:
            active_param_count: Number of parameters that received a real backward
                                 (|A_t| in PRD).
            total_params: Total trainable parameter count d.
            dtype_bytes: Bytes per parameter element (4 for FP32, 2 for BF16).

        This method updates internal accumulators (_bytes_sent/_bytes_recv/_msgs)
        according to a simple model described in the PRD (DP/ZeRO-2/ZeRO-3/MoE).
        """
        self._active_param_count = int(active_param_count)
        self._total_params = int(total_params)

        # Partition parameters among virtual workers / experts
        shard_sizes = self._partition_into_shards(self._total_params, self.N_vw)

        if self.mode == "moe":
            # For MoE, assume routed experts define active_param_count and behave like DP for routed set
            bytes_sent, bytes_recv, msgs = self.bytes_for_step(a_count=self._active_param_count, dtype_bytes=dtype_bytes, mode='moe', shard_sizes=shard_sizes)
        elif self.mode == "distributed":
            bytes_sent, bytes_recv, msgs = self.bytes_for_step(a_count=self._active_param_count, dtype_bytes=dtype_bytes, mode='distributed', shard_sizes=shard_sizes)
        else:
            bytes_sent, bytes_recv, msgs = 0, 0, 0

        # Accumulate
        self._bytes_sent += int(bytes_sent)
        self._bytes_recv += int(bytes_recv)
        self._msgs += int(msgs)

        # Record which shards are active (coarse): any shard owning >=1 active param
        self._active_shards = self._shards_for_active(self._active_param_count, shard_sizes)

    def bytes_for_step(self, a_count: int, dtype_bytes: int = 4, mode: str = 'distributed', shard_sizes: Optional[List[int]] = None) -> Tuple[int, int, int]:
        """Compute bytes sent/recv and message count for a step.

        Returns (bytes_sent, bytes_recv, messages).
        """
        if shard_sizes is None:
            shard_sizes = self._partition_into_shards(self._total_params, self.N_vw)

        B = int(dtype_bytes)
        a = int(a_count)

        if mode == 'moe':
            # MoE: dominated by routed experts; model as DP-like all-gather over routed params
            # Apply capacity factor: if capacity_factor < 1, effective active params may be reduced
            effective_a = a
            if self.capacity_factor < 1.0:
                effective_a = int(self.capacity_factor * a)
            bytes_est = 2 * B * effective_a
            msgs = max(1, len([s for s in shard_sizes if s > 0]))
            # If staleness in effect (dependence not refreshed), scale bytes to emulate reduced comm
            if self._staleness_K > 1 and (self._step_counter % self._staleness_K) != 0:
                bytes_est = int(bytes_est * 0.5)
            return bytes_est, bytes_est, msgs

        # Distributed modes
        zs = str(self.zero_stage).lower()
        if '3' in zs:
            # ZeRO-3: fully sharded; include gather+param fetch costs
            bytes_est = int((self._c_g + self._c_p) * B * a)
            # messages proportional to number of shards involved
            active_shards = len([s for s in shard_sizes if s > 0])
            msgs = max(1, active_shards * self._msgs_per_shard)
            if self._staleness_K > 1 and (self._step_counter % self._staleness_K) != 0:
                bytes_est = int(bytes_est * 0.5)
        elif '2' in zs:
            # ZeRO-2 approximate: gradients + optimizer-state exchanges
            bytes_est = int(B * (a + self._alpha * a))
            active_shards = len([s for s in shard_sizes if s > 0])
            msgs = max(1, active_shards * self._msgs_per_shard)
            if self._staleness_K > 1 and (self._step_counter % self._staleness_K) != 0:
                bytes_est = int(bytes_est * 0.7)
        else:
            # DP-like
            bytes_est = int(2 * B * a)
            msgs = 1

        return bytes_est, bytes_est, msgs

    def after_step(self):
        """Perform any post-step emulation actions.

        Keep this lightweight; actual comm-time injection occurs in finalize_step
        where compute/comm overlap is accounted for.
        """
        return

    def finalize_step(self, compute_time_s: float = 0.0) -> Dict[str, Any]:
        """Finalize this step: compute comm time (raw and effective) and return
        a dict of metrics suitable for `MetricsTracker.record_emulator_metrics()`.

        Args:
            compute_time_s: Measured compute-only time for this step (s).

        Returns:
            Dict with keys: mem_bytes_sent_per_step, mem_bytes_recv_per_step,
            comm_messages_per_step, comm_overlap_compute_pct, time_wall_clock_communication
        """
        # Compute raw comm time: latency * msgs + bytes / bandwidth
        msgs = int(self._msgs)
        bytes_total = int(self._bytes_sent + self._bytes_recv)
        comm_time_raw = self.latency * msgs + (bytes_total / max(1.0, self.bandwidth))
        self._last_comm_time_raw = comm_time_raw

    # Effective comm time after overlap
        comm_time_effective = comm_time_raw * (1.0 - self.overlap_compute_pct)

        # Optionally inject wall-clock sleep to emulate comm time not overlapped by compute
        if comm_time_effective > 0:
            # Sleep for the non-overlapped portion
            time.sleep(comm_time_effective)

        # Total/system-level metrics (sum across virtual workers / experts)
        metrics = {
            'mem_bytes_sent_per_step': self._bytes_sent,
            'mem_bytes_recv_per_step': self._bytes_recv,
            'comm_messages_per_step': self._msgs,
            'comm_overlap_compute_pct': self.overlap_compute_pct,
            'time_wall_clock_communication': comm_time_effective
        }

        # Per-worker (average) metrics: useful when you want a per-virtual-worker view
        vw = max(1, int(self.N_vw))
        # Keep per-worker fields as floats to represent averages (may be fractional)
        metrics['mem_bytes_sent_per_worker'] = float(self._bytes_sent) / vw
        metrics['mem_bytes_recv_per_worker'] = float(self._bytes_recv) / vw
        metrics['comm_messages_per_worker'] = float(self._msgs) / vw

        # Add staleness/dependence refresh info
        dependence_refreshed = (self._step_counter % max(1, self._staleness_K) == 0)
        metrics['dependence_refreshed'] = dependence_refreshed

        # Reset per-step accumulators (start_step should also be called by caller)
        return metrics

    # --- Simple MoE helpers ---
    def _init_expert_ranges(self, total_params: int):
        """Partition parameter index space evenly among experts."""
        if self._expert_param_ranges and sum(r[1]-r[0] for r in self._expert_param_ranges) == total_params:
            return
        self._expert_param_ranges = []
        base = 0
        for i in range(self.num_experts):
            # last expert takes remainder
            if i == self.num_experts - 1:
                end = total_params
            else:
                chunk = total_params // self.num_experts
                end = base + chunk
            self._expert_param_ranges.append((base, end))
            base = end

    def _partition_into_shards(self, total_params: int, n_shards: int) -> List[int]:
        """Return list of parameter counts per shard partitioning total_params into n_shards as evenly as possible."""
        if n_shards <= 1:
            return [total_params]
        base = total_params // n_shards
        sizes = [base] * n_shards
        rem = total_params - base * n_shards
        i = 0
        while rem > 0:
            sizes[i] += 1
            rem -= 1
            i = (i + 1) % n_shards
        return sizes

    def _shards_for_active(self, active_param_count: int, shard_sizes: List[int]) -> List[int]:
        """Return indices of shards that own any of the first active_param_count parameters (simple contiguous mapping)."""
        if active_param_count <= 0:
            return []
        indices = []
        cum = 0
        for i, s in enumerate(shard_sizes):
            if cum >= active_param_count:
                break
            # This shard owns range [cum, cum+s)
            if cum + s > 0 and cum < active_param_count:
                indices.append(i)
            cum += s
        return indices

    def route(self, batch_metadata: Optional[Dict[str, Any]] = None, top_k: Optional[int] = None, total_params: Optional[int] = None) -> List[int]:
        """Route a batch to experts and return active parameter ids count.

        This is a very small toy router used for experiments. It does not change
        model internals; it only selects which expert parameter ranges are 'active'.

        Args:
            batch_metadata: Optional dict (may contain 'batch_size').
            top_k: override for top-k selection.
            total_params: total trainable parameters (required to map experts to params)

        Returns:
            List of active parameter indices (as integer positions). For efficiency
            we return the count instead of actual ids in common flows.
        """
        if total_params is None:
            raise ValueError("route() requires total_params to map experts to parameter ranges")
        self._init_expert_ranges(total_params)
        if top_k is None:
            if self.router_type.startswith("top-2") or self.router_type == "top-2":
                top_k = 2
            else:
                top_k = 1

        # Simple deterministic routing: pick top_k experts by hashing batch_size and time
        batch_size = int(batch_metadata.get('batch_size', 1)) if batch_metadata else 1
        seed = (batch_size + int(time.time()))
        random.seed(seed)
        expert_indices = random.sample(range(self.num_experts), k=min(top_k, self.num_experts))

        # Compute active param count as sum of expert param counts
        active_param_count = 0
        # Enforce capacity_factor: each expert can only accept up to capacity_factor * (expert_size)
        final_experts = []
        for ei in expert_indices:
            s, e = self._expert_param_ranges[ei]
            expert_size = e - s
            cap = int(self.capacity_factor * expert_size)
            if cap <= 0:
                continue
            final_experts.append((ei, cap, expert_size))

        # Apply drop policy: if capacity truncates top_k selection, drop or trim experts
        active_param_count = 0
        if self.drop_policy == 'drop':
            # If after capacity enforcement there are fewer experts, we drop overflow
            for ei, cap, expert_size in final_experts:
                active_param_count += min(cap, expert_size)
            expert_indices = [ei for ei, _, _ in final_experts]
        else:
            # Default: allow overflow by clipping to capacity
            for ei, cap, expert_size in final_experts:
                active_param_count += min(cap, expert_size)
            expert_indices = [ei for ei, _, _ in final_experts]

        return expert_indices, active_param_count


class DistributedEmulator:
    """
    Emulator for Distributed Training scenarios.
    """
    def __init__(self, N_vw: int = 1, ZeRO_mode: str = "ZeRO-2", latency: float = 0.0, bandwidth: float = 1e9, overlap_compute_pct: float = 0.0):
        self.N_vw = int(N_vw)  # Number of virtual workers
        self.ZeRO_mode = ZeRO_mode  # ZeRO mode (e.g., ZeRO-2, ZeRO-3)
        self.latency = float(latency)  # Latency in seconds
        self.bandwidth = float(bandwidth)  # Bandwidth in bytes/second
        self.overlap_compute_pct = (overlap_compute_pct / 100.0) if overlap_compute_pct > 1.0 else float(overlap_compute_pct)

    def emulate_step(self, bytes_transferred: int):
        """Simulate a training step with communication overhead."""
        comm_time = bytes_transferred / max(1.0, self.bandwidth) + self.latency
        time.sleep(comm_time * (1 - self.overlap_compute_pct))


class MoEEmulator:
    """
    Emulator for Mixture of Experts (MoE) scenarios.
    """
    def __init__(self, router: str = "top-1", capacity_factor: float = 1.0, num_experts: int = 1, staleness: int = 1):
        self.router = router  # Routing strategy (e.g., top-1, top-2)
        self.capacity_factor = float(capacity_factor)  # Capacity factor for routing
        self.num_experts = int(num_experts)  # Number of experts
        self.staleness = int(staleness)  # Staleness parameter

    def route(self, inputs):
        """Simulate routing of inputs to experts. Placeholder kept for compatibility."""
        # Placeholder for routing logic
        return []

    def emulate_step(self):
        """Simulate a training step for MoE. Placeholder for compatibility."""
        pass