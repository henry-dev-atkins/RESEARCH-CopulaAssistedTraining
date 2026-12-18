"""Audit native backward acquisition on identical models; export separate traces.

Run on the target CUDA GPU before interpreting a performance sweep. This is a
correctness/operator audit, not a time-to-quality benchmark or hardware-FLOP count.
"""
import argparse
import copy
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/backward_audit"))
    parser.add_argument("--active-fraction", type=float, default=0.5)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    args = parser.parse_args(argv)
    import torch
    from nanochat.cat import CATConfig, CATController
    from nanochat.gpt import GPT, GPTConfig
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for a CUDA audit; no automatic CPU fallback")
    if not 0 < args.active_fraction < 1:
        raise ValueError("Audit active fraction must be strictly between zero and one")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(888)
    torch.set_num_threads(1)
    base = GPT(GPTConfig(vocab_size=257, sequence_len=32, n_layer=2, n_embd=64,
                         n_head=2, n_kv_head=2)).to(args.device)
    base.init_weights()
    x = torch.randint(0, 257, (2, 32), device=args.device)
    y = torch.randint(0, 257, (2, 32), device=args.device)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if args.device == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    outputs, gradients = {}, {}
    for label, fraction in (("dense", None), ("all_active", 1.0), ("sparse", args.active_fraction)):
        model = copy.deepcopy(base)
        cat = None if fraction is None else CATController(model, CATConfig(
            method="zero", active_fraction=fraction, warmup_steps=0, refresh_interval=0,
            selector="cyclic", seed=1))

        def backward_once():
            model.zero_grad(set_to_none=True)
            if cat:
                cat.begin_step(0)
            with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.dtype == "bfloat16"):
                loss = model(x, y)
            with torch.profiler.record_function("gradient_acquisition"):
                loss.backward()
            if args.device == "cuda":
                torch.cuda.synchronize()
            return loss

        for _ in range(2):
            backward_once()
            if cat:
                cat.abort_step()
        with torch.profiler.profile(activities=activities, record_shapes=True, with_flops=True) as profile:
            loss = backward_once()
        inactive = tuple(cat.inactive_names) if cat else ()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        gradients[label] = grads
        if inactive and any(dict(model.named_parameters())[n].grad is not None for n in inactive):
            raise AssertionError("Inactive gradients materialized during backward")
        if label == "sparse" and not inactive:
            raise AssertionError("Chosen fraction did not omit a weight matrix")
        operators = [{"op": event.key, "calls": event.count, "input_shapes": event.input_shapes,
                      "estimated_flops": event.flops}
                     for event in profile.key_averages(group_by_input_shape=True)
                     if event.key in {"aten::mm", "aten::bmm", "aten::addmm"}]
        profile.export_chrome_trace(str(args.out_dir / f"{label}.trace.json"))
        outputs[label] = {"loss": float(loss.item()), "inactive_names": list(inactive), "operators": operators,
                          "gemm_calls": sum(event["calls"] for event in operators),
                          "dense_guard_passed": True}
        if cat:
            cat.abort_step()
    tolerance = 0.03 if args.dtype == "bfloat16" else 2e-5
    for label in ("all_active", "sparse"):
        for name, grad in gradients[label].items():
            torch.testing.assert_close(grad, gradients["dense"][name], rtol=tolerance, atol=tolerance * 0.01)
    if gradients["all_active"].keys() != gradients["dense"].keys():
        raise AssertionError("All-active backward omitted parameters")
    dense_calls, sparse_calls = outputs["dense"]["gemm_calls"], outputs["sparse"]["gemm_calls"]
    if sparse_calls >= dense_calls:
        raise AssertionError("Profiler did not observe fewer GEMM calls; inspect the traces")
    result = {"passed": True, "device": args.device, "dtype": args.dtype, "torch": torch.__version__,
              "all_active_gradient_parity": True, "active_coordinate_gradient_parity": True,
              "operator_omission_observed": True, "gpu_verified": args.device == "cuda", "runs": outputs,
              "note": "Uncheckpointed tiny architecture/operator audit only. Profiler FLOPs are estimates; "
                      "traces do not establish speedups on a production configuration. Run unprofiled sweeps separately."}
    (args.out_dir / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    main()
