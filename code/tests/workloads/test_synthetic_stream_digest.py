"""Host checks for factual Gaussian stream and covariance identity."""

import hashlib
import math
import struct
from types import SimpleNamespace

import pytest

from experiments.workloads import synthetic

LAWS = ("variance_only", "quadratic_rank4", "weak_toeplitz")


def stream_reference(batches):
    """Hash ordered generated FP32 values with explicit dimensions."""
    data = b"cat_synthetic_stream_fp32_le_v1\0" + struct.pack("<QQ", 64, len(batches))
    data += b"".join(struct.pack("<64f", *batch.gradient.tolist()) for batch in batches)
    return hashlib.sha256(data).hexdigest()


def covariance_reference(law):
    """Construct the specified covariance independently from its equations."""
    result = []
    for i in range(64):
        for j in range(64):
            if law == "variance_only":
                value = 0.25 + 3.75 * i / 63 if i == j else 0.0
            elif law == "quadratic_rank4":
                value = sum((0.5 * math.cos((i + 1) * (k + 1) * math.pi / 65)) *
                            (0.5 * math.cos((j + 1) * (k + 1) * math.pi / 65))
                            for k in range(4)) + (0.01 if i == j else 0.0)
            else:
                value = 0.2 ** abs(i - j)
            result.append(value)
    return result


@pytest.mark.parametrize("law", LAWS)
def test_generated_stream_digest_matches_ordered_batches(law):
    """The digest represents the actual generated vectors in order."""
    batches = tuple(synthetic.generate_gradient(root_seed=7, step=i, law=law) for i in range(4))
    assert synthetic._generated_stream_digest(batches) == stream_reference(batches)


@pytest.mark.parametrize("law", LAWS)
def test_generated_stream_digest_changes_with_values_seed_order_and_horizon(law):
    """Each material change to the input stream changes its identity."""
    batches = tuple(synthetic.generate_gradient(root_seed=7, step=i, law=law) for i in range(2304))
    changed = batches[0].gradient.clone()
    changed[0] += 1
    modified = (synthetic.GeneratedGradientBatch(0, changed, law), *batches[1:257])
    seed = tuple(synthetic.generate_gradient(root_seed=8, step=i, law=law) for i in range(257))
    prefix = batches[:257]
    digest = synthetic._generated_stream_digest(prefix)
    assert digest == stream_reference(prefix)
    assert digest != synthetic._generated_stream_digest(modified)
    assert digest != synthetic._generated_stream_digest(seed)
    assert digest != synthetic._generated_stream_digest(tuple(reversed(prefix)))
    assert digest != synthetic._generated_stream_digest(batches)


@pytest.mark.parametrize("law", LAWS)
def test_generated_covariance_digest_matches_analytic_matrix(law):
    """The digest describes the known-law matrix, not its descriptor."""
    values = covariance_reference(law)
    encoded = b"cat_synthetic_covariance_fp64_le_v1\0" + struct.pack("<QQ", 64, 64)
    encoded += struct.pack("<4096d", *values)
    assert synthetic._generated_covariance_digest(law) == hashlib.sha256(encoded).hexdigest()


@pytest.mark.parametrize("protocol,law", [("synthetic_gradient_variance", "variance_only"),
    ("synthetic_gradient_quadratic", "quadratic_rank4"), ("synthetic_gradient_toeplitz", "weak_toeplitz")])
def test_workload_metadata_identifies_its_generated_batches(monkeypatch, protocol, law):
    """The workload publishes the identity of its own bounded input sequence."""
    config = SimpleNamespace(experiment=SimpleNamespace(seed=7, device="cuda"),
                             use_case=SimpleNamespace(protocol_id=protocol),
                             training={"max_steps": 257, "learning_rate": 0.01}, cat=None)
    monkeypatch.setattr(synthetic, "_require_cuda_config", lambda _: None)
    monkeypatch.setattr(synthetic, "_torch_device", lambda _: synthetic.torch.device("cpu"))
    workload = synthetic.build_generated_gradient_workload(config)
    assert workload.metadata["generator_stream_digest"] == stream_reference(workload.train_loader)
    assert workload.metadata["generator_stream_steps"] == 257
    assert workload.metadata["generator_law"] == law
    assert workload.metadata["generator_stream_encoding"] == "cat_synthetic_stream_fp32_le_v1"
    assert workload.metadata["generator_covariance_digest"] == synthetic._generated_covariance_digest(law)
    assert workload.metadata["generator_covariance_encoding"] == "cat_synthetic_covariance_fp64_le_v1"


@pytest.mark.parametrize("protocol", ["synthetic_gradient_variance", "synthetic_gradient_quadratic", "synthetic_gradient_toeplitz"])
def test_generated_stream_is_shared_across_estimator_conditions(monkeypatch, protocol):
    """Changing the estimator does not change the generated input stream."""
    config = SimpleNamespace(experiment=SimpleNamespace(seed=7, device="cuda"),
                             use_case=SimpleNamespace(protocol_id=protocol),
                             training={"max_steps": 257, "learning_rate": 0.01}, cat=None)
    monkeypatch.setattr(synthetic, "_require_cuda_config", lambda _: None)
    monkeypatch.setattr(synthetic, "_torch_device", lambda _: synthetic.torch.device("cpu"))
    monkeypatch.setattr(synthetic, "build_public_cat_step", lambda **_: SimpleNamespace(optimiser=object()))
    monkeypatch.setattr(synthetic, "_model_applier_provenance", lambda *_: {})
    control = synthetic.build_generated_gradient_workload(config)
    config.cat = SimpleNamespace(estimator={"name": "zero"})
    zero = synthetic.build_generated_gradient_workload(config)
    config.cat = SimpleNamespace(estimator={"name": "history_svd_ridge"})
    history = synthetic.build_generated_gradient_workload(config)
    assert control.metadata["generator_stream_digest"] == zero.metadata["generator_stream_digest"]
    assert control.metadata["generator_stream_digest"] == history.metadata["generator_stream_digest"]
    assert stream_reference(control.train_loader) == stream_reference(history.train_loader)
