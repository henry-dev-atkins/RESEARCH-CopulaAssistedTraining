"""Host checks for trainable-only geometry and its optimiser owners."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.config import load_and_validate_config
from experiments.workloads import _reference


def _model() -> nn.Module:
    """Build interleaved frozen parameters and two independently tied weights."""

    model = nn.Module()
    model.frozen_first = nn.Linear(2, 2, bias=False)
    model.frozen_first.requires_grad_(False)
    model.first = nn.Linear(3, 2, bias=False)
    model.first_alias = nn.Linear(3, 2, bias=False)
    model.first_alias.weight = model.first.weight
    model.frozen_middle = nn.Linear(2, 2, bias=False)
    model.frozen_middle.requires_grad_(False)
    model.second = nn.Linear(2, 1, bias=False)
    return model


def _config():
    """Load an existing valid ordinary config without opening dataset files."""

    return load_and_validate_config(
        "configs/test-suite/linear_mnist/baseline_torch/experiment.toml"
    )


def test_frozen_interleaving_has_contiguous_managed_geometry() -> None:
    """Frozen and tied views do not consume managed coordinates."""

    model = _model()
    membership = _reference.explicit_parameter_group_membership(model)
    entries, spans, by_name, total = _reference.trainable_spans(
        model, "frozen-control", membership
    )

    assert tuple(entry.name for entry in entries) == ("first.weight", "second.weight")
    assert tuple((span.start, span.stop) for span in spans) == ((0, 6), (6, 8))
    assert tuple(by_name) == ("first.weight", "second.weight")
    assert total == 8
    assert entries[0].aliases == ("first_alias.weight",)
    assert entries[1].aliases == ()
    assert tuple(entry.parameter_group for entry in entries) == ("decay", "decay")

    geometry = _reference._baseline_geometry(model, _config())
    assert geometry.total_coordinates == 8
    assert tuple(geometry.trainable_indices) == tuple(range(8))
    assert _reference.full_active_segment_descriptor(geometry, device="cpu").tolist() == [
        [0, 6], [6, 2]
    ]
    projected, records = _reference.decay_parameter_projection(geometry, "all_trainable")
    assert projected == (True, True)
    assert records == (("first.weight", 1.0), ("second.weight", 1.0))


def test_frozen_geometry_reference_and_pinned_provenance() -> None:
    """Both real optimiser owners bind the same trainable-only offsets."""

    model = _model()
    config = _config()
    geometry = _reference._baseline_geometry(model, config)
    reference = _reference.ReferenceOptimiser(model, geometry, config, steps_per_epoch=1)
    reference_record = _reference._model_reference_provenance(model, reference)

    options = _reference.optimizer_options(config)
    pinned, tag, spans = _reference.build_dense_optimiser(model, geometry, config, options)
    membership, _ = _reference.decay_parameter_projection(geometry, options.weight_decay_scope)
    pinned_record = _reference._model_pinned_provenance(model, pinned, spans, options, membership)
    expected = [("first.weight", 0, 6), ("second.weight", 6, 8)]
    for record in (reference_record, pinned_record):
        assert [(item["name"], item["offset_start"], item["offset_end"])
                for item in record["parameters"]] == expected
        assert record["parameters"][0]["aliases"] == ["first_alias.weight"]
        assert record["parameters"][1]["aliases"] == []
        assert [name for group in record["groups"] for name in group["members"]] == [
            "first.weight", "second.weight"
        ]
    assert tag == "torch_pinned_optimiser_v1"
    assert tuple(pinned.cat_parameter_names) == ("first.weight", "second.weight")
    assert all(parameter not in pinned.state for parameter in model.frozen_first.parameters())
    assert all(parameter not in pinned.state for parameter in model.frozen_middle.parameters())


def test_frozen_geometry_tied_after_earlier_alias() -> None:
    """A later tie keeps the first owner's role after frozen and alias entries."""

    model = _model()
    model.second_alias = nn.Linear(2, 1, bias=False)
    model.second_alias.weight = model.second.weight
    membership = _reference.explicit_parameter_group_membership(model)
    entries, _, _, _ = _reference.trainable_spans(model, "frozen-control", membership)
    assert tuple(entry.name for entry in entries) == ("first.weight", "second.weight")
    assert entries[0].aliases == ("first_alias.weight",)
    assert entries[1].aliases == ("second_alias.weight",)


@pytest.mark.parametrize("case", ("partial_overlap", "frozen_alias", "conflicting_roles", "empty"))
def test_frozen_geometry_alias_and_overlap_rules(case: str) -> None:
    """Invalid shared storage, conflicting roles and an empty domain fail setup."""

    model = nn.Module()
    if case == "empty":
        model.first = nn.Parameter(torch.ones(2), requires_grad=False)
        membership = (False,)
    elif case == "conflicting_roles":
        model.first = nn.Parameter(torch.ones(2))
        model.alias = model.first
        membership = (True, False)
    else:
        storage = torch.ones(4)
        model.first = nn.Parameter(storage[:3])
        if case == "partial_overlap":
            model.second = nn.Parameter(storage[1:])
        else:
            model.second = nn.Parameter(storage[:3], requires_grad=False)
        membership = (True, True)
    with pytest.raises((ValueError, _reference.CATConfigurationError)):
        _reference.trainable_spans(model, "frozen-control", membership)


def test_frozen_geometry_finalised_partition() -> None:
    """Forced and candidate units partition only the retained trainable domain."""

    model = _model()
    unit = _reference._CATUnit(
        unit_id="second", family="test", flat_start=6, flat_stop=8,
        flat_indices=(6, 7), coordinate_cost=2
    )
    geometry = _reference._finalise_geometry(
        model=model, config=_config(), model_name="FrozenFixture",
        surface="test", units=(unit,), forced_indices=tuple(range(6)),
        parameter_group_membership=_reference.explicit_parameter_group_membership(model)
    )
    assert geometry.total_coordinates == 8
    assert tuple(geometry.trainable_indices) == tuple(range(8))
    assert tuple(geometry.forced_indices) == tuple(range(6))
    assert tuple(geometry.candidate_indices) == (6, 7)


def test_distinct_exact_view_alias_owner_and_gradients() -> None:
    """Distinct leaf parameters sharing one view contribute to one optimiser owner."""

    model = nn.Module()
    model.first = nn.Linear(2, 1, bias=False)
    model.frozen = nn.Linear(1, 1, bias=False)
    model.frozen.requires_grad_(False)
    model.alias = nn.Linear(2, 1, bias=False)
    model.alias.weight = nn.Parameter(model.first.weight.detach())
    model.unused = nn.Linear(2, 1, bias=False)
    model.unused.weight = nn.Parameter(model.first.weight.detach())
    with torch.no_grad():
        model.first.weight.copy_(torch.tensor([[1.0, 2.0]]))
    assert model.first.weight is not model.alias.weight
    config = _config()
    geometry = _reference._baseline_geometry(model, config)
    assert geometry.total_coordinates == 2
    assert tuple(entry.name for entry in geometry.entries) == ("first.weight",)
    assert geometry.entries[0].aliases == ("alias.weight", "unused.weight")

    reference = _reference.ReferenceOptimiser(model, geometry, config, steps_per_epoch=1)
    assert len(reference.spans) == len(reference.momentum) == 1
    reference_record = _reference._model_reference_provenance(model, reference)
    options = _reference.optimizer_options(config)
    pinned, _, spans = _reference.build_dense_optimiser(model, geometry, config, options)
    membership, _ = _reference.decay_parameter_projection(geometry, options.weight_decay_scope)
    pinned_record = _reference._model_pinned_provenance(model, pinned, spans, options, membership)
    assert len(spans) == 1
    assert len(pinned.param_groups[0]["params"]) == 1
    for record in (reference_record, pinned_record):
        assert len(record["parameters"]) == 1
        assert record["parameters"][0]["aliases"] == ["alias.weight", "unused.weight"]
        assert (record["parameters"][0]["offset_start"], record["parameters"][0]["offset_end"]) == (0, 2)

    def loss() -> torch.Tensor:
        return 2 * model.first.weight.sum() + 3 * model.alias.weight.sum()

    expected = torch.full((2,), 5.0)
    torch.testing.assert_close(_reference.dense_exact_gradients(model, loss(), geometry), expected)
    output = torch.full((2,), 99.0)
    actual = _reference.dense_exact_gradients(model, loss(), geometry, loss_scale=4.0, out=output)
    assert actual is output
    torch.testing.assert_close(actual, expected)
    reference._apply_full(actual, step=0, planned_steps=1)
    reference_result = model.first.weight.detach().clone()
    with torch.no_grad():
        model.first.weight.copy_(torch.tensor([[1.0, 2.0]]))
    _reference.apply_dense_optimiser(
        pinned, spans, actual, options, step=0, planned_steps=1, decay_membership=membership
    )
    torch.testing.assert_close(model.first.weight, reference_result)
    torch.testing.assert_close(model.first.weight, torch.tensor([[-4.0, -3.0]]))


def test_dense_exact_gradients_uses_setup_bound_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeated acquisitions use setup-owned leaves, including distinct exact views."""

    model = nn.Module()
    model.first = nn.Linear(2, 1, bias=False)
    model.alias = nn.Linear(2, 1, bias=False)
    model.alias.weight = nn.Parameter(model.first.weight.detach())
    model.repeated = nn.Linear(2, 1, bias=False)
    model.repeated.weight = model.first.weight
    model.unused = nn.Linear(1, 1, bias=False)
    config = _config()
    geometry = _reference._baseline_geometry(model, config)
    owner = _reference.ReferenceOptimiser(model, geometry, config, steps_per_epoch=1)
    assert len(owner.spans) == len(owner.momentum) == 2
    assert geometry.entries[0].aliases == ("alias.weight", "repeated.weight")

    def reject_enumeration(*args: object, **kwargs: object) -> None:
        raise AssertionError("step enumerated model parameters")

    monkeypatch.setattr(model, "named_parameters", reject_enumeration)
    output = torch.full((3,), 99.0)
    for scale in (1.0, 4.0):
        loss = 2 * model.first.weight.sum() + 3 * model.alias.weight.sum()
        actual = _reference.dense_exact_gradients(model, loss, geometry, loss_scale=scale, out=output)
        assert actual is output
        torch.testing.assert_close(actual, torch.tensor([5.0, 5.0, 0.0]))


def test_dense_exact_rejects_parameter_replacement() -> None:
    """A new registered parameter must not silently yield an unused gradient."""

    model = _model()
    geometry = _reference._baseline_geometry(model, _config())
    output = torch.full((geometry.total_coordinates,), 99.0)
    loss = model.first.weight.sum()
    actual = _reference.dense_exact_gradients(model, loss, geometry, out=output)
    torch.testing.assert_close(actual, torch.tensor([1.0] * 6 + [0.0] * 2))

    model.first.weight = nn.Parameter(model.first.weight.detach().clone())
    output.fill_(99.0)
    with pytest.raises(_reference.CATConfigurationError, match="(?i)(parameter|binding|replac)"):
        _reference.dense_exact_gradients(model, model.first.weight.sum(), geometry, out=output)
    torch.testing.assert_close(output, torch.full_like(output, 99.0))


def test_dense_exact_rejects_storage_replacement() -> None:
    """The same parameter with new storage is no longer the setup binding."""

    model = _model()
    geometry = _reference._baseline_geometry(model, _config())
    output = torch.full((geometry.total_coordinates,), 99.0)
    actual = _reference.dense_exact_gradients(model, model.first.weight.sum(), geometry, out=output)
    torch.testing.assert_close(actual, torch.tensor([1.0] * 6 + [0.0] * 2))

    model.first.weight.data = model.first.weight.detach().clone()
    output.fill_(99.0)
    with pytest.raises(_reference.CATConfigurationError, match="(?i)(storage|binding|replac)"):
        _reference.dense_exact_gradients(model, model.first.weight.sum(), geometry, out=output)
    torch.testing.assert_close(output, torch.full_like(output, 99.0))


@pytest.mark.parametrize("replacement", ("parameter", "storage"))
@pytest.mark.parametrize("target", ("primary", "shadow"))
def test_reference_owner_rejects_replacement_before_update(replacement: str, target: str) -> None:
    """Each optimiser owner rejects changed bindings before mutating its state."""

    primary, shadow = _model(), _model()
    config = _config()
    geometry = _reference._baseline_geometry(primary, config)
    owners = {
        "primary": _reference.ReferenceOptimiser(primary, geometry, config, steps_per_epoch=1),
        "shadow": _reference.ReferenceOptimiser(shadow, geometry, config, steps_per_epoch=1),
    }
    model = primary if target == "primary" else shadow
    if replacement == "parameter":
        model.first.weight = nn.Parameter(model.first.weight.detach().clone())
    else:
        model.first.weight.data = model.first.weight.detach().clone()

    owner = owners[target]
    parameters = tuple(span.parameter.detach().clone() for span in owner.spans)
    state = tuple(t.detach().clone() for t in (*owner.first, *owner.second, *owner.momentum))
    with pytest.raises(_reference.CATConfigurationError, match="(?i)(parameter|storage|binding|replac)"):
        owner._apply_full(torch.ones(geometry.total_coordinates), step=0, planned_steps=1)
    for span, before in zip(owner.spans, parameters, strict=True):
        torch.testing.assert_close(span.parameter, before)
    for tensor, before in zip((*owner.first, *owner.second, *owner.momentum), state, strict=True):
        torch.testing.assert_close(tensor, before)


@pytest.mark.parametrize("replacement", ("parameter", "storage", "requires_grad", "alias", "module"))
def test_frozen_registration_replacement_rejected(replacement: str) -> None:
    """Frozen forward parameters remain bound without acquiring coordinates."""

    model = _model()
    model.frozen_alias = nn.Linear(2, 2, bias=False)
    model.frozen_alias.weight = model.frozen_first.weight
    config = _config()
    geometry = _reference._baseline_geometry(model, config)
    owner = _reference.ReferenceOptimiser(model, geometry, config, steps_per_epoch=1)
    assert geometry.total_coordinates == 8
    assert tuple((span.start, span.stop) for span in owner.spans) == ((0, 6), (6, 8))
    with torch.no_grad():
        model.first.weight.add_(1)
    output = torch.full((8,), 99.0)
    actual = _reference.dense_exact_gradients(model, model.first.weight.sum(), geometry, out=output)
    torch.testing.assert_close(actual, torch.tensor([1.0] * 6 + [0.0] * 2))

    if replacement == "parameter":
        model.frozen_first.weight = nn.Parameter(model.frozen_first.weight.detach().clone(), requires_grad=False)
    elif replacement == "storage":
        model.frozen_first.weight.data = model.frozen_first.weight.detach().clone()
    elif replacement == "requires_grad":
        model.frozen_first.weight.requires_grad_(True)
    elif replacement == "alias":
        model.frozen_alias.weight = nn.Parameter(model.frozen_alias.weight.detach().clone(), requires_grad=False)
    else:
        old_weight = model.frozen_first.weight
        model.frozen_first = nn.Linear(2, 2, bias=False)
        model.frozen_first.weight = old_weight

    output.fill_(99.0)
    parameters = tuple(parameter.detach().clone() for parameter in model.parameters())
    state = tuple(t.detach().clone() for t in (*owner.first, *owner.second, *owner.momentum))
    with pytest.raises(_reference.CATConfigurationError, match="(?i)(parameter|storage|binding|replac)"):
        _reference.dense_exact_gradients(model, model.first.weight.sum(), geometry, out=output)
    torch.testing.assert_close(output, torch.full_like(output, 99.0))
    with pytest.raises(_reference.CATConfigurationError, match="(?i)(parameter|storage|binding|replac)"):
        owner._apply_full(torch.ones(8), step=0, planned_steps=1)
    for parameter, before in zip(model.parameters(), parameters, strict=True):
        torch.testing.assert_close(parameter, before)
    for tensor, before in zip((*owner.first, *owner.second, *owner.momentum), state, strict=True):
        torch.testing.assert_close(tensor, before)


@pytest.mark.parametrize("replacement", ("trainable", "frozen"))
def test_native_full_control_rejects_replacement_before_prepare(
    monkeypatch: pytest.MonkeyPatch, replacement: str,
) -> None:
    """The real native-control boundary checks the model before touching its applier."""

    class Applier:
        def __init__(self) -> None:
            self.parameter_records = (object(),)
            self.calls: list[str] = []

        def _prepare_logical_step(self, *args: object, **kwargs: object) -> None:
            self.calls.append("prepare")

        def apply_global_native_indexed(self, *args: object, **kwargs: object) -> None:
            self.calls.append("apply")

        def _finish_logical_step(self) -> None:
            self.calls.append("finish")

        def _completed_operation_facts(self) -> dict:
            self.calls.append("facts")
            return {}

    applier = Applier()
    monkeypatch.setattr(_reference, "build_native_optimizer_applier", lambda *args, **kwargs: applier)
    model = _model()
    config = _config()
    geometry = _reference._baseline_geometry(model, config)
    native = _reference.build_native_full_control_state(config, model, geometry, device="cpu")
    exact = torch.ones(geometry.total_coordinates)
    assert _reference.apply_native_full_control(native, exact, completed_optimizer_steps=0, planned_optimizer_steps=1) == {}
    assert applier.calls == ["prepare", "apply", "finish", "facts"]
    applier.calls.clear()
    target = model.first if replacement == "trainable" else model.frozen_first
    target.weight = nn.Parameter(target.weight.detach().clone(), requires_grad=target.weight.requires_grad)
    before = tuple(parameter.detach().clone() for parameter in model.parameters())
    with pytest.raises(_reference.CATConfigurationError, match="(?i)(parameter|storage|binding|replac)"):
        _reference.apply_native_full_control(native, exact, completed_optimizer_steps=0, planned_optimizer_steps=1)
    assert applier.calls == []
    for parameter, value in zip(model.parameters(), before, strict=True):
        torch.testing.assert_close(parameter, value)


def test_federated_primary_and_shadow_reference_owners_are_independent() -> None:
    """Federated replay updates each real owner's model using shared geometry metadata."""

    from experiments.workloads import federated
    from experiments.workloads.cifar10 import CIFAR10ResNet18

    config = load_and_validate_config(
        "configs/test-suite/federated_cifar10_resnet18/reference_condition/experiment.toml"
    )
    primary = CIFAR10ResNet18()
    shadow = CIFAR10ResNet18()
    shadow.load_state_dict(primary.state_dict())
    geometry = _reference._baseline_geometry(primary, config, model_name="CIFAR10ResNet18")
    primary_owner = _reference.ReferenceOptimiser(primary, geometry, config, steps_per_epoch=1)
    shadow_owner = _reference.ReferenceOptimiser(shadow, geometry, config, steps_per_epoch=1)
    for left, right in zip(primary_owner.spans, shadow_owner.spans, strict=True):
        assert (left.name, left.start, left.stop) == (right.name, right.start, right.stop)
        assert left.parameter is not right.parameter
        assert left.parameter.untyped_storage().data_ptr() != right.parameter.untyped_storage().data_ptr()
    _reference._model_reference_provenance(primary, primary_owner)
    _reference._model_reference_provenance(shadow, shadow_owner)

    coordinator = federated._FederatedCoordinator.__new__(federated._FederatedCoordinator)
    coordinator.runtime = None
    coordinator.current_batch = SimpleNamespace(client_id=0)
    coordinator.shadow_optimisers = {0: shadow_owner}
    coordinator.planned_steps = 1
    stream = torch.zeros(geometry.total_coordinates, dtype=torch.float32)
    stream[0] = 1.0
    original = shadow_owner.spans[0].parameter.detach().clone()
    primary_owner._apply_full(stream, step=0, planned_steps=1)
    torch.testing.assert_close(shadow_owner.spans[0].parameter, original)
    primary_after = primary_owner.spans[0].parameter.detach().clone()
    expected = original.clone()
    expected.reshape(-1)[0] -= config.optimizer.learning_rate
    torch.testing.assert_close(primary_after, expected)
    coordinator._replay_shadow(None, stream, None, global_step=0)
    torch.testing.assert_close(primary_owner.spans[0].parameter, primary_after)
    torch.testing.assert_close(shadow_owner.spans[0].parameter, expected)
    _reference._model_reference_provenance(primary, primary_owner)
    _reference._model_reference_provenance(shadow, shadow_owner)
