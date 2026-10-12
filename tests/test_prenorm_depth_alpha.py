import copy

import pytest
import torch

from tensor_engine import ADAM
from experiments.prenorm_depth_alpha import (
    BASE_EPS,
    BASE_LR,
    _forward_and_loss,
    _groups,
    build_case,
    run_case,
)
from tensor_engine.torch_model import param_groups


def test_experiment_forward_and_gradients_are_the_shipped_graph():
    model, x = build_case(0.5, 8, 3, 7)
    reference = copy.deepcopy(model)

    recorded, loss = _forward_and_loss(model, x, record=True)
    loss.backward()
    (logits,), direct_recorded = reference(None, inputs={"x": x}, record=True)
    direct_loss = torch.nn.functional.softplus(-logits.squeeze())
    direct_loss.backward()

    assert set(recorded) == {op.output.name for op in model.graph.ops}
    assert {name: len(values) for name, values in recorded.items()} == {
        op.output.name: (3 if op in model.in_block else 1) for op in model.graph.ops
    }
    assert "ln_f" in recorded
    assert torch.equal(loss, direct_loss)
    for (name, parameter), (reference_name, reference_parameter) in zip(
        model.params.items(), reference.params.items(), strict=True
    ):
        assert name == reference_name
        assert torch.equal(parameter.grad, reference_parameter.grad), name
    assert model.params["W_out__0"].grad is not None


def test_gained_experiment_uses_engine_groups_and_exact_split():
    model, _ = build_case(0.5, 64, 16, 0)
    expected = {group["name"]: group for group in param_groups(model, BASE_LR, BASE_EPS, optimizer=ADAM)}
    executed = {group["name"]: group for group in _groups(model, 16, 0.5, "engine")}
    assert executed.keys() == expected.keys()
    for name in expected:
        assert executed[name]["lr"] == pytest.approx(expected[name]["lr"])
        assert executed[name]["eps"] == pytest.approx(expected[name]["eps"])
    for steps in (1, 2):
        assert run_case(16, 4, 0.5, "engine", 0, steps)["residual"] < 1e-10


def test_gain_controls_change_only_structurally_selected_norm_gains():
    model, _ = build_case(0.5, 8, 4, 0)
    engine = {group["name"]: group["lr"] for group in _groups(model, 4, 0.5, "engine")}
    frozen = {group["name"]: group["lr"] for group in _groups(model, 4, 0.5, "frozen")}
    scaled = {group["name"]: group["lr"] for group in _groups(model, 4, 0.5, "scaled")}
    changed = {name for name in engine if frozen[name] != engine[name]}
    assert changed == {f"ln__{layer}" for layer in range(4)}
    for name in engine:
        if name in changed:
            assert frozen[name] == 0
            assert scaled[name] == pytest.approx(engine[name] / 2)
        else:
            assert frozen[name] == scaled[name] == engine[name]
