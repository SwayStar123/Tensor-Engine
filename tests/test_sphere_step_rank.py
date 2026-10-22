import json

import pytest
import torch
from torch import nn

from experiments import sphere_step_rank as S
from experiments import xarch_common as X
from tensor_engine.calculus import Identity
from tensor_engine.torch_optim import EngineOptimizer


class TinyData:
    def batch(self, generator, n, augment=True):
        x = torch.randn(n, 3, generator=generator)
        return (x,), torch.zeros(n, dtype=torch.long)

    def eval_batches(self, split, size=1000):
        yield self.batch(torch.Generator().manual_seed(91 if split == "val" else 92), 8)


def test_stable_rank_is_number_of_equal_singular_values():
    matrix = torch.zeros(7, 5, dtype=torch.float64)
    matrix[:3, :3] = torch.eye(3) * 4
    assert S.stable_rank(matrix) == pytest.approx(3.0)
    assert float(S.muon_effective_rank(matrix)) == pytest.approx(3.0)


def _optimizer(cls, parameter, sphere):
    return cls([{
        "params": [parameter],
        "lr": 0.25,
        "transform": Identity(),
        "sphere": sphere,
        "step": "normalized",
        "per": "matrix",
        "out_ndim": 1,
        "side": "in",
        "name": "matrix",
    }], momentum=None)


def test_spectral_counterfactual_rescales_only_normalized_sphere_groups():
    parameter = nn.Parameter(torch.randn(4, 3))
    spectral = _optimizer(S.SpectralSphereOptimizer, parameter, True)
    group = spectral.param_groups[0]
    gradient = torch.diag(torch.tensor([4.0, 2.0, 1.0])).new_zeros(4, 3)
    gradient[:3, :3] = torch.diag(torch.tensor([4.0, 2.0, 1.0]))
    radius = torch.tensor(6.0)
    direction = spectral._direction(group, {"t": 1, "radius": radius}, gradient)
    assert torch.linalg.matrix_norm(direction, ord=2).item() == pytest.approx(6 / 3**0.5)

    free_parameter = nn.Parameter(torch.randn(4, 3))
    counterfactual = _optimizer(S.SpectralSphereOptimizer, free_parameter, False)
    shipped = _optimizer(EngineOptimizer, nn.Parameter(free_parameter.detach().clone()), False)
    state_a = {"t": 1}
    state_b = {"t": 1}
    actual = counterfactual._direction(counterfactual.param_groups[0], state_a, gradient)
    expected = shipped._direction(shipped.param_groups[0], state_b, gradient)
    assert torch.equal(actual, expected)


def test_rho_uses_the_training_steps_own_batch():
    model = nn.Sequential(nn.Linear(3, 2, bias=False))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    batch = (torch.tensor([[1.0, 2.0, -1.0], [0.5, -2.0, 3.0]]),)
    probe = (torch.tensor([[-4.0, 0.25, 2.0], [3.0, 1.0, -0.5]]),)
    measurement = S.StepMeasurement(model, optimizer, probe, [1])
    target = torch.tensor([0, 1])
    loss = nn.functional.cross_entropy(model(*batch), target)
    optimizer.zero_grad()
    loss.backward()
    measurement("before_step", 1, type("Arm", (), {"model": model, "opt": optimizer})(), batch)
    old_weight = model[0].weight.detach().clone()
    optimizer.step()
    measurement("after_step", 1, type("Arm", (), {"model": model, "opt": optimizer})(), batch)
    measurement.close()
    new_weight = model[0].weight.detach()
    old_output = batch[0] @ old_weight.T
    expected = ((batch[0] @ new_weight.T - old_output).norm() / old_output.norm()).item()
    assert measurement.records[0]["rho"] == pytest.approx(expected)


def test_cli_smoke_writes_and_reports_two_widths(tmp_path, monkeypatch, capsys):
    original = X.TASKS["vit"]
    tiny = X.Task(
        "vit",
        lambda width, depth: nn.Sequential(nn.Linear(3, width), nn.Tanh(), nn.Linear(width, 2)),
        (2, 4),
        lambda model: (torch.randn(2, 3),),
        {"input": "BF"},
        {},
        "tiny",
        batch_size=4,
        width=4,
        depth=1,
        check=False,
    )
    monkeypatch.setitem(X.TASKS, "vit", tiny)
    monkeypatch.setitem(S.TASKS, "vit", tiny)
    monkeypatch.setattr(S, "dataset", lambda name: TinyData())
    output = tmp_path / "rank.jsonl"
    S.main([
        "--task", "vit", "--method", "sp", "--values", "2,4", "--depth", "1",
        "--steps", "3", "--seeds", "0", "--log-steps", "1,3", "--batch-size", "4",
        "--out", str(output),
    ])
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert [record["value"] for record in records] == [2, 4]
    assert all({row["step"] for row in record["measurements"]} == {1, 3} for record in records)
    S.main(["--report", "--out", str(output)])
    assert "vit sp width" in capsys.readouterr().out
    monkeypatch.setitem(X.TASKS, "vit", original)

