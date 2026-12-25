import json
import math
import warnings

import pytest
import torch
from torch import nn

from experiments import sphere_step_rank as S
from experiments import xarch_common as X
from tensor_engine.calculus import Identity
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine import SGD


class TinyData:
    def __init__(self):
        self.devices = []

    @staticmethod
    def _generator(generator):
        return torch.Generator(device=X.DEVICE).manual_seed(generator.initial_seed())

    def batch(self, generator, n, augment=True):
        x = torch.randn(n, 3, generator=self._generator(generator), device=X.DEVICE)
        target = torch.zeros(n, dtype=torch.long, device=X.DEVICE)
        self.devices.append((x.device, target.device))
        return (x,), target

    def eval_batches(self, split, size=1000):
        yield self.batch(torch.Generator().manual_seed(91 if split == "val" else 92), 8)


def _optimizer(cls, parameter, sphere):
    return cls([{"optimizer": SGD, 
        "params": [parameter],
        "betas": (0.9, 0.99),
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
    direction = spectral._direction(group, {"t": 1, "radius": radius}, gradient, parameter.detach())
    assert torch.linalg.matrix_norm(direction, ord=2).item() == pytest.approx(6 / 3**0.5)

    unconstrained = nn.Parameter(torch.randn(4, 3))
    counterfactual = _optimizer(S.SpectralSphereOptimizer, unconstrained, False)
    shipped = _optimizer(EngineOptimizer, nn.Parameter(unconstrained.detach().clone()), False)
    state_a = {"t": 1}
    state_b = {"t": 1}
    actual = counterfactual._direction(counterfactual.param_groups[0], state_a, gradient, unconstrained.detach())
    expected = shipped._direction(shipped.param_groups[0], state_b, gradient, unconstrained.detach())
    assert torch.equal(actual, expected)


def test_measure_closes_hooks_and_records_divergence(monkeypatch):
    tiny = X.Task("vit", lambda width, depth: nn.Sequential(nn.Linear(3, width, bias=False)), (2, 4),
                  lambda model: (torch.randn(2, 3),), {"input_1": "BF"}, {}, "tiny", CROSS_ENTROPY, batch_size=2,
                  check=False)
    monkeypatch.setitem(S.TASKS, "vit", tiny)
    X.engine.cache_clear()
    X.trace_task.cache_clear()
    closed = []
    original = S.StepMeasurement

    class TrackedMeasurement(original):
        def close(self):
            super().close()
            closed.append(True)

    def divergent_run(*args, step_callback, **kwargs):
        model = nn.Sequential(nn.Linear(3, 2, bias=False)).to(X.DEVICE)
        arm = type("Arm", (), {"model": model, "opt": torch.optim.SGD(model.parameters(), lr=0.1)})()
        step_callback("start", 0, arm, None)
        return {"diverged": 0}

    monkeypatch.setattr(S, "StepMeasurement", TrackedMeasurement)
    monkeypatch.setattr(S, "run", divergent_run)
    record = S.measure("vit", "sp", "width", 2, 2, 1, 0, 2, 0.1, [1], data_obj=TinyData())
    assert record["diverged"] == 0
    assert record["train_loss"] is None
    assert closed == [True]
    X.engine.cache_clear()
    X.trace_task.cache_clear()


def test_cli_smoke_writes_and_reports_two_widths(tmp_path, monkeypatch, capsys):
    original = X.TASKS["vit"]
    tiny = X.Task(
        "vit",
        lambda width, depth: nn.Sequential(
            nn.Linear(3, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 2)
        ),
        (2, 4),
        lambda model: (torch.randn(2, 3),),
        {"input_1": "BF"},
        {},
        "tiny",
        CROSS_ENTROPY,
        batch_size=4,
        check=False,
    )
    monkeypatch.setitem(X.TASKS, "vit", tiny)
    monkeypatch.setitem(S.TASKS, "vit", tiny)
    X.engine.cache_clear()
    X.trace_task.cache_clear()
    tiny_data = TinyData()
    monkeypatch.setattr(S, "dataset", lambda name: tiny_data)
    model_devices = []
    original_make_arm = X.make_arm

    def tracked_make_arm(*args, **kwargs):
        arm = original_make_arm(*args, **kwargs)
        model_devices.append(next(arm.model.parameters()).device)
        return arm

    monkeypatch.setattr(X, "make_arm", tracked_make_arm)
    output = tmp_path / "rank.jsonl"
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        S.main([
            "--task", "vit", "--method", "sp", "--values", "2,4", "--depth", "1",
            "--steps", "3", "--seeds", "0", "--log-steps", "1,3", "--batch-size", "4",
            "--out", str(output),
        ])
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert [record["value"] for record in records] == [2, 4]
    assert all({row["step"] for row in record["measurements"]} == {1, 3} for record in records)
    assert all(device.type == torch.device(X.DEVICE).type for pair in tiny_data.devices for device in pair)
    assert set(model_devices) == {device for pair in tiny_data.devices for device in pair}
    assert S.hidden_families(records) == {"2.weight"}
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        S.main(["--report", "--out", str(output)])
    report = capsys.readouterr().out
    assert "hidden families: 2.weight" in report
    assert "rank slope" in report and "rho slope" in report
    assert "nan" not in report.lower()
    for line in report.splitlines():
        if "slope" in line or "log2 rank" in line:
            assert all(math.isfinite(float(token)) for token in line.replace("[", " ").replace("]", " ")
                       .replace(",", " ").split() if token.replace("+", "").replace("-", "", 1)
                       .replace(".", "", 1).isdigit())
    monkeypatch.setitem(X.TASKS, "vit", original)
    X.engine.cache_clear()
    X.trace_task.cache_clear()

