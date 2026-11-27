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
from tensor_engine import ADAM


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


def test_stable_rank_is_number_of_equal_singular_values():
    matrix = torch.zeros(7, 5, dtype=torch.float64)
    matrix[:3, :3] = torch.eye(3) * 4
    assert S.stable_rank(matrix) == pytest.approx(3.0)
    assert float(S.muon_effective_rank(matrix)) == pytest.approx(3.0)


def _optimizer(cls, parameter, sphere):
    return cls([{"optimizer": ADAM, 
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


def test_rho_uses_the_training_steps_own_batch():
    model = nn.Sequential(nn.Linear(3, 2, bias=False))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    batch = (torch.tensor([[1.0, 2.0, -1.0], [0.5, -2.0, 3.0]]),)
    probe = (torch.tensor([[-4.0, 0.25, 2.0], [3.0, 1.0, -0.5]]),)
    measurement = S.StepMeasurement(model, optimizer, probe, [1], {id(model[0].weight): (True, True)})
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


def test_callback_rejects_unknown_phase_and_out_of_range_steps():
    model = nn.Sequential(nn.Linear(3, 3, bias=False))
    measurement = S.StepMeasurement(model, torch.optim.SGD(model.parameters(), lr=0.1),
                                    (torch.ones(1, 3),), [1], {id(model[0].weight): (True, True)})
    with pytest.raises(ValueError, match="unknown measurement phase"):
        measurement("finish", 1, None, None)
    measurement.close()
    with pytest.raises(ValueError, match="1..2"):
        S.measure("vit", "sp", "width", 2, 2, 1, 0, 2, 0.1, [0], data_obj=TinyData())
    with pytest.raises(ValueError, match="batch size must be positive"):
        S.measure("vit", "sp", "width", 2, 2, 1, 0, 2, 0.1, [1], data_obj=TinyData(), batch_size=0)


def test_measurement_rejects_device_mismatch_and_unpaired_after_step():
    model = nn.Sequential(nn.Linear(3, 3, bias=False))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scaling = {id(model[0].weight): (True, True)}
    mismatch = torch.device("meta") if next(model.parameters()).device.type == "cpu" else torch.device("cpu")
    with pytest.raises(ValueError, match="model/data devices disagree"):
        S.StepMeasurement(model, optimizer, (torch.ones(1, 3, device=mismatch),), [1], scaling)
    model_device = next(model.parameters()).device
    measurement = S.StepMeasurement(model, optimizer, (torch.ones(1, 3, device=model_device),), [1], scaling)
    with pytest.raises(RuntimeError, match="after_step 1 has no matching before_step"):
        measurement("after_step", 1, None, None)
    measurement.close()


def test_measurement_names_missing_scaling_metadata():
    model = nn.Sequential(nn.Linear(3, 3, bias=False))
    with pytest.raises(ValueError, match="0.weight: missing fan-scaling metadata"):
        S.StepMeasurement(model, torch.optim.SGD(model.parameters(), lr=0.1),
                          (torch.ones(1, 3),), [1], {})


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


def test_hidden_families_require_both_fans_to_scale_with_width():
    runs = []
    for width in (4, 8):
        rows = [
            {"parameter": "hidden", "fan_in": width // 2, "fan_out": 2 * width,
             "fan_in_grows": True, "fan_out_grows": True},
            {"parameter": "input", "fan_in": 3, "fan_out": width,
             "fan_in_grows": False, "fan_out_grows": True},
            {"parameter": "readout", "fan_in": width, "fan_out": 2,
             "fan_in_grows": True, "fan_out_grows": False},
        ]
        runs.append({"value": width, "width": width, "measurements": rows})
    assert S.hidden_families(runs) == {"hidden"}
    selected = [(record, row) for record in runs for row in record["measurements"]
                if row["parameter"] in S.hidden_families(runs)]
    assert S.null_shapes(selected, 4) == [(2, 8)]
    assert S.null_shapes(selected, 8) == [(4, 16)]


def test_hidden_families_report_old_depth_records_and_reject_inconsistent_fans():
    runs = [
        {"value": depth, "width": 8, "measurements": [
            {"parameter": "block.weight", "fan_in": 4, "fan_out": 16,
             "fan_in_grows": True, "fan_out_grows": True},
        ]}
        for depth in (2, 4)
    ]
    assert S.hidden_families(runs) == {"block.weight"}
    runs[1]["measurements"].append({"parameter": "block.weight", "fan_in": 8, "fan_out": 16,
                                    "fan_in_grows": False, "fan_out_grows": True})
    with pytest.raises(ValueError, match="block.weight.*inconsistent"):
        S.hidden_families(runs)


def _report_record(value, **overrides):
    record = {
        "task": "vit", "method": "sp", "axis": "width", "value": value,
        "width": value, "depth": 1, "seed": 0, "steps": 3, "lr": 0.125,
        "batch_size": 4, "log_steps": [1], "measurements": [{
            "parameter": "hidden", "fan_in": value, "fan_out": value, "step": 1,
            "fan_in_grows": True, "fan_out_grows": True,
            "r_eff": float(value), "rho": 0.5, "logit_change": 0.25,
        }],
    }
    record.update(overrides)
    return record


def test_cache_and_report_identity_include_every_fixed_condition(tmp_path, capsys):
    variants = [
        {}, {"depth": 2}, {"steps": 4}, {"lr": 0.12500000001}, {"batch_size": 8}, {"log_steps": [1, 2]},
    ]
    records = [_report_record(value, **variant) for variant in variants for value in (2, 4)]
    path = tmp_path / "rank.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    assert len({S.cell_key(_report_record(2, **variant)) for variant in variants}) == len(variants)
    assert S.cell_key(_report_record(2, log_steps=[2, 1, 2])) == S.cell_key(
        _report_record(2, log_steps=[1, 2])
    )
    S.report(path)
    output = capsys.readouterr().out
    assert output.count("hidden families: hidden") == len(variants)
    for text in ("depth 2", "steps 4", "log2 lr -3", "batch 8", "log steps 1,2"):
        assert text in output


def test_report_rejects_duplicate_value_seed_cells(tmp_path):
    records = [_report_record(value) for value in (2, 4)] + [_report_record(2)]
    path = tmp_path / "rank.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError, match="duplicate value/seed cells"):
        S.report(path)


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

