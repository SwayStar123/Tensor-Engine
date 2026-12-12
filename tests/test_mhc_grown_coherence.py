import json
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import experiments.mhc_grown_coherence as experiment
from experiments.mhc_grown_coherence import gate_parameters, kappa, reset_gate_parameters, sign_null
from experiments.models.deepseek import HyperConnection, Sublayer


def test_kappa_controls():
    vector = torch.tensor([1.0, -2.0, 3.0])
    assert kappa([vector] * 4) == pytest.approx(4.0)
    orthogonal = [torch.eye(4)[i] for i in range(4)]
    assert kappa(orthogonal) == pytest.approx(1.0)


def test_sign_null_is_independent():
    parts = [torch.tensor([1.0, 2.0, -1.0])] * 8
    null = sign_null(parts, draws=4000, seed=17)
    assert null["mean"] == pytest.approx(1.0, abs=0.06)
    assert null["q025"] < 1.0 < null["q975"]


def test_reset_gate_parameters_restores_all_gate_outputs():
    torch.manual_seed(4)
    gate = HyperConnection(4, 8)
    X = torch.randn(2, 3, 4, 8)
    initial = gate_parameters(gate)
    expected = tuple(value.detach().clone() for value in gate(X))
    with torch.no_grad():
        for parameter in gate.parameters():
            parameter.add_(torch.randn_like(parameter))
    reset_gate_parameters(gate, initial)
    actual = gate(X)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want)


def test_cli_smoke_writes_and_reports_records(tmp_path, monkeypatch, capsys):
    class Collapse(nn.Module):
        def forward(self, X):
            return X.mean(-2)

    class TinyNet(nn.Module):
        def __init__(self, depth):
            super().__init__()
            self.embed = nn.Embedding(16, 4)
            self.layers = nn.ModuleList([Sublayer(4, nn.Identity()) for _ in range(4 * depth)])
            self.collapse = Collapse()
            self.head = nn.Linear(4, 16)

        def forward(self, tokens):
            X = self.embed(tokens).unsqueeze(2).expand(-1, -1, 4, -1)
            for layer in self.layers:
                X = layer(X)
            return self.head(self.collapse(X))

    class Data:
        seq = 4

        def eval_batches(self, split, size):
            yield (torch.arange(4).remainder(16).unsqueeze(0),), torch.zeros(1, 4, dtype=torch.long)

    def build(_model, _arm, sizes, seed, _lr, _traced, _rules, _reference):
        torch.manual_seed(seed)
        return TinyNet(sizes["depth"]), None, []

    def train(_model, arm, sizes, lr, seed, steps, batch, data, traced, rules, reference):
        net, _, _ = build(None, arm, sizes, seed, lr, traced, rules, reference)
        with torch.no_grad():
            net.embed.weight.add_(3.0)
            for layer in net.layers:
                layer.hc.alpha_pre.add_(0.01)
                layer.hc.alpha_post.add_(0.01)
                layer.hc.alpha_res.add_(0.01)
        return net, 1.0

    monkeypatch.setattr(experiment, "engine", lambda model: (SimpleNamespace(bases={}), object()))
    monkeypatch.setattr(experiment, "text", lambda seq: Data())
    monkeypatch.setattr(experiment, "train", train)
    monkeypatch.setattr(experiment, "rendered_predictions", lambda rules: {
        "d_a_res": (-1.0, 0, "exact"), "d_base_res": (-1.0, 0, "exact"), "hc_fn": (-1.0, 0, "exact")})
    monkeypatch.setattr("experiments.frontier_transfer.build", build)
    output = tmp_path / "coherence.jsonl"
    arguments = ["mhc_grown_coherence", "--arms", "engine", "--depths", "1,2", "--seeds", "0", "--steps", "2",
                 "--width", "4", "--batch", "1", "--null-draws", "20", "--out", str(output)]
    monkeypatch.setattr(sys, "argv", arguments)
    experiment.main()
    monkeypatch.setattr(sys, "argv", arguments + ["--report"])
    experiment.main()
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert rows[0]["sequence_length"] == 4
    assert rows[0]["null_draws"] == 20
    assert rows[0]["trained"]["dA"]["kappa"] == pytest.approx(1.3263133032)
    assert rows[1]["trained"]["dA"]["kappa"] == pytest.approx(0.9977, rel=1e-3)
    assert rows[0]["trained"]["stream"]["joint_rms"] > 0
    assert rows[0]["trained"]["stream"]["linearity_ratio"] == pytest.approx(0.0017, abs=0.0005)
    report = capsys.readouterr().out
    assert "rendered gate lr depth exponents" in report
    assert "dB:" in report


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_random_control_keeps_trained_backbone_and_randomizes_gate_displacement(monkeypatch, device):
    class Collapse(nn.Module):
        def forward(self, X):
            return X.mean(-2)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Parameter(torch.tensor(7.0))
            self.layer = Sublayer(2, nn.Identity())
            self.collapse = Collapse()

    torch.manual_seed(3)
    net = Net().to(device)
    baseline = [gate_parameters(net.layer.hc)]
    with torch.no_grad():
        net.backbone.fill_(11.0)
        for parameter in net.layer.hc.parameters():
            parameter.add_(0.2)

    def inspect(control, probe, saved, draws, seed):
        assert control is not net
        assert control.backbone.item() == pytest.approx(11.0)
        differs = []
        for name, parameter in control.layer.hc.named_parameters():
            trained_change = dict(net.layer.hc.named_parameters())[name] - baseline[0][name]
            random_change = parameter - baseline[0][name]
            assert random_change.norm().item() == pytest.approx(trained_change.norm().item(), rel=1e-5)
            differs.append(not torch.equal(random_change, trained_change))
            assert parameter.device == probe.device
        assert any(differs)
        return {"checked": True}

    monkeypatch.setattr(experiment, "measure", inspect)
    probe = torch.zeros(1, 2, dtype=torch.long, device=net.backbone.device)
    assert experiment.random_perturbation_control(net, baseline, probe, 3, 4) == {"checked": True}


def test_incomplete_resume_record_is_rejected(tmp_path, monkeypatch):
    output = tmp_path / "legacy.jsonl"
    output.write_text(json.dumps({"model": "deepseek_v4", "arm": "engine", "depth": 1, "seed": 0,
                                  "steps": 2, "log2_lr": -6}) + "\n")
    monkeypatch.setattr(sys, "argv", ["mhc_grown_coherence", "--out", str(output), "--report"])
    with pytest.raises(ValueError, match="incomplete mHC coherence record missing: width"):
        experiment.main()


@pytest.mark.parametrize("field,replacement", [
    ("model", "other"), ("arm", "published"), ("depth", 2), ("seed", 1), ("steps", 3),
    ("log2_lr", -5), ("width", 8), ("experts", 4), ("batch", 2), ("sequence_length", 8),
    ("null_draws", 40),
])
def test_resume_identity_includes_every_result_setting(field, replacement):
    row = {"model": "m", "arm": "engine", "depth": 1, "seed": 0, "steps": 2, "log2_lr": -6,
           "width": 4, "experts": 2, "batch": 1, "sequence_length": 4, "null_draws": 20}
    assert experiment._key(row) != experiment._key({**row, field: replacement})


def test_report_separates_complete_configurations(capsys, monkeypatch):
    statistic = {"kappa": 1.0, "null": {"mean": 1.0, "q025": 0.5, "q975": 1.5},
                 "positive_control": 1.0, "log2_equal_direction_ceiling": 0.0}
    base = {"model": "m", "arm": "engine", "depth": 1, "sublayers": 4, "seed": 0, "steps": 2,
            "log2_lr": -6, "width": 4, "experts": 2, "batch": 1, "sequence_length": 4, "null_draws": 20,
            "trained": {name: statistic for name in ("dA", "dC", "dB", "stream", "logits")},
            "random_control": {name: statistic for name in ("dA", "dC", "dB", "stream", "logits")}}
    predictions = {"d_a_res": (-1.0,), "d_base_res": (-1.0,), "hc_fn": (-1.0,)}
    monkeypatch.setattr(experiment, "rendered_predictions", lambda rules: rules)
    experiment.report([base, {**base, "width": 8}], {"m": predictions})
    output = capsys.readouterr().out
    headings = [line for line in output.splitlines() if line.startswith("== ")]
    assert headings == [
        "== arm=engine, width=4, experts=2, batch=1, sequence_length=4, steps=2, log2_lr=-6, null_draws=20 ==",
        "== arm=engine, width=8, experts=2, batch=1, sequence_length=4, steps=2, log2_lr=-6, null_draws=20 ==",
    ]


def test_nonfinite_training_loss_writes_no_record(tmp_path, monkeypatch):
    class Data:
        seq = 2

        def eval_batches(self, split, size):
            yield (torch.zeros(1, 2, dtype=torch.long),), torch.zeros(1, 2, dtype=torch.long)

    class EmptyNet(nn.Module):
        pass

    monkeypatch.setattr(experiment, "engine", lambda model: (SimpleNamespace(bases={}), object()))
    monkeypatch.setattr(experiment, "text", lambda seq: Data())
    monkeypatch.setattr(experiment, "train", lambda *args: (EmptyNet(), float("inf")))
    monkeypatch.setattr("experiments.frontier_transfer.build", lambda *args: (EmptyNet(), None, []))
    output = tmp_path / "coherence.jsonl"
    monkeypatch.setattr(sys, "argv", ["mhc_grown_coherence", "--arms", "engine", "--depths", "1",
                                      "--seeds", "0", "--steps", "1", "--out", str(output)])
    with pytest.raises(RuntimeError, match="non-finite training loss.*depth=1, seed=0"):
        experiment.main()
    assert not output.exists()


def test_train_rejects_parameter_made_nonfinite_by_final_step(monkeypatch):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))

        def forward(self, x):
            return torch.stack((self.weight * x, -self.weight * x), dim=-1)

    class Optimizer:
        param_groups = [{"lr": 1.0}]

        def zero_grad(self):
            pass

        def step(self):
            with torch.no_grad():
                net.weight.fill_(float("inf"))

    class Data:
        def batch(self, generator, batch):
            return (torch.ones(1, 1),), torch.zeros(1, 1, dtype=torch.long)

    net = Net()
    optimizer = Optimizer()
    monkeypatch.setattr("experiments.frontier_transfer.build",
                        lambda *args: (net, optimizer, [1.0]))
    from experiments.frontier_transfer import train
    with pytest.raises(RuntimeError, match="non-finite parameter weight after training step 1"):
        train("model", "arm", {}, 1.0, 0, 1, 1, Data(), None, None, None)


def test_nonfinite_returned_parameter_writes_no_record(tmp_path, monkeypatch):
    class Data:
        seq = 2

        def eval_batches(self, split, size):
            yield (torch.zeros(1, 2, dtype=torch.long),), torch.zeros(1, 2, dtype=torch.long)

    net = nn.Linear(1, 1)
    with torch.no_grad():
        net.weight.fill_(float("nan"))
    monkeypatch.setattr(experiment, "engine", lambda model: (SimpleNamespace(bases={}), object()))
    monkeypatch.setattr(experiment, "text", lambda seq: Data())
    monkeypatch.setattr(experiment, "train", lambda *args: (net, 1.0))
    monkeypatch.setattr("experiments.frontier_transfer.build", lambda *args: (nn.Module(), None, []))
    output = tmp_path / "coherence.jsonl"
    monkeypatch.setattr(sys, "argv", ["mhc_grown_coherence", "--arms", "engine", "--depths", "1",
                                      "--seeds", "0", "--steps", "1", "--out", str(output)])
    with pytest.raises(RuntimeError, match="non-finite parameter weight for deepseek_v4/engine"):
        experiment.main()
    assert not output.exists()


def test_nonfinite_measurement_writes_no_record(tmp_path, monkeypatch):
    class Data:
        seq = 2

        def eval_batches(self, split, size):
            yield (torch.zeros(1, 2, dtype=torch.long),), torch.zeros(1, 2, dtype=torch.long)

    monkeypatch.setattr(experiment, "engine", lambda model: (SimpleNamespace(bases={}), object()))
    monkeypatch.setattr(experiment, "text", lambda seq: Data())
    monkeypatch.setattr(experiment, "train", lambda *args: (nn.Module(), 1.0))
    monkeypatch.setattr(experiment, "measure", lambda *args: {"stream": {"linearity_ratio": float("nan")}})
    monkeypatch.setattr(experiment, "random_perturbation_control", lambda *args: {"kappa": 1.0})
    monkeypatch.setattr("experiments.frontier_transfer.build", lambda *args: (nn.Module(), None, []))
    output = tmp_path / "coherence.jsonl"
    monkeypatch.setattr(sys, "argv", ["mhc_grown_coherence", "--arms", "engine", "--depths", "1",
                                      "--seeds", "0", "--steps", "1", "--out", str(output)])
    with pytest.raises(RuntimeError, match=r"non-finite measurement\.trained\.stream\.linearity_ratio: nan"):
        experiment.main()
    assert not output.exists()


def test_report_rejects_models_without_requested_rules():
    row = {"model": "other", "arm": "engine", "depth": 1, "seed": 0, "steps": 2, "log2_lr": -6,
           "width": 4, "experts": 2, "batch": 1, "sequence_length": 4, "null_draws": 20}
    with pytest.raises(ValueError, match="results contain models not requested by --models: other"):
        experiment.report([row], {"deepseek_v4": object()})
