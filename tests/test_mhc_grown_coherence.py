import json
import sys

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
        def eval_batches(self, split, size):
            yield (torch.arange(4).remainder(16).unsqueeze(0),), torch.zeros(1, 4, dtype=torch.long)

    def build(_model, _arm, sizes, seed, _lr, _traced, _rules):
        torch.manual_seed(seed)
        return TinyNet(sizes["depth"]), None, []

    def train(_model, arm, sizes, lr, seed, steps, batch, data, traced, rules):
        net, _, _ = build(None, arm, sizes, seed, lr, traced, rules)
        with torch.no_grad():
            for layer in net.layers:
                layer.hc.alpha_pre.add_(0.01)
                layer.hc.alpha_post.add_(0.01)
                layer.hc.alpha_res.add_(0.01)
        return net, 1.0

    monkeypatch.setattr(experiment, "engine", lambda model: (object(), object()))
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
    assert [(row["depth"], row["sublayers"]) for row in rows] == [(1, 4), (2, 8)]
    assert all({"dA", "dC", "dB", "stream", "logits"} == set(row["trained"]) for row in rows)
    report = capsys.readouterr().out
    assert "rendered gate lr depth exponents" in report
    assert "dB:" in report
