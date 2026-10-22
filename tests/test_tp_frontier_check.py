"""Configuration and fill reporting for frontier TP checks."""
import sys
from types import SimpleNamespace

import pytest

from tensor_engine.tp.compare import Row
import experiments.tp_frontier_check as frontier
from experiments.tp_frontier_check import RunConfig, measured_fill, print_report


def test_frontier_report_labels_zero_fill_configuration(capsys):
    config = RunConfig("replica", "adam", steps=3, batch=2, positions=5, virtual=8, sample=64, depth=1.5,
                       base_lr=0.03, seed=7, robust=True, randomize=("gate",),
                       limit_kwargs=(("test_updates", True),))
    print_report(config, [Row("limit", "fill", 0, None, None, 0.0)])
    output = capsys.readouterr().out
    assert output.splitlines()[0] == ("== model='replica' / optimizer='adam' / steps=3 / batch=2 / positions=5 / "
                                      "virtual=8 / sample=64 / depth=1.5 / base_lr=0.03 / seed=7 / robust=True / "
                                      "randomize=('gate',) / test_updates=True / fill=0.000")


def test_frontier_report_does_not_assign_fill_a_validity_threshold(capsys):
    config = RunConfig("replica", "adam", virtual=8, limit_kwargs=(("test_updates", False),))
    rows = [Row("limit", "fill", 0, None, None, 0.75, "agree", "fill diagnostic")]
    print_report(config, rows)
    output = capsys.readouterr().out
    assert "test_updates=False / fill=0.750" in output
    assert "limit   fill" in output and "fill diagnostic" in output


@pytest.mark.parametrize("fill", [0.0, 0.75])
def test_frontier_main_uses_and_prints_the_complete_execution_config(monkeypatch, capsys, fill):
    graph = SimpleNamespace(params={}, dims={})
    traced = SimpleNamespace(graph=graph, base_sizes={}, stacks={"block": "depth"})
    derivation = SimpleNamespace(assumptions=object())
    seen = {}

    monkeypatch.setattr(frontier, "traced", lambda model: traced)
    monkeypatch.setattr(frontier, "derive_for", lambda graph, optimizer, assumptions=None: derivation)
    monkeypatch.setattr(frontier, "replace", lambda assumptions, **changes: assumptions)
    monkeypatch.setattr(frontier, "parameterize", lambda derivation, optimizer, gauge: object())
    monkeypatch.setattr(frontier.roles, "blocks", lambda graph: ("block",))

    def fake_compare(*args, **kwargs):
        seen["steps"] = args[7]
        seen["tokens"] = tuple(args[5].shape)
        seen["kwargs"] = kwargs
        return [Row("limit", "fill", 0, None, None, fill)]

    monkeypatch.setattr(frontier, "compare", fake_compare)
    monkeypatch.setattr(sys, "argv", ["tp_frontier_check", "--model", "replica", "--optimizer", "adam",
                                      "--steps", "3", "--batch", "2", "--positions", "5", "--virtual", "8",
                                      "--sample", "64", "--depth", "1.5", "--base-lr", "0.03", "--seed", "7",
                                      "--robust", "--randomize", "gate", "--test-updates"])
    frontier.main()
    output = capsys.readouterr().out
    assert output.splitlines()[0] == ("== model='replica' / optimizer='adam' / steps=3 / batch=2 / positions=5 / "
                                      "virtual=8 / sample=64 / depth=1.5 / base_lr=0.03 / seed=7 / robust=True / "
                                      f"randomize=('gate',) / test_updates=True / fill={fill:.3f}")
    assert seen == {"steps": 3, "tokens": (2, 5),
                    "kwargs": {"base_depth": {"block": 1}, "ratios": {"depth": 1.5},
                               "init_derivation": derivation, "base_lr": 0.03,
                               "virtual": 8, "sample": 64, "seed": 7, "robust": True, "test_updates": True}}


def test_frontier_runner_does_not_share_randomized_initialization_between_configurations(monkeypatch):
    parameter = SimpleNamespace(zero_init=True)
    source_graph = SimpleNamespace(params={"block.gate": parameter}, dims={})
    traced = SimpleNamespace(graph=source_graph, base_sizes={}, stacks={})
    derivation = SimpleNamespace(assumptions=object())
    seen = []

    monkeypatch.setattr(frontier, "traced", lambda model: traced)
    monkeypatch.setattr(frontier, "derive_for", lambda graph, optimizer, assumptions=None: derivation)
    monkeypatch.setattr(frontier, "replace", lambda assumptions, **changes: assumptions)
    monkeypatch.setattr(frontier, "parameterize", lambda derivation, optimizer, gauge: object())
    monkeypatch.setattr(frontier.roles, "blocks", lambda graph: ())

    def fake_compare(graph, *args, **kwargs):
        seen.append(graph.params["block.gate"].zero_init)
        return []

    monkeypatch.setattr(frontier, "compare", fake_compare)
    frontier.limit_rows(RunConfig("replica", "adam", randomize=("gate",)))
    frontier.limit_rows(RunConfig("replica", "adam"))

    assert seen == [False, True]
    assert source_graph.params["block.gate"].zero_init is True


def test_frontier_fill_rows_are_strict():
    row = Row("limit", "fill", 0, None, None, 0.25)
    with pytest.raises(ValueError, match="expected exactly one.*got 0"):
        measured_fill([])
    with pytest.raises(ValueError, match="expected exactly one.*got 2"):
        measured_fill([row, row])
    malformed = Row("limit", "fill", 0, None, None, float("nan"))
    with pytest.raises(ValueError, match="invalid Trace.fill"):
        measured_fill([malformed])
