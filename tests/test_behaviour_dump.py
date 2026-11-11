"""Golden behaviour dumps (`tools/behaviour_dump.py`): refactors must reproduce them byte for byte.

A mismatch is either a bug or an intended change. After an intended change, regenerate and commit
the golden with the change (and a docs/findings.md entry if it changes behaviour):

    python tools/behaviour_dump.py derivation --update    # rules changed (rules.py, calculus.py, solve.py)
    python tools/behaviour_dump.py execution --update     # the torch side changed
"""
import ast
import difflib

import pytest

from tools import behaviour_dump


def assert_behaviour_matches_golden(section):
    golden = behaviour_dump.golden_path(section).read_text(encoding="utf-8")
    now = behaviour_dump.SECTIONS[section]()
    if now != golden:
        diff = list(difflib.unified_diff(golden.splitlines(), now.splitlines(), "golden", "now", lineterm="", n=1))
        changed = sum(1 for line in diff if line.startswith(("+", "-")) and not line.startswith(("+++", "---")))
        pytest.fail(f"{section} dump differs from {behaviour_dump.golden_path(section).name} ({changed} lines); "
                    f"regenerate with `python tools/behaviour_dump.py {section} --update` if intended:\n"
                    + "\n".join(line[:300] for line in diff[:80]))


def test_derivation_behaviour_matches_golden():
    assert_behaviour_matches_golden("derivation")


@pytest.mark.parametrize("optimizer", ["sgd", "adam", "muon", "hyperp", "ngpt"])
def test_derivation_golden_keeps_the_init_gradient_sum_reading(optimizer):
    """Guard against the pre-accumulation golden advertising a discharge the engine refuses."""
    from tensor_engine import derive_for
    from tensor_engine.assumptions import RANDOM_BACKWARD_INDEPENDENCE, TRANSPOSE_PROGRAM_BRIDGE
    from tests.derivation_grid import ASSUMPTIONS, GRAPHS, OPTIMIZERS

    d = derive_for(GRAPHS["mlp2_relu"](), OPTIMIZERS[optimizer], ASSUMPTIONS["init_grads"])
    assert RANDOM_BACKWARD_INDEPENDENCE in d.stated
    assert TRANSPOSE_PROGRAM_BRIDGE not in d.stated
    assert any(RANDOM_BACKWARD_INDEPENDENCE in found for found in d.param_stated.values())
    assert all(TRANSPOSE_PROGRAM_BRIDGE not in found for found in d.param_stated.values())
    golden = behaviour_dump.golden_path("derivation").read_text(encoding="utf-8")
    section = golden.split(f"=== mlp2_relu / {optimizer} / init_grads\n", 1)[1].split("\n=== ", 1)[0]
    recorded = ast.literal_eval(next(line.removeprefix("  stated=") for line in section.splitlines()
                                     if line.startswith("  stated=")))
    assert RANDOM_BACKWARD_INDEPENDENCE.name in recorded
    assert TRANSPOSE_PROGRAM_BRIDGE.name not in recorded
    assert recorded == [s.name for s in d.stated]


@pytest.mark.parametrize("plain", [False, True])
def test_frozen_rules_round_trip_plain_step(monkeypatch, tmp_path, plain):
    from types import SimpleNamespace
    from tensor_engine import Mono
    from tensor_engine.parameterization import Rule, Status
    import tensor_engine

    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.roles import parameter_roles

    role = parameter_roles(mlp(2))["W_h1"]
    rule = Rule("w", "n", Mono(), Mono(), Mono(), None, role=role, plain_step=plain, status=Status.STEPPED)
    monkeypatch.setattr(behaviour_dump, "GOLDEN", tmp_path)
    monkeypatch.setattr(behaviour_dump, "FROZEN_RULES", tmp_path / "rules.json")
    monkeypatch.setattr(behaviour_dump, "_model_cases", lambda: {"model": (lambda: None, None, None)})
    monkeypatch.setattr(behaviour_dump, "_optimizers", lambda: {"opt": None})
    monkeypatch.setattr(tensor_engine, "derive_for", lambda *args, **kw: SimpleNamespace(factors={}, numeric_scales={}))
    monkeypatch.setattr(tensor_engine, "parameterize", lambda *args, **kw: {"w": rule})
    behaviour_dump.freeze_rules()
    loaded = behaviour_dump._load_frozen()
    assert loaded["model/opt/mup"][1]["w"] == rule
    assert loaded["model/opt/unit"][1]["w"] == rule


def test_table_dump_distinguishes_executed_contents():
    from tensor_engine import Graph

    graph = Graph()
    x = graph.input("x", graph.dim("features"), encoding="dense")
    y = graph.offset(x, "shift", table="fixed")
    y.producer.attrs.update(table_value=[[1.0, 2.0]], table_dtype="float32")
    first = behaviour_dump.graph_lines(graph)
    assert first == behaviour_dump.graph_lines(graph)
    assert "(1, 2):torch.float32:" in "\n".join(first)
    y.producer.attrs["table_value"] = [[1.0, 3.0]]
    assert first != behaviour_dump.graph_lines(graph)


def test_graph_dump_uses_only_live_axis_attributes():
    from tensor_engine import Graph

    assert behaviour_dump.graph_lines(Graph())[0] == "  axes seq=1 positions=1"
