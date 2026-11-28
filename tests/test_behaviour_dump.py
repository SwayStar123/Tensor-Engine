"""Golden behaviour dumps (`tools/behaviour_dump.py`): refactors must reproduce them byte for byte.

A mismatch is either a bug or an intended change. After an intended change, regenerate and commit
the golden with the change (and a docs/findings.md entry if it changes behaviour):

    python tools/behaviour_dump.py derivation --update [--only SHARD ...]   # rules changed
    python tools/behaviour_dump.py execution --update     # the torch side changed
"""
import difflib
import re
from functools import partial

import pytest

from tests.derivation_grid import GRAPHS
from tests.prebuild import default_derivation_case
from tools import behaviour_dump


def assert_matches_golden(path, dump):
    update = "execution --update" if path.parent == behaviour_dump.GOLDEN else f"derivation --update --only {path.stem}"
    golden = path.read_text(encoding="utf-8") if path.exists() else ""
    now = dump()
    assert not re.findall(r"^.*\bERROR\b.*$", now, re.M), f"{path.name} dump records a failure"
    if now != golden:
        diff = list(difflib.unified_diff(golden.splitlines(), now.splitlines(), "golden", "now", lineterm="", n=1))
        changed = sum(1 for line in diff if line.startswith(("+", "-")) and not line.startswith(("+++", "---")))
        pytest.fail(f"{path.name} dump differs from its golden ({changed} lines); regenerate with "
                    f"`python tools/behaviour_dump.py {update}` if intended:\n"
                    + "\n".join(line[:300] for line in diff[:80]))


DERIVATION = behaviour_dump.golden_files("derivation")


@pytest.mark.parametrize("path", DERIVATION, ids=lambda path: path.stem)
def test_derivation_behaviour_matches_golden(path, default_derivation_case):
    dump = DERIVATION[path]
    if path.stem in GRAPHS:     # the CLI's dump, its default-assumption cases from the run's clean shared build
        dump = partial(dump, default_case=lambda graph, optimizer: default_derivation_case(graph, optimizer).text)
    assert_matches_golden(path, dump)


def test_every_derivation_golden_file_is_a_shard():
    assert set(behaviour_dump.DERIVATION.glob("*.txt")) == set(DERIVATION)


@pytest.mark.parametrize("graph, provided", [("mlp2_relu", False), ("deep", True)])
def test_derivation_failure_propagates(monkeypatch, graph, provided):
    """On the CLI's path and on the golden test's (default cases provided, the others derived)."""
    import tensor_engine

    real, calls = tensor_engine.derive_for, []

    def fail_first(*args, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("unexpected")
        return real(*args, **kw)

    monkeypatch.setattr(tensor_engine, "derive_for", fail_first)
    provider = {"default_case": lambda graph, optimizer: ""} if provided else {}
    with pytest.raises(RuntimeError, match="unexpected"):
        behaviour_dump.derivation_shards()[graph](**provider)


def test_freeze_failure_propagates(monkeypatch, tmp_path):
    def boom():
        raise RuntimeError("unexpected")

    monkeypatch.setattr(behaviour_dump, "FROZEN_RULES", tmp_path / "rules.json")
    monkeypatch.setattr(behaviour_dump, "_model_cases", lambda: {"m": (boom, None, None)})
    monkeypatch.setattr(behaviour_dump, "_optimizers", lambda: {"opt": None})
    with pytest.raises(RuntimeError, match="unexpected"):
        behaviour_dump.freeze_rules()


def test_certified_exchange_golden_keeps_the_execution_arithmetic_premise(default_derivation_case):
    """The published certified example must disclose its unchecked finite-precision premise."""
    import ast
    from tensor_engine.assumptions import EXCHANGE_EXECUTION_ARITHMETIC

    graph = "deep_normalized_alpha_half"
    label = f"{graph} / sgd / default"
    derived = default_derivation_case(graph, "sgd")
    assert derived.has_exchange_certificates
    assert derived.stated.count(EXCHANGE_EXECUTION_ARITHMETIC) == 1

    golden = (behaviour_dump.DERIVATION / f"{graph}.txt").read_text(encoding="utf-8")
    example = golden.split(f"=== {label}\n", 1)[1].split("\n=== ", 1)[0]
    stated = ast.literal_eval(next(line.removeprefix("  stated=") for line in example.splitlines()
                                  if line.startswith("  stated=")))
    assert stated.count(EXCHANGE_EXECUTION_ARITHMETIC.name) == 1
    assert stated == [assumption.name for assumption in derived.stated]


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


def test_execution_isolates_torch_global_state(monkeypatch):
    import torch

    seen = []

    def record(*_args):
        seen.append((torch.get_default_dtype(), torch.get_num_threads(), torch.is_grad_enabled()))
        return []

    monkeypatch.setattr(behaviour_dump, "_load_frozen", lambda: None)
    monkeypatch.setattr(behaviour_dump, "traced_section", record)
    monkeypatch.setattr(behaviour_dump, "model_section", record)
    monkeypatch.setattr(behaviour_dump, "optimizer_section", record)
    monkeypatch.setattr(behaviour_dump, "correlation_section", record)

    previous_dtype = torch.get_default_dtype()
    previous_threads = torch.get_num_threads()
    try:
        torch.set_default_dtype(torch.float64)
        torch.set_num_threads(2)
        with torch.no_grad():
            behaviour_dump.execution()
            assert not torch.is_grad_enabled()
        assert torch.get_default_dtype() == torch.float64
        assert torch.get_num_threads() == 2
    finally:
        torch.set_default_dtype(previous_dtype)
        torch.set_num_threads(previous_threads)

    assert seen == [(torch.float32, 1, True)] * 4
