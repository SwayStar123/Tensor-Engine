"""Golden behaviour dumps (`tools/behaviour_dump.py`): refactors must reproduce them byte for byte.

A mismatch is either a bug or an intended change. After an intended change, regenerate and commit
the golden with the change (and a docs/findings.md entry if it changes behaviour):

    python tools/behaviour_dump.py derivation --update    # rules changed (rules.py, calculus.py, solve.py)
    python tools/behaviour_dump.py execution --update     # the torch side changed
"""
import difflib

import pytest

from tools import behaviour_dump


@pytest.mark.parametrize("section", ["execution", "derivation"])
def test_behaviour_matches_golden(section):
    golden = behaviour_dump.golden_path(section).read_text(encoding="utf-8")
    now = behaviour_dump.SECTIONS[section]()
    if now != golden:
        diff = list(difflib.unified_diff(golden.splitlines(), now.splitlines(), "golden", "now", lineterm="", n=1))
        changed = sum(1 for line in diff if line.startswith(("+", "-")) and not line.startswith(("+++", "---")))
        pytest.fail(f"{section} dump differs from {behaviour_dump.golden_path(section).name} ({changed} lines); "
                    f"regenerate with `python tools/behaviour_dump.py {section} --update` if intended:\n"
                    + "\n".join(line[:300] for line in diff[:80]))


@pytest.mark.parametrize("plain", [False, True])
def test_frozen_rules_round_trip_plain_step(monkeypatch, tmp_path, plain):
    from types import SimpleNamespace
    from tensor_engine import Mono
    from tensor_engine.parameterize import Rule
    import tensor_engine

    rule = Rule("w", "n", Mono(), Mono(), Mono(), None, plain_step=plain)
    monkeypatch.setattr(behaviour_dump, "GOLDEN", tmp_path)
    monkeypatch.setattr(behaviour_dump, "FROZEN_RULES", tmp_path / "rules.json")
    monkeypatch.setattr(behaviour_dump, "_model_cases", lambda: {"model": (lambda: None, None, None)})
    monkeypatch.setattr(behaviour_dump, "_optimizers", lambda: {"opt": None})
    monkeypatch.setattr(tensor_engine, "derive_for", lambda *args, **kw: SimpleNamespace(factors={}))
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


@pytest.mark.slow
def test_training_losses_match_existing_execution_golden(one_thread):
    golden = behaviour_dump.golden_path("execution").read_text(encoding="utf-8")
    actual = behaviour_dump.model_section(behaviour_dump._load_frozen())
    assert not any("train ERROR" in line for line in actual)
    assert [line for line in actual if "train losses" in line] == [
        line for line in golden.splitlines() if "train losses" in line]
