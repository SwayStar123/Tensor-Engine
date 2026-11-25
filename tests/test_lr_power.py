"""The lr-power harness (`experiments/lr_power.py`): its detection logic reads the plant's sign, and a +-1/2 plant run
through its own planting and execution yields a well-formed record."""
from fractions import Fraction

import pytest

from experiments import lr_power as lp
from experiments.conformance_coverage import zoo_cases
from tensor_engine import SGD
from tensor_engine.coverage import Cell
from tensor_engine.validate import Check
from tensor_engine.verification import Outcome


def _check(error):
    return Check("own", "w", 0.0, error, se=0.01, seeds=8)


def test_detection_reads_the_plants_sign():
    failed = Cell(Outcome.FAILED, "fails: x")
    failing = lp.lr_failures([_check(0.6)], {("own", "w")}, 0.01)
    assert len(failing) == 1
    assert lp.detected(failed, failing, +1) and not lp.detected(failed, failing, -1)
    low = lp.lr_failures([_check(-0.6)], {("own", "w")}, 0.01)
    assert lp.detected(failed, low, -1) and not lp.detected(failed, low, +1)
    assert lp.lr_failures([_check(0.05)], {("own", "w")}, 0.01) == []         # inside the allowance
    assert lp.lr_failures([_check(0.6)], {("own", "v")}, 0.01) == []          # not this class's check
    assert not lp.detected(Cell(Outcome.UNDERPOWERED, "noisy"), failing, +1)  # only a FAILED cell detects
    assert lp.excluded_reason(Cell(Outcome.UNDERPOWERED, "w is noisy"), "w") == "underpowered: it is noisy"
    assert lp.excluded_reason(failed, "w") is None


def test_a_planted_run_through_the_harness_is_a_well_formed_record():
    case = next(c for c in zoo_cases() if c.name == "zoo_mlp")
    frozen = case.freeze(SGD)
    traced, _, rules, _ = frozen
    runs = [r for r in lp.plan(case, "sgd", traced, rules, [Fraction(1, 2)], 1, 1) if r["kind"] == "plant"]
    assert {r["sign"] for r in runs} == {1, -1} and {r["axis"] for r in runs} == set(traced.build_axes)
    run = runs[0]
    record = lp.execute(case, "sgd", frozen, run, pilot_seeds=2, max_seeds=4)
    assert "error" not in record, record.get("trace")
    assert {"status", "detected", "excluded", "failing", "misattributed", "failed_lr", "refused", "seeds"} <= set(record)
    assert record["status"] in {o.value for o in Outcome}
    assert not record["detected"] or (record["status"] == "failed" and record["failing"])
