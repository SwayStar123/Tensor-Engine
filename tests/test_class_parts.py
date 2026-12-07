"""A change row sums one part per stepped class (`tensor_engine.class_parts`): it is checked between its least part and
its derived exponent (`assumptions.CLASS_PARTS`), by `validate.compare` and the release gate alike; a slope outside
that interval still fails."""
from dataclasses import replace
from fractions import Fraction
from functools import cache

import numpy as np
import pytest

from experiments.release import coord
from tensor_engine import ADAM, derive_for
from tensor_engine.assumptions import CLASS_PARTS
from tensor_engine.bounds import UPPER
from tensor_engine.class_parts import class_bounds, interval, mixed_uses, parts
from tensor_engine.errors import DerivationError
from tensor_engine.model_zoo import models
from tensor_engine.validate import ERROR_RATE, SMALL_SIZES, conformance, first_step_reading, n_tests
from tests.release_coord import _fresh_derivation, _seeds

MEASURED = dict(ratios=(2, 4, 8), base={"vocab": 16, "d_model": 16, "ff": 16, "experts": 1, "topk": 1}, seeds=4)


@cache
def _first_step():
    d = derive_for(models.topk_moe(False), ADAM)
    scales, first = first_step_reading(d, ADAM)
    return d, scales, first


def test_the_interval_is_exact_and_refuses_a_part_above_its_row():
    assert interval(Fraction(0), [Fraction(-1, 2), Fraction(-1)]) == (Fraction(-1), Fraction(0))
    assert interval(Fraction(0), [Fraction(-1, 2), None]) == (None, Fraction(0))
    with pytest.raises(DerivationError):
        interval(Fraction(0), [Fraction(1, 10 ** 12)])


def test_the_parts_decompose_the_derivations_change_rows():
    """Read with no built part at a contraction several classes feed, no part exceeds its row; where no such
    contraction is upstream the largest part is the row itself, so the parts are the derivation's own terms."""
    d, scales, first = _first_step()
    found = parts(first, scales)
    assert all(isinstance(part, dict) for part in found.values()), found
    mixed = mixed_uses(first, scales)
    shared = {t.name for t in d.graph.downstream_tensors([d.graph.tensors[use] for use in mixed])}
    compared = 0
    for t, change in first.delta.items():
        terms = [part[t] for part in found.values() if part.get(t) is not None]
        if change is None:
            assert not terms, t
            continue
        top = max(term.get("width") for term in terms)
        assert top <= change.get("width"), t
        if t not in shared:
            assert top == change.get("width"), t
            compared += 1
    assert compared, "no row outside the shared contractions' reach"


def test_a_measured_row_is_checked_between_its_least_part_and_its_exponent():
    """The first step's gate row sums the gate's own part and the upstream classes' (below it): an upper bound floored at
    the least part, which the measured slope passes; a slope a power above the row, or below the floor, fails. The
    embedding's row, which only its own class moves, stays two-sided."""
    d, scales, first = _first_step()
    least = min(part["gate"].get("width") for part in parts(first, scales).values()
                if isinstance(part, dict) and part.get("gate") is not None)
    assert least < first.delta["gate"].get("width")
    checks = {(c.quantity, c.name): c for c in conformance(models.topk_moe(False), ADAM, "width", **MEASURED)}
    gate, own = checks["delta", "gate"], checks["delta", "embed"]
    assert gate.bound.side == UPPER and gate.bound.stated == CLASS_PARTS and gate.floor == float(least), gate
    level = ERROR_RATE / n_tests(list(checks.values()))
    assert gate.failure(SMALL_SIZES, level) is None, gate
    for wrong in (gate.engine + 1, float(least) - 1):
        assert replace(gate, measured=wrong).failure(SMALL_SIZES, level) is not None, wrong
    assert own.bound is None and own.floor is None, own


def test_the_release_gate_reads_a_first_steps_class_floor():
    """`coord.criteria` at one step reads the first step's change rows and their class floors: a mixture of a row's
    exponent and its least part passes the slope check; a slope a power above the row or below the floor fails it."""
    derivation, widths = _fresh_derivation("engine"), [128, 256, 512]
    scales, first = first_step_reading(derivation, ADAM)
    floored = {key: (first.delta[key[1]].get("width"), bound.floor.get("width"))
               for key, bound in class_bounds(first, scales, "width").items() if bound.floor is not None}
    assert floored

    def judged(law):
        rng = np.random.default_rng(0)
        rms = {w: {key: _seeds(law(w / widths[0], *exponents), rng) for key, exponents in floored.items()}
               for w in widths}
        return {(row["quantity"], row["tensor"]): row
                for row in coord.judge(coord.criteria("engine", derivation, widths, rms, 1), 0, 0)}

    mixed = judged(lambda r, e, low: r ** float(e) + 8 * r ** float(low))
    gated = [key for key, row in mixed.items() if row["floor"] is not None]
    assert gated, mixed
    assert all(mixed[key]["floor"] == str(floored[key][1]) and mixed[key]["slope_failure"] is None for key in gated)
    for law in (lambda r, e, low: r ** float(e + 1), lambda r, e, low: r ** float(low - 1)):
        wrong = judged(law)
        assert all(wrong[key]["slope_failure"] is not None for key in gated), [wrong[key] for key in gated]
