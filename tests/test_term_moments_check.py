"""`premise_checks.term_moments` checks a fixed-size mix's term second moments at two widths: its slope of the
population mean squares (not a seed-mean log) fires at most at its level at the allowance's edge under independent
operands and always at a planted slope, keeps a seed zero at both widths in its means, its
power is low on one entry per seed and high on many, a planted product shrinking with width while its operands hold
refutes, independent operands and mHC's mixes do not, and a user's module, read at its base build only, is
unmeasured."""
import math

import numpy as np
import pytest

from tensor_engine import ADAM, Graph, derive_for, parameterize, premise_checks
from tensor_engine.assumptions import Rung
from tensor_engine.model_zoo.models import multi_stream
from tensor_engine.premise_checks import (CHECKS, POWER, WIDER, mean_slopes, op_margin, slope_margin, term_moments)
from tensor_engine.primitives import of
from tensor_engine.primitives.base import derived_factor
from tensor_engine.primitives.mix import TERM_MOMENTS
from tensor_engine.validate import ERROR_RATE, SMALL_SIZES, Outcome, ShippedModel, UserModule, engine_slope
from tests.first_step_mhc_cases import BASE as MHC_BASE

TRIALS = 400
BASE = {"vocab": 64, "d": 32, "n": 2, "m": 16}


def test_the_statement_is_checked_and_its_remainder_stated_beside_it():
    assert CHECKS[TERM_MOMENTS.check] is term_moments
    assert TERM_MOMENTS.rung is Rung.CHECKABLE and TERM_MOMENTS.remainder.rung is Rung.STATED
    d = derive_for(_graph(), ADAM)
    assert d.stated[d.stated.index(TERM_MOMENTS) + 1] == TERM_MOMENTS.remainder


def _moments(rng, shift: float, terms: int = 2, rows: int = 64, width: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Per seed and term, the mean squares of independent standard normal operands w (rows, terms) times x (rows,
    terms, width) at ``width`` and `WIDER` times it, the wider product scaled by WIDER^shift: a true slope error
    ``shift``; the check's own seed count."""
    seeds = term_moments.__kwdefaults__["seeds"]

    def moments(n, factor):
        w, x = rng.standard_normal((seeds, rows, terms, 1)), rng.standard_normal((seeds, rows, terms, n))
        return ((factor * w * x) ** 2).mean((1, 3))
    return moments(width, 1.0), moments(width * WIDER, WIDER ** shift)


def _fired(pair) -> bool:
    """Whether the check's margins refute, the level split over the terms as it splits it."""
    return op_margin(*pair, 0.0, ERROR_RATE / pair[0].shape[1])[0] < 1


def test_the_null_fires_at_most_at_the_level_at_the_allowance_and_always_at_a_planted_slope():
    """Independent operands whose slope sits at the allowance's edge (either side): refuted at most at the level,
    three binomial sds over it; on the derived slope rarely; half a power off (the plant's) every trial."""
    rng = np.random.default_rng(0)
    for edge in (SMALL_SIZES, -SMALL_SIZES):
        fired = sum(_fired(_moments(rng, edge)) for _ in range(TRIALS))
        assert fired / TRIALS <= ERROR_RATE + 3 * math.sqrt(ERROR_RATE * (1 - ERROR_RATE) / TRIALS), (edge, fired)
    assert sum(_fired(_moments(rng, 0.0)) for _ in range(TRIALS)) <= 1
    assert all(_fired(_moments(rng, -0.5)) for _ in range(20))


def test_the_slope_is_the_population_mean_squares_not_the_seeds_mean_log():
    """Base mean square 1; wide 1 at probability 0.99, else 301: the population mean squares' RMS slope is 1/2
    (mean 4 at WIDER 4), a seed-mean log reads 0. Over 16-seed runs the estimate is never both 0 and conclusive:
    a run with no rare seed has no spread (power 0, inconclusive); one with a rare seed reads it in the mean."""
    rng = np.random.default_rng(2)
    seeds = term_moments.__kwdefaults__["seeds"]
    base = np.ones((seeds, 1))
    assert float(mean_slopes(base, np.full((seeds, 1), 4.0))[0][0]) == pytest.approx(0.5)
    for _ in range(200):
        wide = np.where(rng.random((seeds, 1)) < 0.99, 1.0, 301.0)
        (slope,), (se,) = mean_slopes(base, wide)
        margin, power = slope_margin(float(slope), float(se), seeds, ERROR_RATE)
        assert power == 0.0 if slope == 0 else slope > 0.5


def test_a_seed_zero_at_both_widths_counts_in_the_means():
    """A term zero at both widths at one seed keeps its other seeds' slope: it is read, not dropped."""
    base, wide = _moments(np.random.default_rng(3), 0.0)
    base[0], wide[0] = 0.0, 0.0
    slopes, ses = mean_slopes(base, wide)
    assert np.isfinite(slopes).all() and np.isfinite(ses).all()


def test_the_power_is_low_on_one_entry_per_seed_and_high_on_many():
    """On the derived slope (two terms, the level split over them), against `SLOPE_ALTERNATIVE` beyond the
    allowance: one product entry per seed is inconclusive, 64 rows of 16 entries are not."""
    rng, level = np.random.default_rng(1), ERROR_RATE / 2
    assert op_margin(*_moments(rng, 0.0, rows=1, width=1), 0.0, level)[1] < POWER
    assert op_margin(*_moments(rng, 0.0), 0.0, level)[1] >= POWER


def _graph() -> Graph:
    """Linear weights and values of one embedding, mixed over a fixed n, read out."""
    g = Graph()
    vocab, d, n, m = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("m", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    g.loss(g.linear(g.mix(g.linear(x, n, "W_w"), g.linear(x, (n, m), "W_v"), n, "mix"), vocab, "head"))
    return g


def _reading(monkeypatch, alternating: bool) -> tuple:
    """(the check's reading of `_graph` at `BASE`, the mix). ``alternating``: tokens of the vocab's two halves embed
    in the two halves of d, the weights read the first half and the values the second at sqrt(base d / d), so each
    operand keeps an O(1) RMS (one half of the tokens) while their product shrinks as width^-1/2."""
    d = derive_for(_graph(), ADAM)
    linear = type(of(next(op for op in d.graph.ops if op.param is not None and op.param.name == "W_w")))
    init = linear.init

    def planted(self, op, shape, scale, ctx):
        found = init(self, op, shape, scale, ctx)
        width = found.shape[-2 if op.param.name == "embed" else -1]
        half, small = width // 2, math.sqrt(BASE["d"] / width)
        if op.param.name == "embed":            # (d, vocab)
            found[half:, :BASE["vocab"] // 2] = 0.0
            found[:half, BASE["vocab"] // 2:] = 0.0
            found *= math.sqrt(2)
        elif op.param.name == "W_w":            # (n, d)
            found[..., half:] *= small
        elif op.param.name == "W_v":            # (n, m, d)
            found[..., :half] *= small
        return found
    if alternating:
        monkeypatch.setattr(linear, "init", planted)
    return term_moments(ShippedModel(d, ADAM, BASE, {}, inputs_are_data=True)), {"mix"}


def alternating_operands(monkeypatch) -> tuple:
    return _reading(monkeypatch, True)


def independent_operands(monkeypatch) -> tuple:
    return _reading(monkeypatch, False)


def test_a_product_shrinking_with_width_refutes_and_independent_operands_do_not(monkeypatch):
    found, sites = alternating_operands(monkeypatch)
    assert set(found.refuted) == sites and not found.unmeasured
    monkeypatch.undo()
    found, sites = independent_operands(monkeypatch)
    assert found.consistent and set(found.margins) == sites


def test_mhc_mixes_do_not_reject_on_declared_data():
    d = derive_for(multi_stream(blocks=2), ADAM)
    mixes = {op.output.name for op in d.graph.ops if op.kind == "mix"}
    found = term_moments(ShippedModel(d, ADAM, MHC_BASE, {}, inputs_are_data=True))
    assert found.consistent and set(found.margins) == mixes


def test_a_term_zero_at_both_widths_at_every_seed_is_not_read(monkeypatch):
    """One stream's values zero at init: its term is zero at both widths at every seed, so it is left unread (partial),
    not refuted; the other term is read."""
    d = derive_for(_graph(), ADAM)
    linear = type(of(next(op for op in d.graph.ops if op.param is not None and op.param.name == "W_v")))
    init = linear.init

    def zeroed(self, op, shape, scale, ctx):
        found = init(self, op, shape, scale, ctx)
        if op.param.name == "W_v":
            found[1] = 0.0
        return found
    monkeypatch.setattr(linear, "init", zeroed)
    found = term_moments(ShippedModel(d, ADAM, BASE, {}, inputs_are_data=True))
    assert set(found.outcomes.values()) == {Outcome.PARTIAL} and "1 of 2 terms zero" in found.partial["mix"]


def test_a_slope_not_rejected_at_no_spread_is_inconclusive(monkeypatch):
    """Every seed reads the first seed's base moments, and at the wide build those times the derived slope's factor:
    the slope error is 0, not rejected, and with no spread to read its power is 0: inconclusive, not a pass."""
    d = derive_for(_graph(), ADAM)
    (op,) = (op for op in d.graph.ops if op.kind == "mix")
    derived = engine_slope(sum((d.forward[x.name] for x in op.inputs), derived_factor(op, d)), "width", (1, WIDER))
    read, first, calls = premise_checks._term_moments, [], iter(range(2 * term_moments.__kwdefaults__["seeds"]))

    def repeated(found, op, slot, axes):        # called base, then wide, per seed
        if not first:
            first.append(read(found, op, slot, axes))
        return first[0] * (WIDER ** (2 * float(derived)) if next(calls) % 2 else 1.0)
    monkeypatch.setattr(premise_checks, "_term_moments", repeated)
    found = term_moments(ShippedModel(d, ADAM, BASE, {}, inputs_are_data=True))
    assert found.outcomes == {"mix": Outcome.INCONCLUSIVE} and found.margins["mix"][0] >= 1
    assert found.inconclusive["mix"].startswith("not rejected at power 0.00")


def test_a_users_module_is_read_at_its_base_build_only():
    d = derive_for(_graph(), ADAM)
    found = term_moments(UserModule(None, None, None, d, parameterize(d, ADAM), inputs_are_data=True))
    assert set(found.outcomes.values()) == {Outcome.UNMEASURED} and "base build" in found.unmeasured["mix"]


def test_one_seed_is_refused():
    with pytest.raises(ValueError, match="at least 2"):
        term_moments(ShippedModel(derive_for(_graph(), ADAM), ADAM, BASE, {}), seeds=1)
