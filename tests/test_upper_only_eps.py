"""An eps sized on a gradient the derivation bounds only above as a possible cancellation remainder
(`assumptions.UPPER_ONLY_EPS`): which parameters state it (from the unattained claims' structure, `Claim.cancels`), and
how their first update rows read it (`validate._update_checks`, under `UNCROSSED_DAMPING`)."""
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine import validate as V
from tensor_engine.assumptions import UNCROSSED_DAMPING, UPPER_ONLY_EPS
from tensor_engine.solve import cancelling_reasons, unattained_reasons
from tensor_engine.validate import ERROR_RATE, SMALL_SIZES
from tests.plants.first_step import _crossing, _row, _updated
from tests.test_conformance import _nonpositive_exp
from tests.test_streammix import conformance_derivation


def test_a_mixing_gradient_may_cancel_and_a_softplus_derivative_bound_may_not():
    """The mixing's gradient rests on sums whose equal-order terms can cancel (the coefficient gradient's mean term, the
    Sinkhorn backward's gauge parts): its rule states `UPPER_ONLY_EPS`. Softplus' derivative bound attenuates without
    cancelling: below it no rule does."""
    mixing = conformance_derivation(ADAM)
    rules = parameterize(mixing, ADAM)
    for name in ("W_res", "S_res"):
        assert set(cancelling_reasons(mixing, name)) == {"coefficient_gradient", "sinkhorn_step_derivative"}
        assert UPPER_ONLY_EPS in rules[name].assumes
    softplus = derive_for(_nonpositive_exp(), ADAM)
    rules = parameterize(softplus, ADAM)
    for name in ("W0", "b0"):
        assert unattained_reasons(softplus, name) == ("act_softplus_backward",)
        assert cancelling_reasons(softplus, name) == () and UPPER_ONLY_EPS not in rules[name].assumes


def test_a_damping_crossing_over_the_ratios_fails_its_stated_premise(monkeypatch):
    """|g| / eps = 1 - 0.99 r0 / r: the eps is right, but the damping weakens across the ratios, so the step rises past
    its undamped ceiling. The pointwise upper bound does not bound the slope: the failing row names the
    premise it needs (`UNCROSSED_DAMPING`); where the derivation locates the crossover (`damped_crossings`, which finds
    none here), it is undetermined."""
    real, reached = V.damped_crossings, []
    monkeypatch.setattr(V, "damped_crossings", lambda *args: reached.append(args) or real(*args))
    row = _row(_updated(_crossing, remainders=frozenset({"W_h1"})), "W_h1")
    # the update rows locate the derivation's own crossovers for the remainder alone (the damped rows' carry a step)
    assert [args[1] for args in reached if len(args) == 5] == ["W_h1"], reached
    assert row.measured - row.engine > 0.5 and row.failure(SMALL_SIZES, ERROR_RATE) is not None, row
    assert row.bound.stated is UPPER_ONLY_EPS and {UPPER_ONLY_EPS, UNCROSSED_DAMPING} <= set(row.stated), row
    crossed = _row(_updated(_crossing, remainders=frozenset({"W_h1"}), crossed=("a located crossover",)), "W_h1")
    assert crossed.undetermined is not None and "a located crossover" in crossed.undetermined
