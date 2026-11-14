"""`DeltaRule.first_step` against the executed path: first-step gains, the loss-aligned step and the group constants
(`validate.measure_first_step`, float64, hashed seeds) of a delta-rule mixer read out at every position, with and
without erasure, a decay per head, per key channel or none, a write strength or none, and q read as k.

q, k, v and the gates are maps of independent pre-normed inputs, so the draw's independence of its sources holds by
construction (`assumptions.DELTA_RULE_DRAW`); maps of one fixed-size input break it at any width (P52) and are
refused. q and k
are L2-normalised over the key dim; the gates' inputs are zero-mean, where the activation's own rule is exact.
"""
import collections
import functools

import numpy as np
import pytest
from scipy import stats

from tensor_engine import ADAM, SGD, Graph, derive_for
from tensor_engine.assumptions import DELTA_RULE_DRAW, DRAWN_POWER_PROFILE
from tensor_engine.drawn_inputs import Draw
from tensor_engine.errors import FirstStepRefused
from tensor_engine.graph import DENSE
from tensor_engine.primitives import delta_rule
from tensor_engine.validate import ERROR_RATE, measure_first_step
from tests.step_constants_cases import (assert_aligned_within, assert_gains_within, assert_group_constants_within,
                                        hashed_seeds, predict)

HEADS, KEY = 8, 8
BASE = {"d": 128, "heads": HEADS, "dk": KEY, "dv": KEY, "hv": HEADS * KEY, "feats": 2, "vocab": 4, "classes": 16}
BATCH, SEQ = 4, 16
LONG = 64                           # an undecayed scan's growing power (`DRAWN_POWER_PROFILE`)
SEED_BLOCK = 13                     # `hashed_seeds` block of this file
SEEDS = 120
OPTIMIZERS = {"adam": ADAM, "sgd": SGD}
VARIANTS = {"gated delta": {}, "channel delta": {"decay": "channel"},
            "gated linear": {"erase": False, "decay": "channel", "beta": False}, "delta": {"decay": None},
            "linear": {"erase": False, "decay": None, "beta": False}}
LAWS = {**VARIANTS, "self": {"same": True}}         # q read as k: a test of its own
# The model error of a gain, from what the draw reads otherwise than the executed step: the output gradient's part
# along the output (the readout's logit-following share, which the draw's gradient independence drops), measured 4-19%
# on q, k and the gates at 2 heads and 3-7% at 8 to 16 (findings 2026-11-14), so 7% at these 8 heads; the readout and
# the values', which read the forward Stat and v's gradient, 4%.
GAIN_BUDGET = {"W_out": 0.04, "W_v": 0.04}
GATE_BUDGET = 0.07
# Without a decay the output's power grows with the position (memory t), which its correlation drops (as attend's):
# the logit-following share then weights the late positions, measured up to 4.5% low under Adam and 9% under SGD on
# every group (the readout most).
UNDECAYED = {"adam": 0.06, "sgd": 0.12}


def budget(optimizer, variant):
    if LAWS[variant].get("decay", "head") is None:
        return lambda key: UNDECAYED[optimizer]
    return lambda key: GAIN_BUDGET.get(key[0], GATE_BUDGET)


def mixer(erase=True, decay="head", beta=True, same=False, shared=None):
    """q, k (L2 rows), v, a sigmoid write strength and a sigmoid decay gate, each a linear map of its own pre-normed
    input (``shared``: all of one "rank 2" input, or of one stream of "ids"), through the delta rule, read out at every
    position."""
    g = Graph()
    d, heads, dk, dv = g.dim("d", width=1), g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    common = None
    if shared is not None:
        x = g.input("ids", g.dim("vocab")) if shared == "ids" else g.input("x", g.dim("feats"), encoding=DENSE)
        common = g.norm(g.linear(x, d, "W_in"), "h", gain=False)

    def source(name):
        return common if shared else g.norm(g.input(f"x_{name}", d, encoding=DENSE), f"n_{name}", gain=False)

    def unit(name):
        return g.norm(g.linear(source(name), (heads, dk), f"W_{name}"), name, gain=False, over=(dk,), kind="l2")
    q = unit("q")
    k = q if same else unit("k")
    v = g.linear(source("v"), (heads, dv), "W_v")
    b = g.act(g.linear(source("beta"), (heads,), "W_beta"), "sigmoid", "beta") if beta else None
    a = None if decay is None else g.act(g.linear(source("a"), (heads,) if decay == "head" else (heads, dk), "W_a"),
                                         "sigmoid", "decay")
    o = g.delta_rule(q, k, v, a, b, "o", erase=erase)
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("classes"), "W_out"))
    return g


def groups(g):
    return {"mixer": tuple(p for p in g.params if p not in ("W_out", "W_in")), "readout": ("W_out",)}


@functools.cache
def measured(optimizer, variant, seq=SEQ):
    g = mixer(**LAWS[variant])
    derivation = derive_for(g, OPTIMIZERS[optimizer], init_independent_of=("depth",))
    return [measure_first_step(g, OPTIMIZERS[optimizer], BASE, {}, batch=BATCH, seq=seq, seed=s,
                               derivation=derivation, groups={"all": list(g.params)})
            for s in hashed_seeds(SEEDS, SEED_BLOCK)]


def predicted(optimizer, variant, seq=SEQ):
    return predict(mixer(**LAWS[variant]), OPTIMIZERS[optimizer], BASE, {}, BATCH, seq)


def within_budget(sc, ms, tol, gaps=()):
    assert_gains_within(sc, ms, lambda key: True, tol, gaps)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_delta_rule_gains_match_the_executed_first_step(optimizer, variant):
    """Each gain within its budget; the aligned step and every group's constant within the largest (a sum of
    gains)."""
    sc, ms = predicted(optimizer, variant), measured(optimizer, variant)
    tol = budget(optimizer, variant)
    within_budget(sc, ms, tol)
    largest = max(tol(key) for key in sc.params)
    assert_aligned_within(sc, ms, largest)
    assert_group_constants_within(sc, ms, groups(mixer(**VARIANTS[variant])), largest)
    assert DELTA_RULE_DRAW in sc.stated


def test_the_gain_gate_catches_a_rule_without_erasure(monkeypatch):
    """Mutant: the draw runs the scan without its erasure on an erasing op (no decay: the erasure bounds the state)."""
    run = delta_rule._run

    def unerased(op, xs):
        op.attrs["erase"] = False
        try:
            return run(op, xs)
        finally:
            op.attrs["erase"] = True
    monkeypatch.setattr(delta_rule, "_run", unerased)
    with pytest.raises(AssertionError, match="off"):
        within_budget(predicted("adam", "delta"), measured("adam", "delta"), budget("adam", "delta"))


def test_the_gain_gate_catches_unit_gates(monkeypatch):
    """Mutant: the gates drawn as ones, not as the images of their sources."""
    inputs = Draw._inputs

    def ones(self, sc):
        values = inputs(self, sc)
        gates = {t for slot, t in zip(self.op.attrs["slots"], self.op.inputs) if slot in ("beta", "decay")}
        return {t: x.new_ones(x.shape) if t in gates else x for t, x in values.items()}
    monkeypatch.setattr(Draw, "_inputs", ones)
    with pytest.raises(AssertionError, match="off"):
        within_budget(predicted("sgd", "gated delta"), measured("sgd", "gated delta"), budget("sgd", "gated delta"))


def test_a_key_read_as_its_own_query_is_an_open_gap_of_the_norms_backward():
    """q is k: the keys' gradient (dq + dk, drawn once) has a large part along the unit key itself (its radial share,
    which the rule carries and tests/test_conformance.py checks against the executed scan), which the norm before it
    removes; the norm's first-step backward reads its gradient as independent of its output (removing 1/n, not
    `Stat.radial`'s share), so the keys' map W_q is over-predicted many-fold, the rest within budget. Fails when the
    norm's rule reads the radial share."""
    within_budget(predicted("adam", "self"), measured("adam", "self"), budget("adam", "self"), gaps={("W_q", 0)})


@pytest.mark.parametrize("source", ["rank 2", "ids"])
def test_sources_reading_one_fixed_size_input_are_refused(source):
    """q, k, v and the gates of one rank-2 input, or of embeddings of one stream of 4 ids: they meet across positions
    with overlap f = 1/2 or 1/4 at every width (P52), the excess f (T - 1) far beyond the draw's resolution, so the
    rule refuses, naming the input; the measured gains of the rank-2 mixer are several times the independent reading
    (gains 0.15-0.26 of measured), which the refusal keeps out of the coefficients."""
    g = mixer(**LAWS["linear"], shared=source)
    with pytest.raises(FirstStepRefused, match="fixed-size input (x|ids)"):
        predict(g, ADAM, BASE, {}, BATCH, SEQ)


def test_an_undecayed_scans_growing_power_is_stated_and_under_read():
    """Plain linear attention at T = 64: the output's power grows with the position, which its correlation drops; the
    engine states it (`DRAWN_POWER_PROFILE`), and the readout's, the values' and the keys' measured gains lie beyond
    the budget (open gaps: fail when the power profile is carried)."""
    sc, ms = predicted("sgd", "linear", seq=LONG), measured("sgd", "linear", seq=LONG)
    assert DRAWN_POWER_PROFILE in sc.stated
    within_budget(sc, ms, budget("sgd", "linear"), gaps={("W_out", 0), ("W_v", 0), ("W_k", 0)})


def test_the_draws_seed_spread_is_its_standard_error(monkeypatch):
    """Over six draw seeds, the spread of the output's mean square and of every input gradient's is the standard error
    the draws report (`Draw.se`): its variance over the reported one within the chi-square band of five degrees of
    freedom."""
    law, seeds = delta_rule.scan_law, range(delta_rule.DRAW_SEED, delta_rule.DRAW_SEED + 6)
    values, errors = collections.defaultdict(list), collections.defaultdict(list)
    for seed in seeds:
        laws = []
        monkeypatch.setattr(delta_rule, "scan_law", lambda op, sc, seed=seed: laws.append(law(op, sc, seed)) or laws[0])
        sc = predicted("adam", "gated delta")
        draw = laws[0].draw
        values["o"].append(sc.forward["o"][0].rms ** 2)
        for t in draw.distinct:
            values[t.name].append(sc.backward[t.name][0])
        for name in values:
            errors[name].append(draw.se[name])
    level, dof = ERROR_RATE / len(values), len(seeds) - 1
    band = stats.chi2.ppf([level / 2, 1 - level / 2], dof) / dof
    for name, ms in values.items():
        ratio = np.var(ms, ddof=1) / np.mean(ms) ** 2 / np.mean(np.square(errors[name]))
        assert band[0] <= ratio <= band[1], (name, ratio, band)
