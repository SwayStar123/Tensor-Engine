"""`DeltaRule.first_step` against the executed path: first-step gains, the loss-aligned step and the group constants
(`validate.measure_first_step`, float64, hashed seeds) of a delta-rule mixer read out at every position, with and
without erasure, a decay per head, per key channel or none, a write strength or none, and q read as k.

q, k, v and the gates are maps of independent pre-normed inputs, so the draw's independence of its sources holds by
construction (`delta_rule.DELTA_RULE_DRAW`); maps of one low-rank input break it (P52), which a test shows. q and k
are unit rows by an RMS norm over the key dim times dk^-1/2 (the L2 norm's first step is refused until its rule
lands); the gates' inputs are zero-mean, where the activation's own rule is exact.
"""
import collections
import functools

import numpy as np
import pytest
from scipy import stats

from tensor_engine import ADAM, SGD, Graph, derive_for
from tensor_engine.graph import DENSE
from tensor_engine.primitives import delta_rule
from tensor_engine.validate import ERROR_RATE, measure_first_step
from tests.step_constants_cases import assert_gains_within, hashed_seeds, predict, sampling_sds

HEADS, KEY = 8, 8
BASE = {"d": 128, "heads": HEADS, "dk": KEY, "dv": KEY, "hv": HEADS * KEY, "feats": 2, "classes": 16}
BATCH, SEQ = 4, 16
SEED_BLOCK = 13                     # `hashed_seeds` block of this file
SEEDS = 120
# the model error of a gain: the output gradient's part along the output itself (the readout's logit-following share,
# which the draw's gradient independence drops: measured 2-4% on q, k and the gates at 8 heads, falling with the heads),
# and, without a decay, the output's power growing with the position, which its correlation drops (as `attend`'s):
# the readout 9% low under SGD there
GAIN_BUDGET = 0.08
OPTIMIZERS = {"adam": ADAM, "sgd": SGD}
VARIANTS = {"gated delta": {}, "channel delta": {"decay": "channel"},
            "gated linear": {"erase": False, "decay": "channel", "beta": False}, "delta": {"decay": None},
            "linear": {"erase": False, "decay": None, "beta": False}}
LAWS = {**VARIANTS, "self": {"same": True}}         # q read as k: a test of its own


def mixer(erase=True, decay="head", beta=True, same=False, shared=False):
    """q, k (unit rows), v, a sigmoid write strength and a sigmoid decay gate, each a linear map of its own pre-normed
    input (with ``shared``, all of one low-rank input), through the delta rule, read out at every position."""
    g = Graph()
    d, heads, dk, dv = g.dim("d", width=1), g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    common = g.norm(g.linear(g.input("x", g.dim("feats"), encoding=DENSE), d, "W_in"), "h", gain=False) if shared \
        else None

    def source(name):
        return common if shared else g.norm(g.input(f"x_{name}", d, encoding=DENSE), f"n_{name}", gain=False)

    def unit(name):
        return g.norm(g.linear(source(name), (heads, dk), f"W_{name}"), name, gain=False, over=(dk,),
                      constant_gain=KEY ** -0.5)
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
def measured(optimizer, variant, shared=False):
    g = mixer(**LAWS[variant], shared=shared)
    derivation = derive_for(g, OPTIMIZERS[optimizer], init_independent_of=("depth",))
    return [measure_first_step(g, OPTIMIZERS[optimizer], BASE, {}, batch=BATCH, seq=SEQ, seed=s,
                               derivation=derivation, groups={"all": list(g.params)})
            for s in hashed_seeds(SEEDS, SEED_BLOCK)]


def predicted(optimizer, variant, shared=False):
    return predict(mixer(**LAWS[variant], shared=shared), OPTIMIZERS[optimizer], BASE, {}, BATCH, SEQ)


def assert_aligned(sc, ms):
    """`StepConstants.function_space`'s loss-aligned step of all parameters against the measured one, within the gain
    budget and the sampling margin."""
    values = np.array([m.aligned["all"] for m in ms])
    ratio = sc.function_space()["aligned"] / values.mean()
    assert abs(ratio - 1) <= GAIN_BUDGET + sampling_sds(len(ms), 1) * values.std() / np.sqrt(len(ms)) / values.mean()


def assert_group_constants(sc, ms, names):
    """`StepConstants.group_constants` (the readout's gain over the mixer's) against the measured gains' ratio, within
    twice the gain budget (a ratio of two gains) and the sampling margin."""
    constants = sc.group_constants(names, "readout")

    def gains(params):
        values = np.array([sum(v for key, v in m.gain.items() if key[0] in params) for m in ms])
        return values.mean(), values.std() / np.sqrt(len(ms)) / values.mean()
    reference, reference_se = gains(names["readout"])
    mean, se = gains(names["mixer"])
    k = sampling_sds(len(ms), 1)
    assert abs(constants["mixer"] * mean / reference - 1) <= 2 * GAIN_BUDGET + k * np.hypot(se, reference_se)


def within_budget(sc, ms, gaps=()):
    assert_gains_within(sc, ms, lambda key: True, lambda key: GAIN_BUDGET, gaps)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_delta_rule_gains_match_the_executed_first_step(optimizer, variant):
    sc, ms = predicted(optimizer, variant), measured(optimizer, variant)
    within_budget(sc, ms)
    assert_aligned(sc, ms)
    assert_group_constants(sc, ms, groups(mixer(**VARIANTS[variant])))
    assert delta_rule.DELTA_RULE_DRAW in sc.stated


def test_the_gain_gate_catches_a_rule_without_erasure(monkeypatch):
    """Mutant: the draw runs the scan without its erasure on an erasing op (no decay: the erasure bounds the state)."""
    run = delta_rule.ScanLaw._run

    def unerased(self, values):
        self.op.attrs["erase"] = False
        try:
            return run(self, values)
        finally:
            self.op.attrs["erase"] = True
    monkeypatch.setattr(delta_rule.ScanLaw, "_run", unerased)
    with pytest.raises(AssertionError, match="off"):
        within_budget(predicted("adam", "delta"), measured("adam", "delta"))


def test_the_gain_gate_catches_unit_gates(monkeypatch):
    """Mutant: the gates drawn as ones, not as the images of their sources."""
    inputs = delta_rule.ScanLaw._inputs

    def ones(self, sc):
        values = inputs(self, sc)
        gates = {t for slot, t in zip(self.op.attrs["slots"], self.op.inputs) if slot in ("beta", "decay")}
        return {t: x.new_ones(x.shape) if t in gates else x for t, x in values.items()}
    monkeypatch.setattr(delta_rule.ScanLaw, "_inputs", ones)
    with pytest.raises(AssertionError, match="off"):
        within_budget(predicted("sgd", "gated delta"), measured("sgd", "gated delta"))


def test_a_key_read_as_its_own_query_is_an_open_gap_of_the_norms_backward():
    """q is k: the keys' gradient (dq + dk, drawn once) has a large part along the unit key itself, which the norm
    before it removes; the norm's first-step backward reads its gradient as independent of its output (its removed
    share 1/n, not `Stat.radial`'s), so the keys' map W_q is over-predicted many-fold (the rest within the budget). Fails
    when the norm's rule reads the radial share."""
    within_budget(predicted("adam", "self"), measured("adam", "self"), gaps={("W_q", 0)})


def test_projections_of_one_low_rank_input_are_outside_the_draws_assumption():
    """q, k, v of one rank-2 input over the 16 positions of a scan without decay: their scores and values are
    coherent across positions (P52: (N - 1) f ~ 7), not the independent sources the draw reads, and every measured gain
    is several times the prediction; the engine states the draw's assumption there."""
    sc, ms = predicted("adam", "linear", shared=True), measured("adam", "linear", shared=True)
    assert delta_rule.DELTA_RULE_DRAW in sc.stated
    within_budget(sc, ms, gaps=set(sc.params))


def test_the_draws_seed_spread_is_its_standard_error(monkeypatch):
    """Over six draw seeds, the spread of the output's mean square and of every input gradient's is the standard error
    the draws report (`ScanLaw.se`): its variance over the reported one within the chi-square band of five degrees of
    freedom."""
    draw, seeds = delta_rule.scan_law, range(delta_rule.DRAW_SEED, delta_rule.DRAW_SEED + 6)
    values, errors = collections.defaultdict(list), collections.defaultdict(list)
    for seed in seeds:
        laws = []
        monkeypatch.setattr(delta_rule, "scan_law", lambda op, sc, seed=seed: laws.append(draw(op, sc, seed)) or laws[0])
        sc = predicted("adam", "gated delta")
        (law,) = set(laws)
        values["output"].append(sc.forward["o"][0].rms ** 2)
        errors["output"].append(law.se["output"])
        for t in law.distinct:
            values[t.name].append(sc.backward[t.name][0])
            errors[t.name].append(law.se[t.name])
    level, dof = ERROR_RATE / len(values), len(seeds) - 1
    band = stats.chi2.ppf([level / 2, 1 - level / 2], dof) / dof
    for name, ms in values.items():
        ratio = np.var(ms, ddof=1) / np.mean(ms) ** 2 / np.mean(np.square(errors[name]))
        assert band[0] <= ratio <= band[1], (name, ratio, band)
