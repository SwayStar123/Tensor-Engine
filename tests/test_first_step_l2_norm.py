"""`Norm.first_step` of an L2 norm (`F.normalize`, over a head-sized group, several groups per row) is the RMS norm's of
gain n^-1/2 and eps / n (x / sqrt(n m + eps) = n^-1/2 x / sqrt(m + eps / n)); a clamped norm is that at eps = 0 where the
clamp never binds and refused where it may. Checked as the exact reduction (the same constants from the RMS norm with that
gain), against the executed first step (`validate.measure_first_step`, float64, hashed seeds) of one projection normalised
per head, and of QK-normalised attention (two L2-normalised projections meeting in a `contract`), under Adam and SGD,
each against a mutant: the RMS rule on the L2 norm (its gain and eps unscaled), and a binding clamp."""
import functools

import numpy as np
import pytest

from tensor_engine import ADAM, SGD, Graph, derive_for
from tensor_engine.errors import FirstStepRefused
from tensor_engine.validate import measure_first_step
from tests.step_constants_cases import (assert_aligned_within, assert_gains_within, assert_group_constants_within,
                                        hashed_seeds, predict)

SEED_BLOCK = 14                     # `hashed_seeds` block of this file
BASE = {"feats": 32, "heads": 4, "head": 8, "d": 32, "out": 16}
BATCH, SEQ, SEEDS = 4, 8, 48
HEAD = BASE["head"]
OPTIMIZERS = {"adam": ADAM, "sgd": SGD}
# eps added to the squared length (negligible, and a visible share t = 8 / 8.5 of it) and `F.normalize`'s clamp
CONVENTIONS = {"added": {"eps": 1e-12}, "visible eps": {"eps": 0.5}, "clamped": {"eps": 1e-12, "clamp": True}}
# model error budgets, set from measurement (48 seeds) with the sampling margin on top: the per-head projection's gains
# are within 2.5% of the measured; QK-normalised attention's W_q and W_k carry the open attention deficit
# (`step_constants_cases.UNVERIFIED_RMS_BUDGET`: W_q 0.84 under SGD, 0.95 under Adam), its readout and W_v are within 7%
HEAD_BUDGET, ATTENTION_BUDGET, QK_BUDGET = 0.05, 0.10, 0.20
GROUPS = {"projection": ("W",), "readout": ("readout",)}


def per_head(kind="l2", gain=False, **norm):
    """x -> RMSNorm -> W (heads x head) -> norm over each head -> merged -> readout: the input norm fixes W's input
    statistic, so W's outputs are i.i.d. Gaussian rows (a Q / K projection after the block's norm)."""
    g = Graph()
    feats, heads, head, d, out = g.dim("feats"), g.dim("heads"), g.dim("head", width=1), g.dim("d", width=1), g.dim("out")
    q = g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), (heads, head), "W")
    q = g.norm(q, "head_norm", over=(head,), gain=gain, kind=kind, **norm)
    g.loss(g.linear(g.reshape(q, (d,), "merge"), out, "readout"))
    return g


def qk_attention(**norm):
    """Attention whose queries and keys are normalised per head (kind l2 unless ``norm`` says otherwise)."""
    g = Graph()
    feats, heads, head, d, out = g.dim("feats"), g.dim("heads"), g.dim("head", width=1), g.dim("d", width=1), g.dim("out")
    h = g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False)
    q, k = (g.norm(g.linear(h, (heads, head), f"W_{name}"), f"{name}_norm", over=(head,), gain=False,
                   **{"kind": "l2", "eps": 1e-12, "clamp": True, **norm}) for name in "qk")
    scores = g.contract(q, k, over=head, name="scores", scale=None)
    attended = g.attend(g.softmax(scores, "probs", mask="none"), g.linear(h, (heads, head), "W_v"), "attended")
    g.loss(g.linear(g.reshape(attended, (d,), "merge"), out, "readout"))
    return g


def predicted(graph, optimizer):
    return predict(graph, optimizer, BASE, {"width": 1.0}, BATCH, SEQ)


@functools.cache
def measured(case, convention, optimizer):
    g = per_head(**CONVENTIONS[convention]) if case == "head" else qk_attention()
    derivation = derive_for(g, OPTIMIZERS[optimizer], init_independent_of=("depth",))
    return [measure_first_step(g, OPTIMIZERS[optimizer], BASE, {}, batch=BATCH, seq=SEQ, seed=s, derivation=derivation,
                               groups={"all": list(g.params)})
            for s in hashed_seeds(SEEDS, SEED_BLOCK)]


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("gain", [False, True], ids=["no gain", "learned gain"])
@pytest.mark.parametrize("convention", ["added", "visible eps"])
def test_an_l2_norm_is_the_rms_norm_of_its_scaled_gain_and_eps(convention, gain, optimizer):
    """The reduction is exact: every constant of the L2 graph (a learned gain's too) equals the RMS graph's with gain
    n^-1/2 and eps / n."""
    eps = CONVENTIONS[convention]["eps"]
    l2 = predicted(per_head(eps=eps, gain=gain), OPTIMIZERS[optimizer])
    rms = predicted(per_head("rms", gain=gain, eps=eps / HEAD, constant_gain=HEAD ** -0.5), OPTIMIZERS[optimizer])
    assert l2.params.keys() == rms.params.keys()
    assert (("head_norm", 0) in l2.params) == gain
    assert {key: p.gain for key, p in l2.params.items()} == pytest.approx({key: p.gain for key, p in rms.params.items()},
                                                                         rel=1e-9)
    assert l2.function_space()["aligned"] == pytest.approx(rms.function_space()["aligned"], rel=1e-9)
    assert l2.group_constants(GROUPS, "readout") == pytest.approx(rms.group_constants(GROUPS, "readout"), rel=1e-9)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_a_clamp_that_never_binds_is_the_unclamped_norm_at_eps_zero(optimizer):
    clamped = predicted(per_head(eps=1e-12, clamp=True), OPTIMIZERS[optimizer])
    exact = predicted(per_head("rms", eps=0.0, constant_gain=HEAD ** -0.5), OPTIMIZERS[optimizer])
    assert {key: p.gain for key, p in clamped.params.items()} == pytest.approx(
        {key: p.gain for key, p in exact.params.items()}, rel=1e-9)


def test_a_clamp_that_may_bind_is_refused():
    """eps^2 = 1e6 against ||x||^2 = n m = 8: x / max(||x||, eps) is linear in x, not a normalisation."""
    with pytest.raises(FirstStepRefused, match="clamped L2 norm whose clamp may bind"):
        predicted(per_head(eps=1e3, clamp=True), ADAM)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("convention", CONVENTIONS)
def test_a_per_head_l2_norm_matches_the_executed_first_step(convention, optimizer):
    sc, ms = predicted(per_head(**CONVENTIONS[convention]), OPTIMIZERS[optimizer]), measured("head", convention, optimizer)
    assert_gains_within(sc, ms, lambda key: True, lambda key: HEAD_BUDGET)
    assert_aligned_within(sc, ms, HEAD_BUDGET)
    assert_group_constants_within(sc, ms, GROUPS, HEAD_BUDGET)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_the_gain_gate_catches_the_rms_rule_on_an_l2_norm(optimizer):
    """Mutant: the RMS rule on the L2 norm (gain 1, eps not divided by n) predicts the gains 2.9x (Adam) and 8.5x (SGD)
    too high."""
    ms = measured("head", "added", optimizer)
    mutant = predicted(per_head("rms", eps=1e-12), OPTIMIZERS[optimizer])
    with pytest.raises(AssertionError, match="off"):
        assert_gains_within(mutant, ms, lambda key: True, lambda key: HEAD_BUDGET)
    with pytest.raises(AssertionError):
        assert_aligned_within(mutant, ms, HEAD_BUDGET)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_qk_normalised_attention_matches_the_executed_first_step(optimizer):
    """Two L2-normalised projections meet in a contract: each projection's gain through its norm and the scores."""
    sc, ms = predicted(qk_attention(), OPTIMIZERS[optimizer]), measured("qk", None, optimizer)
    assert_gains_within(sc, ms, lambda key: key[0] in ("W_q", "W_k"), lambda key: QK_BUDGET)
    assert_gains_within(sc, ms, lambda key: key[0] not in ("W_q", "W_k"), lambda key: ATTENTION_BUDGET)
    assert_aligned_within(sc, ms, ATTENTION_BUDGET)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_the_gain_gate_catches_the_rms_rule_on_qk_normalisation(optimizer):
    """Mutant: RMS-normalised q and k (a score n times larger, the softmax sharper): W_q and W_k's gains 9x (Adam) and
    79x (SGD) too high."""
    ms = measured("qk", None, optimizer)
    mutant = predicted(qk_attention(kind="rms", eps=1e-12, clamp=False), OPTIMIZERS[optimizer])
    with pytest.raises(AssertionError, match="off"):
        assert_gains_within(mutant, ms, lambda key: key[0] in ("W_q", "W_k"), lambda key: QK_BUDGET)
