"""`tp.kernel` through the delta rule (`DeltaRule.kernel`): a GDN-style block with a fixed head axis and a growing d_k.
Every group's exact a matches `tp.kappa`'s particle estimate (paired per replica) or is refused with the reason the
theory derives (`docs/research/cross_arch_conversion.md` §2, *Delta rule*), groups whose step leaves the logits at
r^0 as `tp.kappa` finds independently; a twenty percent lr error falls outside the band; the Grams' fluctuations are
placeholders at their order; a fixed d_k is refused with its integral's dimension."""
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache

import pytest
import torch

from tensor_engine import ADAM, SGD, Graph
from tensor_engine.errors import KernelRefused
from tensor_engine.sde import Undetermined
from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine.tp import kappa
from tensor_engine.tp.kernel import ExactGain, _replica, first_order_gains
from tensor_engine.tp.program import LimitModel

from .test_tp_kappa import PROBE, _model
from .test_tp_kernel import REPLICAS, _paired_miss, _particles

BASE = {"in": 8, "d": 16, "heads": 2, "dk": 16, "dv": 16, "out": 8}
STILL = "does not move the logits at leading order"
C_FLUCTUATION = "is zero in the law of large numbers over d_k (E[q k] = 0 at init)"


def gdn(shared: bool) -> Graph:
    """Embedding, RMSNorm, L2-normalised q and k over d_k (one tensor when ``shared``), v, sigmoid beta and per-head
    decay of readout-like projections (zero at r^0: both exactly 1/2), the erasing delta rule, an output projection on
    the residual, a readout."""
    g = Graph()
    d_in, d, heads = g.dim("in"), g.dim("d", width=1), g.dim("heads")
    dk, dv, d_out = g.dim("dk", width=1), g.dim("dv", width=1), g.dim("out")
    h = g.norm(g.linear(g.input("x", d_in), d, "W_in"), "ln")
    k = g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2")
    q = k if shared else g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
    beta = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta")
    decay = g.act(g.linear(h, (heads,), "W_decay"), "sigmoid", "decay")
    o = g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), decay, beta, "o")
    g.loss(g.linear(g.add(g.linear(o, d, "W_o"), h, name="s"), d_out, "W_out"))
    return g


# group -> why it is not exact (every other group is). The Grams' groups read X = g_o . v, zero in the law of large
# numbers, its fluctuation below r^0; with q, k separate C is the Grams' fluctuation too (W_v, W_o), the residual
# carrying W_in's gradient; with them shared C is the keys' deterministic cosines.
GRAMS = {"W_k": STILL, "W_beta": STILL, "W_decay": STILL}
ADAM_FACTOR = "not its particle alone"
CASES = {
    "separate-sgd": (False, SGD, {**GRAMS, "W_q": STILL, "W_v": STILL, "W_o": STILL}),
    "shared-sgd": (True, SGD, GRAMS),
    "shared-adam": (True, ADAM, {**GRAMS, "ln": "over a non-Gaussian law", "W_v": ADAM_FACTOR, "W_o": ADAM_FACTOR}),
}


@lru_cache(maxsize=None)
def _case(name: str) -> tuple:
    shared, optimizer, refused = CASES[name]
    model = _model(gdn(shared), optimizer, BASE)
    exact = first_order_gains(model, optimizer, **PROBE, replicas=REPLICAS)
    return exact, {h: _particles(model, optimizer, h) for h in exact if h not in refused}


@pytest.mark.slow
@pytest.mark.parametrize("name", list(CASES))
def test_each_group_matches_the_particles_or_is_refused_with_its_reason(name):
    exact, particles = _case(name)
    refused = CASES[name][2]
    for h, found in exact.items():
        if h in refused:
            assert not isinstance(found, ExactGain) and refused[h] in found.reason, (h, found)
            continue
        assert isinstance(found, ExactGain), (h, found)
        assert _paired_miss(found, *particles[h]) <= 0, (h, found.a, particles[h][1].mean().item())


@pytest.mark.slow
@pytest.mark.parametrize("name", list(CASES))
def test_the_paired_check_fires_on_a_twenty_percent_lr_error(name):
    exact, particles = _case(name)
    for h, (at_v, at_2v) in particles.items():
        wrong = replace(exact[h], a=1.2 * exact[h].a, per_replica=tuple(1.2 * a for a in exact[h].per_replica))
        assert _paired_miss(wrong, at_v, at_2v) > 0, h


@pytest.mark.slow
@pytest.mark.parametrize("name", list(CASES))
def test_the_groups_left_at_r0_are_kappas_too(name):
    """The groups the kernel bounds below r^0 (their placeholders' orders) are those `tp.kappa`'s own pilot step,
    through the scan's tape, finds not moving the logits."""
    shared, optimizer, refused = CASES[name]
    still = {h for h, why in refused.items() if why == STILL}
    found = kappa.first_steps(_model(gdn(shared), optimizer, BASE), optimizer, **PROBE, replicas=2, groups=still)
    for h in still:
        assert isinstance(found[h], Undetermined) and STILL in found[h].reason, (h, found[h])


def _recursion(shared: bool):
    model = _model(gdn(shared), SGD, BASE)
    limit = LimitModel(model.graph, model.derivation, model.rules, SGD, dict(model.shape.base), {},
                       dict(model.shape.ratios), base_lr=1.0, base_eps=DEFAULT_EPS, virtual=1)
    gen = torch.Generator().manual_seed(0)
    batches = [kappa.probe(model.graph, model.shape.base, PROBE["batch"], PROBE["seq_len"], PROBE["data"], gen)
               for _ in range(2)]
    return _replica(limit, batches, PROBE["data"]).recursion


def test_the_reads_fluctuation_is_a_placeholder_at_its_order_dropped_beside_the_residual():
    """Separate q, k: o is a placeholder at r^-1/2 (the Grams' CLT order below the r^0 law of large numbers), its
    projection is dropped beside the residual h, and an expectation reading it refuses with its reason; shared: o is
    C v, a law at r^0."""
    separate = _recursion(False)
    o, s = separate.values[("o", 0)], separate.values[("s", 0)]
    assert o.exp == Fraction(-1, 2) and C_FLUCTUATION in o.underived
    assert s.exp == 0 and s.underived is None
    with pytest.raises(KernelRefused, match=r"E\[q k\] = 0 at init"):
        separate.expect(o, o)
    shared = _recursion(True)
    o = shared.values[("o", 0)]
    assert o.exp == 0 and o.underived is None and shared.expect(o, o, diagonal=True).v.min() > 0


def _fixed_dk() -> Graph:
    """Heads on the growing axis at a fixed d_k (the tiny demos' regime), no normaliser over d_k."""
    g = Graph()
    d_in, d, heads = g.dim("in"), g.dim("d", width=1), g.dim("heads", width=1)
    dk, dv, d_out = g.dim("dk"), g.dim("dv"), g.dim("out")
    h = g.norm(g.linear(g.input("x", d_in), d, "W_in"), "ln")
    o = g.delta_rule(g.linear(h, (heads, dk), "W_q"), g.linear(h, (heads, dk), "W_k"), g.linear(h, (heads, dv), "W_v"),
                     None, None, "o")
    g.loss(g.linear(g.add(g.linear(o, d, "W_o"), h, name="s"), d_out, "W_out"))
    return g


def test_a_fixed_dk_is_refused_with_the_integrals_dimension():
    base = {"in": 8, "d": 16, "heads": 16, "dk": 8, "dv": 8, "out": 8}
    found = first_order_gains(_model(_fixed_dk(), SGD, base), SGD, **PROBE, replicas=1)
    dimension = f"2 d_k P = {2 * base['dk'] * PROBE['seq_len']}"
    for h, why in found.items():
        assert not isinstance(why, ExactGain) and dimension in why.reason and "no bounded cubature" in why.reason, h
