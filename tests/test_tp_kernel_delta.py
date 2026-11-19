"""`tp.kernel` through the delta rule (`DeltaRule.kernel`): a GDN-style block with a fixed head axis and a growing d_k.
Every group's exact a matches `tp.kappa`'s particle estimate (paired per replica) or is refused with the reason the
theory derives (`docs/research/cross_arch_conversion.md` §2, *Delta rule*), groups whose step leaves the logits at
r^0 as `tp.kappa` finds independently; a twenty percent lr error falls outside the band; the Grams' fluctuations are
placeholders at their order; a fixed d_k is refused with its integral's dimension."""
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, SGD, Graph
from tensor_engine.errors import KernelRefused
from tensor_engine.primitives import delta_rule
from tensor_engine.torch_ops import delta_rule as executed_delta_rule
from tensor_engine.tp.law import Num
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


def gdn(shared: bool, normed: bool = False) -> Graph:
    """Embedding, RMSNorm, L2-normalised q and k over d_k (one tensor when ``shared``), v, sigmoid beta and per-head
    decay of readout-like projections (zero at r^0: both exactly 1/2), the erasing delta rule (``normed``: then an
    RMSNorm over d_v), an output projection on the residual, a readout."""
    g = Graph()
    d_in, d, heads = g.dim("in"), g.dim("d", width=1), g.dim("heads")
    dk, dv, d_out = g.dim("dk", width=1), g.dim("dv", width=1), g.dim("out")
    h = g.norm(g.linear(g.input("x", d_in), d, "W_in"), "ln")
    k = g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2")
    q = k if shared else g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
    beta = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta")
    decay = g.act(g.linear(h, (heads,), "W_decay"), "sigmoid", "decay")
    o = g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), decay, beta, "o")
    if normed:
        o = g.norm(o, "o_norm", over=(dv,))
    g.loss(g.linear(g.add(g.linear(o, d, "W_o"), h, name="s"), d_out, "W_out"))
    return g


# group -> why it is not exact (every other group is). The Grams' groups read X = g_o . v, zero in the law of large
# numbers, its fluctuation below r^0; with q, k separate C is the Grams' fluctuation too (W_v, W_o), the residual
# carrying W_in's gradient; with them shared C is the keys' deterministic cosines.
GRAMS = {"W_k": STILL, "W_beta": STILL, "W_decay": STILL}
ADAM_FACTOR = "not its particle alone"
# Under Adam the Grams' groups' eps (sized at their smallest gradient: W_k's n^-3/2) leaves their step on the
# placeholder sign-like, so its bound reaches r^0 and the placeholder's reason refuses them
SCALE_MIXTURE = "a Gaussian scale mixture, not a term"
CASES = {
    "separate-sgd": (False, SGD, {**GRAMS, "W_q": STILL, "W_v": STILL, "W_o": STILL}),
    "shared-sgd": (True, SGD, GRAMS),
    "shared-adam": (True, ADAM, {**dict.fromkeys(GRAMS, SCALE_MIXTURE), "ln": "over a non-Gaussian law",
                                 "W_v": ADAM_FACTOR, "W_o": ADAM_FACTOR}),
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


def _limit(model) -> LimitModel:
    return LimitModel(model.graph, model.derivation, model.rules, SGD, dict(model.shape.base), {},
                      dict(model.shape.ratios), base_lr=1.0, base_eps=DEFAULT_EPS, virtual=1)


def _recursion(shared: bool, normed: bool = False):
    model = _model(gdn(shared, normed), SGD, BASE)
    gen = torch.Generator().manual_seed(0)
    batches = [kappa.probe(model.graph, model.shape.base, PROBE["batch"], PROBE["seq_len"], PROBE["data"], gen)
               for _ in range(2)]
    return _replica(_limit(model), batches, np.full(PROBE["batch"], 1 / PROBE["batch"]), PROBE["data"]).recursion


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


def _compact_read(q, k, v, decay, beta, erase: bool) -> torch.Tensor:
    """o = C v with C from the compact scan (`delta_rule._scan`) on the inputs' exact Grams."""
    def heads_first(x):
        return Num.of(x.permute(0, 2, 1).numpy())
    q_gram, k_gram = (Num.of(torch.einsum("bthk,bshk->bhts", a, k).numpy()) for a in (q, k))
    c = delta_rule._scan(q_gram, k_gram, heads_first(beta), heads_first(decay), erase)
    return torch.einsum("bhts,bshv->bthv", torch.from_numpy(c.v), v)


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm()).item()


@pytest.mark.parametrize("erase", [True, False])
def test_the_compact_scan_is_the_executed_recursion(erase):
    """The compact scan S_t = V_t B_t K_t^T against `torch_ops.delta_rule`'s direct recursion in float64 (random q, k, v,
    a scalar decay and beta), to rounding; the opposite erasure misses by far more (the check can fire)."""
    gen = torch.Generator().manual_seed(1)
    q, k, v = (torch.randn(2, 6, 3, n, generator=gen, dtype=torch.float64) for n in (5, 5, 4))
    decay, beta = (torch.rand(2, 6, 3, generator=gen, dtype=torch.float64) for _ in range(2))
    direct = executed_delta_rule(q, k, v, decay, beta, erase=erase)
    assert _relative(_compact_read(q, k, v, decay, beta, erase), direct) < 1e-14
    assert _relative(_compact_read(q, k, v, decay, beta, not erase), direct) > 1e-2


def test_the_kernels_c_is_the_executed_ops_output_map(monkeypatch):
    """Shared q = k: the kernel's C (its Grams and gates, deterministic at r^0) equals the executed scan's output map,
    run on keys whose Gram is the kernel's (a factor of K) and the unit values v_s = e_s, so o_t = C_t.; C is not
    trivial (both gates 1/2, the erasure kept, entries off the diagonal from repeated tokens)."""
    calls = []

    def recorded(*args):
        calls.append((args, scan(*args)))
        return calls[-1][1]
    scan = delta_rule._scan
    monkeypatch.setattr(delta_rule, "_scan", recorded)
    _recursion(True)
    assert calls
    for (q_gram, k_gram, beta, alpha, erase), c in calls:
        assert erase and np.allclose(beta.v, 0.5) and np.allclose(alpha.v, 0.5)
        assert np.array_equal(q_gram.v, k_gram.v)
        w, u = np.linalg.eigh(k_gram.v)
        keys = torch.from_numpy(u * np.sqrt(np.clip(w, 0.0, None))[..., None, :]).permute(0, 2, 1, 3)
        p = keys.shape[1]
        units = torch.eye(p, dtype=torch.float64).expand(keys.shape[0], keys.shape[2], p, p).permute(0, 2, 1, 3)
        gates = (torch.from_numpy(x.v).permute(0, 2, 1) for x in (alpha, beta))
        found = executed_delta_rule(keys, keys, units, *gates, erase=True).permute(0, 2, 1, 3)
        assert _relative(torch.from_numpy(c.v), found) < 1e-12
    assert any(np.tril(c.v, -1).any() for _, c in calls)


def test_a_normalised_read_of_independent_q_k_is_refused_not_read_normalised():
    """Separate q, k with an RMSNorm over d_v: o's leading part is the Grams' fluctuation at r^-1/2, and the derivation
    holds the norm's eps at that moment's scale (its eps crossover: eps a fixed fraction of it at every width, not
    dominating it), so the output is o / |o|, a normalised Gaussian scale mixture: every group is refused with that
    reason. Control: shared q = k, C nonzero, the normalised read is a law at r^0."""
    model = _model(gdn(False, normed=True), SGD, BASE)
    assert _limit(model).eps_moments == {"o_norm": -1}
    found = first_order_gains(model, SGD, **PROBE, replicas=1)
    for h, why in found.items():
        assert not isinstance(why, ExactGain) and C_FLUCTUATION in why.reason, (h, why)
    shared = _recursion(True, normed=True)
    normed = shared.values[("o_norm", 0)]
    assert normed.exp == 0 and normed.underived is None and shared.expect(normed, normed, diagonal=True).v.min() > 0
