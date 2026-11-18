"""`tp.kernel` on softmax attention: a head contracted over its growing head dim against `tp.kappa`'s particle estimate
(paired per replica), a negative control, and the refusals (random scores at r^0, a fixed head dim)."""
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache

import numpy as np
import pytest

from tensor_engine import ADAM, SGD, Graph, Mono
from tensor_engine.errors import KernelRefused
from tensor_engine.primitives import of
from tensor_engine.sde import Undetermined
from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine.tp import kappa
from tensor_engine.tp.kernel import ExactGain, first_order_gains
from tensor_engine.tp.law import IDENTITY, Family, Gauss, Law, Num, Recursion, Term
from tensor_engine.tp.program import LimitModel

from .test_tp_kappa import PROBE, _model
from .test_tp_kernel import REPLICAS, _paired_miss, _particles
from .tp_models import attention_graph

BASE = {"in": 8, "hidden": 16, "out": 8}
A_TO_ZERO = "does not move the logits at leading order (a -> 0 in the limit)"


def head(shared_qk: bool = False, scale: Mono | None = None, regrouped_q: bool = False) -> Graph:
    """One attention head whose head dim is the growing width (heads fixed at one), on a residual stream, a final
    RMSNorm and a readout; ``scale`` None: the derived score factor; ``regrouped_q``: q split as (growing 4, fixed 4)
    and merged back (the identity)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in), n, "embed")
    q = g.linear(h, n, "W_q")
    if regrouped_q:
        q = g.reshape(g.reshape(q, (g.dim("split", width=1), g.dim("copy")), "q_split"), (n,), "q_merge")
    k = g.linear(h, n, "W_k", shared="W_q" if shared_qk else None)
    s = g.contract(q, k, over=n, name="scores", scale=scale, free_axes=("width",))
    o = g.attend(g.softmax(s, "probs"), g.linear(h, n, "W_v"), "attn")
    g.loss(g.linear(g.norm(g.add(h, g.linear(o, n, "W_o"), "res"), "ln_f"), d_out, "unembed"))
    return g


# per case: shared q / k, the optimizer, group -> the refusal the kernel derives (absent: exact), group -> the lr error
# its paired band excludes where 20% does not (the shared case's embed and ln_f: a small a, 0.012, whose band at these
# sizes is wider than 20% of it)
CASES = {
    "independent-sgd": (False, SGD, {"W_q": A_TO_ZERO, "W_k": A_TO_ZERO}, {}),
    "shared-sgd": (True, SGD, {"W_q": A_TO_ZERO}, {"embed": 1.5, "ln_f": 1.5}),
    "independent-adam": (False, ADAM, {"W_q": A_TO_ZERO, "W_k": A_TO_ZERO,
                                       "ln_f": "Adam's first step on gradient factors [None]"}, {}),
}


@lru_cache(maxsize=None)
def _case(name: str) -> tuple:
    shared, optimizer, _, _ = CASES[name]
    model = _model(head(shared), optimizer, BASE)
    return model, first_order_gains(model, optimizer, **PROBE, replicas=REPLICAS)


@pytest.mark.slow
@pytest.mark.parametrize("name", list(CASES))
def test_each_group_is_exact_against_the_particles_or_refused_with_its_reason(name):
    """Exact groups within the paired band of kappa's particle a; the groups whose gradient reaches them only through
    the score gradient's CLT fluctuation (W_q, W_k) refused for a -> 0, as kappa's estimator refuses them (R5); a 20%
    lr error (the case's stated larger one for its named groups) outside the band."""
    _, optimizer, refused, wider = CASES[name]
    model, exact = _case(name)
    for h, found in exact.items():
        if h in refused:
            assert isinstance(found, Undetermined) and refused[h] in found.reason, (h, found)
            continue
        assert isinstance(found, ExactGain), (h, found)
        at_v, at_2v = _particles(model, optimizer, h)
        assert _paired_miss(found, at_v, at_2v) <= 0, (h, found.a, at_2v.mean().item())
        error = wider.get(h, 1.2)
        wrong = replace(found, a=error * found.a, per_replica=tuple(error * a for a in found.per_replica))
        assert _paired_miss(wrong, at_v, at_2v) > 0, (h, error)
    for h in (h for h, why in refused.items() if why == A_TO_ZERO):
        found = kappa.first_steps(model, optimizer, **PROBE, replicas=2, groups={h})[h]
        assert isinstance(found, Undetermined) and A_TO_ZERO in found.reason, (h, found)


def test_a_placeholder_gradient_keeps_its_order_through_a_regroup():
    """q split and merged back is q: every group's a is the plain head's, W_q's placeholder gradient (attend's) read
    through the split at its order (a -> 0), not refused as a tensor shared across coordinates."""
    plain = first_order_gains(_model(head(), SGD, BASE), SGD, **PROBE, replicas=1)
    regrouped = first_order_gains(_model(head(regrouped_q=True), SGD, {**BASE, "split": 4, "copy": 4}), SGD, **PROBE,
                                  replicas=1)
    assert A_TO_ZERO in regrouped["W_q"].reason, regrouped["W_q"]
    for h, found in plain.items():
        if isinstance(found, ExactGain):
            assert isinstance(regrouped[h], ExactGain) and np.isclose(regrouped[h].a, found.a, rtol=1e-9), h
        else:
            assert regrouped[h].reason == found.reason, h


def _recursion(graph: Graph, base: dict, optimizer=SGD) -> Recursion:
    model = _model(graph, optimizer, base)
    limit = LimitModel(model.graph, model.derivation, model.rules, optimizer, dict(model.shape.base), {},
                       dict(model.shape.ratios), base_lr=1.0, base_eps=DEFAULT_EPS, virtual=1)
    return Recursion(limit, PROBE["batch"], PROBE["seq_len"])


def _gaussian(axes: tuple, sizes: tuple, grow) -> Law:
    """A standard Gaussian on its own family, independent across rows."""
    rows = int(np.prod(sizes))
    family = Family(grow)
    family.extend(Num.of(np.eye(rows)), Num.of(np.zeros((rows, 0))))
    return Law(axes, sizes, grow, Fraction(0),
               (Term(Num.of(np.ones(rows)), ((IDENTITY, Gauss.leaf(family, np.arange(rows))),)),))


def test_random_scores_at_r0_are_refused_with_the_softmax_dimension():
    """Independent r^0 operands under a 1 / sqrt(n) factor: the LLN part is zero and the CLT fluctuation is at r^0
    (random scores), refused naming the softmax's dimension (the derived init keeps it below r^0: W_q, W_k at
    r^-3/4)."""
    recursion = _recursion(head(scale=Mono.of(width=Fraction(-1, 2))), BASE)
    op = recursion.limit.graph.tensors["scores"].producer
    (n,) = op.attrs["over"]
    shape = ("B", "P", n), (PROBE["batch"], PROBE["seq_len"]), n
    with pytest.raises(KernelRefused) as refusal:
        of(op).kernel(op, recursion, [_gaussian(*shape), _gaussian(*shape)], 0, "scores@0")
    assert (f"its LLN part is zero and its CLT fluctuation is of order r^0: random scores at r^0, each row's softmax an "
            f"integral over a jointly Gaussian score vector of dimension the keys it sees (up to {PROBE['seq_len']})"
            ) in str(refusal.value)


def test_scores_over_a_fixed_head_dim_are_refused_with_the_integral_dimension():
    """Heads as particles at a fixed head dim (8): the scores' kernel refuses, naming the per-head integral's dimension
    8 (2 + keys of both rows), up to 8 (2 P + 2)."""
    base = {"vocab": 8, "d_model": 16, "heads": 4, "head_dim": 8, "d_ff": 16}
    recursion = _recursion(attention_graph(), base)
    op = recursion.limit.graph.tensors["scores"].producer
    heads, head_dim = op.inputs[0].dims
    q = _gaussian(("B", "P", heads, head_dim), (PROBE["batch"], PROBE["seq_len"], base["head_dim"]), heads)
    with pytest.raises(KernelRefused) as refusal:
        of(op).kernel(op, recursion, [q, q], 0, "scores@0")
    p = PROBE["seq_len"]
    assert (f"scores contracted over the fixed axes ['head_dim'] of each heads particle: a pair moment of its softmax "
            f"weights is an integral over the particle's (q, k) law of dimension 8 x (2 + the keys both rows see), up "
            f"to {8 * (2 * p + 2)} at {p} positions") in str(refusal.value)


@pytest.mark.parametrize("drop", [Fraction(-1, 4), Fraction(-1, 2)], ids=["above-clt", "at-clt"])
def test_an_operand_part_dropped_beside_its_leading_order_bounds_the_zero_lln_scores(drop):
    """q = a + r^drop k (a independent of k): the sum keeps a and records the dropped part (`Law.below`). Under an
    r^-3/4 factor the CLT order of q . k is r^-1/4, while the dropped part's LLN term n E[k k'] is at r^(drop + 1/4):
    at drop -1/4 that is a nonzero r^0 score (the recursion's own value for that part alone), so the zero LLN part does
    not make the scores zero and they are refused; at drop -1/2 it is below r^0 and the scores are zero."""
    recursion = _recursion(head(scale=Mono.of(width=Fraction(-3, 4))), BASE)
    op = recursion.limit.graph.tensors["scores"].producer
    (n,) = op.attrs["over"]
    shape = ("B", "P", n), (PROBE["batch"], PROBE["seq_len"]), n
    a, k = _gaussian(*shape), _gaussian(*shape)
    q = a + k.scale(1.0, drop)
    assert q.exp == 0 and q.below == drop and len(q.terms) == len(a.terms), q
    part = of(op).kernel(op, recursion, [k.scale(1.0, drop), k], 0, "scores@0")
    assert part.exp == drop + Fraction(1, 4) and np.abs(part.values().v).max() > 0.5, part.exp
    if drop + Fraction(1, 4) < 0:
        assert of(op).kernel(op, recursion, [q, k], 0, "scores@0").exp is None
        return
    with pytest.raises(KernelRefused) as refusal:
        of(op).kernel(op, recursion, [q, k], 0, "scores@0")
    assert (f"its operands' parts below their leading order, at r^{drop} in their product, are not carried: their LLN "
            "term, of order r^0, is not derived") in str(refusal.value)
