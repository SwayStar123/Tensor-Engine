"""Break-it regressions for `tp.kernel.first_order_gains`: graphs on which it returned a confidently wrong `ExactGain`,
over-refused or crashed, each asserting which groups are exact and that they are within the executed first step's
1/n-extrapolated band (as `test_tp_kernel_executed`) or, where stated, the particle estimate's (as `test_tp_kernel`)."""
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from scipy import integrate, special

from tensor_engine import ADAM, SGD, Graph, Mono
from tensor_engine.errors import LimitRefusal
from tensor_engine.tp.kernel import ExactGain, first_order_gains
from tensor_engine.tp.law import IDENTITY, Family, Gauss, Law, Num, Term, activation

from .test_tp_kappa import MLP_BASE, PROBE, _model
from .test_tp_kernel import REPLICAS, _paired_miss, _particles
from .test_tp_kernel_attention import _recursion
from .test_tp_kernel_executed import BLOCK, BLOCKS, SEEDS, WIDTH, _executed_blocks, _extrapolated, _miss


def _assert_exact_and_executed(build, optimizer, executed: set, particles: frozenset = frozenset(),
                               unpaired: dict | None = None):
    """Exactly the groups ``executed`` | ``particles`` | ``unpaired`` get an exact a: each of ``executed`` within the
    1/n-extrapolated executed a's band (paired over blocks), each of ``particles`` within the paired band of kappa's
    particle a over the first `REPLICAS` draws (`test_tp_kernel`); kappa's particle runs of each of ``unpaired``
    (group -> reason) are refused with that reason, so they validate nothing."""
    unpaired = unpaired or {}
    model = _model(build(), optimizer, MLP_BASE)
    found = first_order_gains(model, optimizer, **PROBE, replicas=SEEDS)
    assert {h for h, v in found.items() if isinstance(v, ExactGain)} == executed | particles | set(unpaired), found
    for h, why in unpaired.items():
        with pytest.raises(LimitRefusal, match=why):
            _particles(model, optimizer, h)
    for h in executed:
        blocks = np.array(found[h].per_replica).reshape(BLOCKS, BLOCK).mean(axis=1)
        small = _executed_blocks(build, optimizer, h, WIDTH) - blocks
        large = _executed_blocks(build, optimizer, h, 4 * WIDTH) - blocks
        assert _miss(_extrapolated(small, large), found[h].error) <= 0, (h, found[h].a,
                                                                          _extrapolated(small, large).mean())
    for h in particles:
        first = replace(found[h], per_replica=found[h].per_replica[:REPLICAS])
        at_v, at_2v = _particles(model, optimizer, h)
        assert _paired_miss(first, at_v, at_2v) <= 0, (h, first.per_replica, at_2v.mean().item())


def norm_at_eps_order(downstream: bool) -> Graph:
    """An RMSNorm whose mean square is of eps's order at init (both r^0, about 0.4 against eps 1), read by the readout
    or (``downstream``) by a further tanh layer."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h")
    y = g.norm(g.linear(h, n, "W_h"), "ln", eps=1.0)
    if downstream:
        y = g.act(g.linear(y, n, "W_2"), "tanh", name="t")
    g.loss(g.linear(y, d_out, "W_out"))
    return g


@pytest.mark.parametrize("downstream", [False, True], ids=["readout", "downstream"])
def test_a_norm_whose_statistic_is_of_eps_order_keeps_the_statistic_in_its_forward(downstream):
    """The norm's forward at r^0 is x / sqrt(ms + eps); `norm._kernel_scaled` drops ms wherever its smallest row is
    below eps at order r^0 (x / sqrt(eps)), so every group reading the norm's output was given a gain too large by
    about (ms + eps) / eps (W_out: 0.070 against the executed 0.049, 13 standard errors)."""
    _assert_exact_and_executed(lambda: norm_at_eps_order(downstream), SGD,
                               {"W_in", "W_h", "ln", "W_out"} | ({"W_2"} if downstream else set()))


def norm_cancelled_on_one_position() -> Graph:
    """d = attend(probs, v) - v under the causal mask: exactly zero at position 0 (it attends only to itself), of unit
    order elsewhere; its RMSNorm is added to the embedding's residual and read by the readout."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in), n, "embed")
    s = g.contract(g.linear(h, n, "W_q"), g.linear(h, n, "W_k"), over=n, name="scores", scale=None,
                   free_axes=("width",))
    v = g.linear(h, n, "W_v")
    d = g.add(g.attend(g.softmax(s, "probs"), v, "attn"), g.scale(v, Mono(), "neg_v", base_factor=-1.0), name="d")
    g.loss(g.linear(g.add(h, g.norm(d, "ln"), name="res"), d_out, "unembed"))
    return g


MOVED = "ln@0: its mean square is zero at init .*, and the step moves it"


@pytest.mark.slow
@pytest.mark.parametrize("optimizer, particles, unpaired",
                         [(ADAM, frozenset(), {}), (SGD, frozenset({"ln"}), {"W_v": MOVED})],
                         ids=["adam", "sgd"])
def test_a_norm_cancelled_on_some_rows_is_not_zero_on_the_others(optimizer, particles, unpaired):
    """`norm._kernel_scaled` read a statistic cancelled on any row as an exactly zero output on every row, so the
    readout's gradient factor lost the norm's unit-RMS output on positions 1.. (Adam's unembed a too large: its step's
    entry variance misses those rows' share; 1.60 against the executed 1.33, 4.7 standard errors); and its backward
    refused every group upstream, though on a cancelled row (eps at the statistic's order) the first derivative is
    g / sqrt(eps). SGD's ln against the particles: its a's batch scatter exceeds its mean, so a block of
    `BLOCK` seeds can have E[a] <= 0, where `kappa.executed` has no quadratic optimum and refuses; W_v's particle runs
    are refused (the limit reads its step as moving the cancelled row's statistic: `LimitModel.record_reach`), so its
    exact a is checked against nothing here. Refused: W_q, W_k
    (a -> 0, attend's placeholder); Adam's ln (its factor g y is not Gaussian) and W_v (its sign gain's Gram sums
    1 / sqrt(eps)-sized terms, eps the machine's, that cancel across rows of repeated tokens beyond its rounding)."""
    _assert_exact_and_executed(norm_cancelled_on_one_position, optimizer, {"embed", "unembed"}, particles, unpaired)


def bias_on_a_split_axis() -> Graph:
    """A bias along the fixed axis of a split of the hidden layer, merged back and read out."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    m, f = g.dim("split", width=1), g.dim("copy")
    h = g.reshape(g.linear(g.input("x", d_in), n, "W_in"), (m, f), "split")
    h = g.bias(h, "b", dims=(f,))
    g.loss(g.linear(g.reshape(h, (n,), "merge"), d_out, "W_out"))
    return g


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_a_gradient_factor_off_its_particle_is_summed_over_it(optimizer):
    """b's gradient sums the split's particle, which b does not carry (`Recursion.record`); its mean is zero, so the
    sum is CLT-led, a random fixed vector at leading order: b is refused with that reason (it crashed with a gram not
    over the particle), the matrices stay exact."""
    base = {**MLP_BASE, "split": 4, "copy": 4}
    found = first_order_gains(_model(bias_on_a_split_axis(), optimizer, base), optimizer, **PROBE, replicas=2)
    assert isinstance(found["W_in"], ExactGain) and isinstance(found["W_out"], ExactGain), found
    assert "CLT sum is a random fixed tensor" in found["b"].reason, found["b"]


def test_a_gradient_factor_off_its_particle_with_a_nonzero_mean_is_its_lln_sum():
    """b's factor silu(G) over the split's particle m (rows of standard deviations 0.5 to 2): recorded as its sum over
    m, n E[silu(sigma Z)] at r^1 (n m's base size), against an independent quadrature of that expectation; a sum
    missing n, or one at sigma's variance read as its standard deviation, is outside the bound. (No supported graph
    reaches this at init: there every gradient is a centred image of the loss residual, so its mean is zero.)"""
    base = {**MLP_BASE, "split": 4, "copy": 4}
    recursion = _recursion(bias_on_a_split_axis(), base)
    op = next(op for op in recursion.limit.graph.ops if op.kind == "bias")
    axes = recursion.axes(op.output)
    grow, sizes = recursion.shaped(axes)
    sigma = np.linspace(0.5, 2.0, int(np.prod(sizes)))
    family = Family(grow)
    family.extend(Num.of(np.diag(sigma ** 2)), Num.of(np.zeros((len(sigma), 0))))
    law = Law(axes, sizes, grow, Fraction(0), (Term(Num.of(np.ones(len(sigma))),
                                                    ((IDENTITY, Gauss.leaf(family, np.arange(len(sigma)))),)),))
    recursion.record(op, 0, [(law.apply(activation("silu", "b"), "b"), tuple(op.param.shape))])
    ((summed, _),) = recursion.records[op.param.name][0]
    assert summed.grow is None and summed.exp == 1, summed

    def mean(s):
        return integrate.quad(lambda z: s * z * special.expit(s * z) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi),
                              -np.inf, np.inf, epsabs=1e-13)[0]
    found, n = summed.values(), base["split"]
    bound = found.e.reshape(-1) + 1e-9
    right = n * np.array([mean(s) for s in sigma])
    assert np.all(np.abs(found.v.reshape(-1) - right) <= bound), (found.v, right)
    for wrong in (right / n, n * np.array([mean(s * s) for s in sigma])):
        assert np.any(np.abs(found.v.reshape(-1) - wrong) > bound)
