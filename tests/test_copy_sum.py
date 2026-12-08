"""The sum over repeated uses (`expand` backward, `claims.BROADCAST_BACKWARD_SUM`): coherent where training has built a part of
the copies' gradients that they share, a CLT sum otherwise (todo P0.7.1).

The reading is derived per expand op from the graph (`provenance.copy_common`: a trainable weight, not upstream of the expand,
on or after a consumer of its copies) and applies at the training gradient scale only; at init the sum is read CLT,
under the stated `uncorrelated copy gradients`, where a random source separates the copies and a readout reads them;
copies nothing separates are identical, a coherent sum at either scale; others read coherent, a stated upper bound
(`provenance.copy_sums`). Checked against (1) the Tensor Programs limit of the same graph (`tp.program`, which the
engine's reading did not enter) and
(2) finite-width execution (`experiments/copy_gradient.py`: the gradient at the shared value's output along width over
independent seed sets (`tests/slope_null.py`), Adam and SGD).
"""
import gc
import math
import statistics
from dataclasses import replace
from fractions import Fraction
from typing import NamedTuple

import numpy as np
import pytest
import torch

from experiments.copy_gradient import CASES, fraction_trajectories
from tensor_engine import (ADAM, SGD, Assumptions, BroadcastMean, Graph, Mono, derive_for, parameterize, provenance,
                           solve)
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.assumptions import (COEFFICIENT_GRADIENT_INDEPENDENCE, EXACT_COPIES, UNCORRELATED_COPY_GRADIENTS,
                                      GradientScale)
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import mono_max
from tensor_engine.graph import total_size
from tensor_engine.bounds import bounds
from tensor_engine.rules import sum_gains
from tensor_engine.tp.finite import finite_trace
from tensor_engine.tp.program import LimitModel
from tensor_engine.validate import Check, gradient_reading
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives.depth_read import ORTHOGONAL_KEYS
from tests import bands
from tests.cached import cache, copied
from tests.slope_null import SETS, Mean, log_slope
from tests.tp_checks import converged, half_order, limit_vs_finite, series_at, visible_rms


def test_copy_common_is_derived_from_which_weights_train():
    assert provenance.copy_common(M.copy_sum()) == ["v_rep"]
    assert provenance.copy_common(M.copy_sum(trainable=False)) == []
    assert provenance.copy_common(M.deep_transformer(kv_groups=True)) == ["k_rep", "v_rep"]       # grouped-query attention
    assert provenance.copy_common(M.deep_transformer()) == []                                       # no expand at all
    # GQA's copies (and the norms' gains over heads): separated and read out, CLT at init (executed, untied and tied:
    # the v_rep copies' mean fraction falls as r^-0.52, r^-0.49, experiments/copy_gradient.py)
    for tied in (False, True):      # a tied head reads them as an independent one does (`test_any_readout_...`)
        sums = {c.site: (c.identical, c.bound, c.mean)
                for c in provenance.copy_sums(M.deep_transformer(kv_groups=True, tied=tied))}
        assert {"k_rep", "v_rep"} <= sums.keys() and set(sums.values()) == {(False, None, False)}, sums


def _grads(trainable: bool, optimizer, **assumptions):
    """The shared value's gradient at the training scale and at init (where every sum is CLT)."""
    return tuple(derive_for(M.copy_sum(trainable), optimizer, Assumptions(gradient_scale=scale, **assumptions))
                 .params["V"].grad for scale in ("training", "init"))


SEPARATIONS = ("readout", "readout_tanh", "readout_norm")
GROWTH_SEEDS = 64       # `bands.ratio_bootstrap`'s least: the t band misses the skewed contrasts' rate at 8


def _identical_copies(growing: bool = True, shared: str | None = None, separated: str | None = None) -> Graph:
    """tok -> E -> expand into copies (``growing``: with width) -> (``shared``: a primitive whose parameter w over the
    features the copies share) -> tanh -> loss; ``separated``: -> W_c, a per-copy random weight (the copies among its in
    dims) -> tanh -> loss ("direct"), or -> a random readout W_out (then a tanh or a norm over its fixed outputs) ->
    loss (`SEPARATIONS`)."""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=8), g.dim("n", base_size=16)
    copies = g.dim("copies", width=1, base_size=2) if growing else g.dim("copies", base_size=2)
    x = g.expand(g.linear(g.input("tok", vocab), n, "E"), (copies, n), "x_c", new=(0,))
    if shared is not None:
        x = {"bias": lambda: g.bias(x, "w", (n,)), "gain": lambda: g.gain(x, "w", (n,)),
             "norm": lambda: g.norm(x, "w", over=(n,), gain_dims=(n,)),
             "lerp": lambda: g.lerp(x, g.act(x, "tanh", "t"), "lerp", "w", dims=(n,))}[shared]()
    if separated is not None:
        x = g.act(g.linear(x, g.dim("h", width=1, base_size=16), "W_c"), "tanh")
    if separated in SEPARATIONS:
        x = g.linear(x, g.dim("out", base_size=8), "W_out")
        x = {"readout": lambda: x, "readout_tanh": lambda: g.act(x, "tanh"),
             "readout_norm": lambda: g.norm(x, "ln", gain=False)}[separated]()
    g.loss(x if separated is not None else g.act(x, "tanh"), CROSS_ENTROPY)
    return g


def _differing_copies(readout: bool, deep: bool = False, mid: bool = False) -> Graph:
    """tok -> E -> W_c (out: heads growing x n, a per-copy random projection) -> gain w over n -> tanh -> (``mid``:
    W_mid to a dim growing along depth -> tanh ->) (``readout``: W_out, its output growing along depth where ``deep``
    ->) loss: w's gradient sums over copies apart in the forward."""
    g = Graph()
    n = g.dim("n", base_size=16)
    copies = g.dim("copies", width=1, base_size=2)
    x = g.linear(g.linear(g.input("tok", g.dim("vocab", base_size=8)), n, "E"), (copies, n), "W_c")
    x = g.act(g.gain(x, "w", (n,)), "tanh")
    if mid:
        x = g.act(g.linear(x, g.dim("d_mid", base_size=8, depth=1), "W_mid"), "tanh")
    out = g.dim("out", base_size=8, depth=int(deep))
    g.loss(g.linear(x, out, "W_out") if readout else x, CROSS_ENTROPY)
    return g


def _executed_growth(graph: Graph, at: Assumptions | None, rules=None, target: bool = True, of: str = "E",
                     ratios: tuple[int, int] = (4, 64)) -> tuple[float, list[list[float]]]:
    """The width slope of the gradient RMS of ``of`` and its band (E: at its output; a broadcast parameter: its own;
    GraphModel float64; loss |y - t|^2 / 2 summed over the loss inputs, t a fixed Gaussian target over y's last dim, alike in
    every copy, or zero; a dense input "d" standard Gaussian) between ``ratios``, the RMS over GROWTH_SEEDS at each;
    run at the derivation under ``at``, or with ``rules`` and no derivation; with each ratio's per-seed mean squares."""
    d = None if rules is not None else derive_for(graph, SGD, at)
    rules = rules if rules is not None else parameterize(d, SGD)
    base = {"vocab": 8, "n": 16, "copies": 2, "h": 16, "out": 8}
    rms = []
    for ratio in ratios:
        runs = []
        for seed in range(GROWTH_SEEDS):
            torch.manual_seed(seed)
            model = GraphModel(graph, d, rules, Shape(base, {"width": ratio}, {})).double()
            data = {"d": torch.randn(1, 1, *(base[k.name] * ratio ** int(k.size.get("width")) for k in
                                             graph.tensors["d"].dims), dtype=torch.float64)} if "d" in graph.tensors else {}
            ys, rec = model.forward(torch.tensor([[3]]), record=True, retain_grad=True, inputs=data)
            sum((y - torch.randn(y.shape[-1], generator=torch.Generator().manual_seed(seed), dtype=y.dtype) * target)
                .pow(2).sum() / 2 for y in ys).backward()
            grad = rec[of][0].grad if of == "E" else dict(model.named_parameters())[f"params.{of}__0"].grad
            runs.append(float(grad.pow(2).mean()))
        rms.append(runs)
    span = np.log(ratios[-1] / ratios[0])
    slope = 0.5 * np.log(np.mean(rms[-1]) / np.mean(rms[0])) / span
    return float(slope), rms


def _at_slope(growth, slope: float, ratios: tuple[int, int] = (4, 64), tests: int = 1) -> None:
    """The executed ``growth`` (`_executed_growth` between ``ratios``) is width^``slope``: its mean squares' ratio, the
    seeds as paired rows, against (ratios[1] / ratios[0])^(2 slope) by the bootstrap-t (the seeds' contrasts are skewed:
    up to -2.4 over 160 seeds) (``tests``: the bands the calling test asserts)."""
    measured, (small, large) = growth
    low, high = bands.ratio_bootstrap(large, small, (ratios[1] / ratios[0]) ** (2 * slope), tests)
    assert low <= np.mean(large) / np.mean(small) <= high, (measured, slope)


def _coherent(growth, ratios: tuple[int, int, int], tests: int = 1) -> None:
    """A coherent sum at finite K: K copies' summed mean square is a K + b K^2 (K the width ratio's multiple), a and b
    solved per seed from the two smaller ``ratios`` predict the largest, the paired contrast against that prediction by
    the bootstrap-t; the incoherent law b = 0 (a K from the smallest ratio) must be rejected."""
    small, middle, large = (np.asarray(m) for m in growth[1])
    r1, r2, r3 = ratios
    b = (middle / r2 - small / r1) / (r2 - r1)
    predicted = (small / r1 - b * r1) * r3 + b * r3 ** 2
    low, high = bands.ratio_bootstrap(large, predicted, 1.0, tests)
    assert low <= large.mean() / predicted.mean() <= high, (large.mean() / predicted.mean(), low, high)
    incoherent = small * r3 / r1
    low, high = bands.ratio_bootstrap(large, incoherent, 1.0, tests)
    assert not low <= large.mean() / incoherent.mean() <= high, (large.mean() / incoherent.mean(), low, high)


@pytest.mark.parametrize("separated", [None, *SEPARATIONS])
def test_identical_copies_sum_coherently_and_separated_ones_as_clt_executed(separated):
    """Nothing after the expand separates the copies: their gradients are identical (tanh(x) tanh'(x) in each), so E's
    gradient sums them coherently (`provenance.copy_sums`, read through `Assumptions.init_coherent`), at either
    gradient scale, with `uncorrelated copy gradients` not stated. A per-copy random weight after the expand separates
    them where a readout (then a tanh or a norm over its fixed outputs) reads them: a CLT sum, the assumption stated.
    E's executed gradient grows with width at the engine's exponent (measured 1.00 against 1; -0.51, -0.47 against
    -1/2; 0.03 against 0), half an order away from the other reading's (the copies' sum read the other way)."""
    g = _identical_copies(separated=separated)
    for scale in ("init", "training"):
        d = derive_for(g, SGD, Assumptions(gradient_scale=scale))
        assert ("x_c" in {t.name for t, _ in d.assumptions.init_coherent}) is (separated is None)
        assert (UNCORRELATED_COPY_GRADIENTS in d.param_stated["E"]) is (separated is not None)
    at = Assumptions(gradient_scale="init")
    engine = derive_for(g, SGD, at)
    other = derive_for(g, SGD, replace(at, init_coherent=() if separated is None else (
        (g.tensors["x_c"], provenance.coherent_at_init(g, every=True)["x_c"]),)))
    expected, competing = (float(x.grad["E"].get("width")) for x in (engine, other))
    assert abs(expected - competing) == 0.5
    assert ("coherent copies at x_c" in {s.name for s in other.stated}) is (separated is not None)
    shape = Shape({"vocab": 8, "n": 16, "copies": 2, "h": 16, "out": 8}, {"width": 4}, {})
    rules = parameterize(engine, SGD)
    assert GraphModel(g, None, rules, shape).init_coherent == GraphModel(g, engine, rules, shape).init_coherent
    _at_slope(_executed_growth(g, at), expected)


def _readout_by(weight: str, residual: bool = False) -> Graph:
    """tok -> E -> expand into copies -> W_c (a per-copy weight) -> loss, read out by ``weight``: "W_c" (into fixed
    outputs, the separating weight its own readout), or "E" (-> into fixed h -> tanh -> W_b -> (``residual``: + E's
    output) -> a head tied to E, the weight the copies read; with the residual a coherent contraction, reading E's own
    column)."""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=8), g.dim("n", width=1, base_size=16)
    e = g.linear(g.input("tok", vocab), n, "E")
    x = g.expand(e, (g.dim("copies", width=1, base_size=2), n), "x_c", new=(0,))
    if weight == "W_c":
        g.loss(g.linear(x, g.dim("out", base_size=8), "W_c"))
        return g
    b = g.linear(g.act(g.linear(x, g.dim("h", base_size=16), "W_c"), "tanh"), n, "W_b")
    g.loss(g.linear(g.add(e, b, "s") if residual else b, vocab, "head", shared="E", scale=None, free_axes=("width",)))
    return g


@pytest.mark.parametrize("weight, residual", [("W_c", False), ("E", False), ("E", True)])
def test_any_readout_reads_separated_copies_as_mean_zero_executed(weight, residual):
    """A readout whose weight is not independent of the copies (the separating weight itself; a tied head the copies
    read, coherent through the residual) still reads them mean-zero: the Stein term through it carries the weight's
    variance. The engine reads the sum CLT (its RMS K^1/2 times a copy's), against K for a coherent sum; executed, the
    ratio's slope in K (Gaussian target, four seeds, K = 8 to 128) is 1/2 (measured 0.50, 0.49, 0.51)."""
    g = _readout_by(weight, residual)
    d = derive_for(g, SGD, Assumptions(gradient_scale="init"))
    assert "x_c" not in {t.name for t, _ in d.assumptions.init_coherent}
    assert UNCORRELATED_COPY_GRADIENTS in d.param_stated["E"]
    rules = parameterize(d, SGD)
    ratios = []
    for ratio in (4, 64):
        sums = copies = 0.0
        for seed in range(4):
            torch.manual_seed(seed)
            model = GraphModel(g, d, rules, Shape({"vocab": 8, "n": 16, "copies": 2, "h": 16, "out": 8},
                                                  {"width": ratio}, {})).double()
            (y,), rec = model.forward(torch.tensor([[3]]), record=True, retain_grad=True)
            t = torch.randn(y.shape[-1], generator=torch.Generator().manual_seed(seed), dtype=y.dtype)
            ((y - t).pow(2).sum() / 2).backward()
            grad = rec["x_c"][0].grad
            sums, copies = sums + float(grad.sum(-2).pow(2).mean()), copies + float(grad.pow(2).mean())
        ratios.append(np.sqrt(sums / copies))
    assert np.log(ratios[1] / ratios[0]) / np.log(16) == pytest.approx(0.5, abs=0.1)


def test_a_readout_mixed_with_a_separating_weights_other_use_is_read_coherent():
    """A fixed-size loss input adding a readout of the copies to the separating weight W_c's use on other copies: the
    Stein term in W_c reaches the loss beside the copies, not derived mean-zero: read coherent, a stated upper bound;
    a given init_coherent leaving it out is refused."""
    g = Graph()
    vocab, n, out = g.dim("vocab", base_size=8), g.dim("n", base_size=16), g.dim("out", base_size=8)
    copies = g.dim("copies", width=1, base_size=2)
    tok = g.input("tok", vocab)
    reads = [g.linear(g.expand(g.linear(tok, n, e), (copies, n), f"{e}_c", new=(0,)), out, f"W_c{e}",
                      shared="W_cE" if e == "F" else None) for e in "EF"]
    g.loss(g.act(g.add(*reads, "y"), "tanh"))
    d = derive_for(g, SGD)
    assert "E_c" in {t.name for t, _ in d.assumptions.init_coherent}
    assert "an upper bound" in {s.name: s.statement for s in d.stated}["coherent copies at E_c"]
    with pytest.raises(DerivationError, match="E_c: its copies' gradients are neither identical nor of mean zero"):
        derive_for(g, SGD, Assumptions(init_coherent=()))


def _data_separated(readout: bool) -> Graph:
    """tok -> E -> expand into copies -> tanh(x_c d), d a dense graph input over (copies, n), an operand read directly
    (no op's output: `provenance.read_apart` reads it) -> (``readout``: W_out ->) loss: the copies apart only by data."""
    g = Graph()
    n, copies = g.dim("n", base_size=16), g.dim("copies", width=1, base_size=2)
    x = g.expand(g.linear(g.input("tok", g.dim("vocab", base_size=8)), n, "E"), (copies, n), "x_c", new=(0,))
    z = g.act(g.mul(x, g.input("d", (copies, n), encoding="dense")), "tanh")
    g.loss(g.linear(z, g.dim("out", base_size=8), "W_out") if readout else z, CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("readout", [True, False])
def test_copies_apart_only_by_data_are_mean_zero_only_through_a_readout_executed(readout):
    """Data separates the copies but gives no zero mean: d tanh'(x d) tanh(x d) is even in d. Without a readout the
    sum is read coherent, a stated upper bound (engine n^1, measured 1.01 with a zero target); a random
    readout W_out makes each copy's gradient mean-zero, a CLT sum (engine n^0, the coherent reading n^1/2; measured
    -0.01 with a Gaussian target)."""
    g, at = _data_separated(readout), Assumptions(gradient_scale="init")
    d = derive_for(g, SGD, at)
    assert ("coherent copies at x_c" in {s.name for s in d.stated}) is not readout
    assert (UNCORRELATED_COPY_GRADIENTS in d.param_stated["E"]) is readout
    expected = float(d.grad["E"].get("width"))
    assert expected == (0 if readout else 1)
    _at_slope(_executed_growth(g, at, target=readout), expected)


def _gated_copies(stopped: bool) -> Graph:
    """``stopped``: tok -> E -> expand into copies -> W_c -> tanh -> W_out -> loss, and the copies also through a
    stop_gradient -> tanh -> a second loss (no gradient flows back along it); else the copies weighted by a sigmoid of
    another lookup and summed over (a mix) -> W_out -> loss."""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=8), g.dim("n", base_size=16)
    copies, out = g.dim("copies", width=1, base_size=2), g.dim("out", base_size=8)
    x = g.expand(g.linear(g.input("tok", vocab), n, "E"), (copies, n), "x_c", new=(0,))
    if stopped:
        h = g.act(g.linear(x, g.dim("h", width=1, base_size=16), "W_c"), "tanh")
        g.loss(g.linear(h, out, "W_out"))
        g.loss(g.act(g.stop_gradient(x, "sg"), "tanh"), CROSS_ENTROPY)
    else:
        w = g.act(g.linear(g.input("other", vocab), copies, "W"), "sigmoid", name="w")
        g.loss(g.linear(g.mix(w, x, copies, "sum"), out, "W_out"))
    return g


@pytest.mark.parametrize("stopped", [True, False])
def test_copy_gradients_through_a_stop_gradient_or_a_positive_mix_executed(stopped):
    """A loss the copies reach only through a stop_gradient reads none of their gradient: the readout W_out alone reads
    them, a CLT sum (engine n^-1/2, measured -0.51). A mix over the copies by sigmoid weights (mean 1/2, no readout of
    the copies' own) gives each copy w_c u, u common: the sum is coherent, read so as a stated upper bound (engine n^1,
    measured 1.07; the CLT reading's n^1/2 under-states it), E's gradient not attained
    (`solve.unattained_gradients`)."""
    g, at = _gated_copies(stopped), Assumptions(gradient_scale="init")
    d = derive_for(g, SGD, at)
    assert ("coherent copies at x_c" in {s.name for s in d.param_stated["E"]}) is not stopped
    assert ("E" in d.unattained_grads[0]) is not stopped
    expected, growth = float(d.grad["E"].get("width")), _executed_growth(g, at)
    _at_slope(growth, expected)
    if not stopped:
        assert growth[0] - (expected - 0.5) > 0.3       # the CLT reading, half an order below, under-states it


def test_a_bound_beside_a_lower_order_attained_path_is_not_attained_executed():
    """E feeds copies a per-copy W_c reads straight into the loss (a bounded coherent sum, n^1) and a readout W_d (an
    attained path of lower order): the attained path does not reach the bound's order, so E's gradient and update are
    upper bounds (`solve._attained_by_order`), not checked two-sided. Executed, E's gradient grows below the bound
    (0.73 with a Gaussian target, 0.80 with a zero one, against n^1)."""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=8), g.dim("n", base_size=16)
    e = g.linear(g.input("tok", vocab), n, "E")
    x = g.expand(e, (g.dim("copies", width=1, base_size=2), n), "x_c", new=(0,))
    g.loss(g.act(g.linear(x, g.dim("h", width=1, base_size=16), "W_c"), "tanh"), CROSS_ENTROPY)
    g.loss(g.linear(e, g.dim("out", base_size=8), "W_d"))
    at = Assumptions(gradient_scale="init")
    d = derive_for(g, SGD, at)
    assert "E" in d.unattained_grads[0] and "E" in d.unattained_grads[1] and d.attained_delta.get("E") is None
    assert not {"W_c", "W_d"} & d.unattained_grads[0]          # the control: their own gradients are attained
    assert {("grad", "E"), ("param", "E"), ("delta", "E")} <= set(bounds(d, d, "width", None))
    expected = float(d.grad["E"].get("width"))
    for target in (True, False):
        assert _executed_growth(g, at, target=target)[0] < expected        # the bound holds, not attained


def _normalised_zero_branch(kind: str) -> Graph:
    """h = norm(W_in x) of ``kind``, then h + W_down relu(W_up h) with W_down zero at init, read out by W_out."""
    g = Graph()
    n = g.dim("n", width=1, base_size=16)
    h = g.norm(g.linear(g.input("x", g.dim("in", base_size=8)), n, "W_in"), "h", gain=False, kind=kind)
    branch = g.linear(g.act(g.linear(h, n, "W_up"), "relu", name="a"), n, "W_down", zero_init=True)
    g.loss(g.linear(g.add(h, branch, "y"), g.dim("out", base_size=2), "W_out"))
    return g


def test_a_gradient_led_by_a_zero_init_weights_grown_part_is_not_attained():
    """h = F.normalize(W_in x) (coordinates n^-1/2), then h + W_down relu(W_up h) with W_down zero at init (archfuzz
    "normalised-stream layer before a residual MLP"): h's derived gradient n^-1/2 comes through W_down's grown part,
    its identity path is n^-1; so h's and W_in's gradients are upper bounds at init (`solve._attained_by_order`). The
    control, an rms-normalised h (unit coordinates): the identity path reaches the order, both attained."""
    for kind, bounded in (("l2", True), ("rms", False)):
        d = derive_for(_normalised_zero_branch(kind), ADAM, Assumptions(gradient_scale="init"))
        one_sided = set(bounds(d, d, "width", None))
        want = "a bound" if bounded else "attained"
        assert ("W_in" in d.unattained_grads[0]) == bounded, f"{kind}: W_in's gradient should be {want}"
        assert ("h" in d.unattained_grads[1]) == bounded, f"{kind}: h's gradient should be {want}"
        for key in (("grad", "h"), ("param", "W_in")):
            assert (key in one_sided) == bounded, f"{kind}: the {key} row should be {want} (`bounds`)"
        assert not {"W_out", "W_down"} & d.unattained_grads[0], f"{kind}: W_out's and W_down's own gradients attained"


def test_a_first_pass_gradient_reads_its_attainment_at_init():
    """The first pass reads W_down exactly zero (`onset.init_reading`): the grown path that bounded h's gradient above
    vanishes, the identity path (n^-1) is the whole gradient, attained in the same limit, so h's and W_in's rows are
    two-sided and a gradient measured half an order below fails."""
    d = derive_for(_normalised_zero_branch("l2"), ADAM, Assumptions(gradient_scale="init"))
    e, _ = gradient_reading(d, "init", first_pass=True)
    assert e.grad["h"] == Mono.of(width=-1) and d.grad["h"] == Mono.of(width=Fraction(-1, 2))
    one_sided = bounds(e, e, "width", None)
    assert not {("grad", "h"), ("grad", "W_in"), ("param", "W_in")} & set(one_sided)
    low = Check("grad", "h", -1.0, -1.5, 0.01, 8, bound=one_sided.get(("grad", "h")))
    assert low.failure(0.1, 0.05) is not None


def test_a_parameter_reaching_the_copies_through_a_stop_gradient_does_not_read_their_sum():
    """x_c copies stop_gradient(E) + F, then W_c per copy -> tanh -> loss (a bounded sum): only F's gradient reads
    it."""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=8), g.dim("n", base_size=16)
    tok = g.input("tok", vocab)
    x = g.add(g.stop_gradient(g.linear(tok, n, "E"), "sg"), g.linear(tok, n, "F"), "x")
    x = g.expand(x, (g.dim("copies", width=1, base_size=2), n), "x_c", new=(0,))
    g.loss(g.act(g.linear(x, g.dim("h", width=1, base_size=16), "W_c"), "tanh"), CROSS_ENTROPY)
    assert provenance.copy_sum_readers(g, "x_c") == {"F"}
    d = derive_for(g, SGD)
    assert "coherent copies at x_c" in {s.name for s in d.param_stated["F"]}
    assert "coherent copies at x_c" not in {s.name for s in d.param_stated.get("E", ())}


def test_copies_partly_separated_read_coherent_as_a_bound():
    """A path from the copies to the loss with a per-copy random weight and one without: their gradients' common part
    is neither all nor none of them, its size not derived: read coherent, a stated upper bound, not CLT."""
    g = Graph()
    n, copies = g.dim("n", base_size=16), g.dim("copies", width=1, base_size=2)
    x = g.expand(g.linear(g.input("tok", g.dim("vocab", base_size=8)), n, "E"), (copies, n), "x_c", new=(0,))
    g.loss(g.act(x, "tanh"), CROSS_ENTROPY)
    g.loss(g.linear(x, g.dim("h", width=1), "W_c"), CROSS_ENTROPY)
    d = derive_for(g, SGD)
    assert "x_c" in {t.name for t, _ in d.assumptions.init_coherent}
    assert UNCORRELATED_COPY_GRADIENTS not in d.param_stated["E"]
    assert "an upper bound" in {s.name: s.statement for s in d.stated}["coherent copies at x_c"]


def test_a_per_copy_weight_the_loss_reads_through_does_not_separate_the_copies_executed():
    """expand -> W_c (per copy) -> tanh -> loss: each copy's gradient W_c^T f(W_c x) is even in W_c, read in the forward
    too: its Stein term, summed over W_c's growing output, is common to the copies and coherent over them; no readout
    follows: read coherent, a stated upper bound (n^1 for E's gradient), not CLT (n^1/2). Executed with the readout
    control's rules for E and W_c (the same fans) and a zero target (the loss gradient all logit-dependent): E's
    gradient grows like the coherent sum: its mean square is a K + b K^2 (local slopes 0.88, 0.97, 0.99 over ratios
    4..256, reaching 1 from below), checked as that two-term law over ratios 4, 16, 64 (`_coherent`)."""
    control = derive_for(_identical_copies(separated="readout"), SGD, Assumptions(gradient_scale="init"))
    rules = parameterize(control, SGD)
    graph = _identical_copies(separated="direct")
    d = derive_for(graph, SGD, Assumptions(gradient_scale="init"))
    assert "coherent copies at x_c" in {s.name for s in d.stated} and d.grad["E"] == Mono.of(width=1)
    _coherent(_executed_growth(graph, None, {name: rules[name] for name in ("E", "W_c")}, target=False,
                               ratios=(4, 16, 64)), (4, 16, 64))


def test_copies_apart_in_the_forward_are_mean_zero_only_through_a_readout_executed():
    """A gain w over the features of per-copy projections (copies apart in the forward): its gradient sums
    f(W_c x) (W_c x) over the copies, whose Stein term in W_c is common unless a readout reads them. With one: a CLT
    sum under `uncorrelated copy gradients` (engine n^-1/2, measured -0.46); without: its mean is read at init too, a
    stated upper bound (engine n^1, measured 0.96), a coherent sum checked as its two-term law (`_coherent`)."""
    at = Assumptions(gradient_scale="init")
    for readout in (True, False):
        graph = _differing_copies(readout)
        d = derive_for(graph, SGD, at)
        stated = {s.name for s in d.param_stated["w"]}
        assert UNCORRELATED_COPY_GRADIENTS.name in stated
        assert ("broadcast gradient mean at w" in stated) is not readout
        expected = float(d.params["w"].grad.get("width"))
        assert expected == (-0.5 if readout else 1)
        if readout:
            _at_slope(_executed_growth(graph, at, of="w"), expected, tests=2)
        else:
            _coherent(_executed_growth(graph, at, of="w", ratios=(4, 16, 64)), (4, 16, 64), tests=2)


def test_a_sum_no_trained_gradient_reads_is_no_sum():
    """Copies of a graph input (nothing trained upstream) or behind a stop-gradient: no trained gradient reads their
    sum, nothing is read or refused."""
    g = Graph()
    n, copies = g.dim("n", width=1, base_size=16), g.dim("copies", width=1, base_size=2)
    x = g.expand(g.input("x", n, encoding="dense"), (copies, n), "x_c", new=(0,))
    g.loss(g.act(g.linear(x, g.dim("h", width=1, base_size=16), "W_c"), "tanh"), CROSS_ENTROPY)
    stopped = Graph()
    n, copies = stopped.dim("n", base_size=16), stopped.dim("copies", width=1, base_size=2)
    e = stopped.linear(stopped.input("tok", stopped.dim("vocab", base_size=8)), n, "E")
    stopped.loss(stopped.act(stopped.stop_gradient(stopped.expand(e, (copies, n), "x_c", new=(0,)), "sg"), "tanh"),
                 CROSS_ENTROPY)
    stopped.loss(stopped.linear(e, stopped.dim("out", base_size=8), "W_out"))
    for graph in (g, stopped):
        assert provenance.copy_sums(graph) == []
        derive_for(graph, SGD)


def _sink(growing: bool) -> Graph:
    """A sink softmax over keys growing (or not) with ``keys``: its sink w's gradient sums over the keys' weights."""
    g = Graph()
    probs = g.sink_softmax(g.input("scores", g.dim("heads", width=1)), "probs", sink="w",
                           keys=Mono.of(keys=1) if growing else Mono(), zero_init=False)
    g.loss(g.linear(probs, g.dim("out"), "W_out"))
    return g


def _depth_read(features: bool, depth: bool) -> Graph:
    """A depth read with query w over features (growing with width, or not) of a stack (growing with depth, or not)."""
    g = Graph()
    x = g.input("x", g.dim("d", width=1) if features else g.dim("d"), encoding="dense")
    stack = g.depth_stack(x, "stack", depth=Mono.of(depth=1) if depth else Mono())
    g.loss(g.linear(g.depth_read(stack, "read", query="w"), g.dim("out"), "W_out"))
    return g


COPY_SHARED = ("bias", "gain", "norm", "lerp")


@pytest.mark.parametrize("shared", [*COPY_SHARED, "sink_softmax"])
@pytest.mark.parametrize("growing", [True, False])
def test_a_parameter_shared_by_growing_separated_copies_states_their_gradients_uncorrelated(shared, growing):
    """Its gradient sums over its copies (claims.BROADCAST_BACKWARD_SUM, GAIN_PARAM_GRADIENT, CONVEX_MEAN_PLUS_NOISE),
    read CLT under `uncorrelated copy gradients` where they grow and a random source separates them (a per-copy weight
    after the copies; a sink's keys, a count no axis of its output carries), at either gradient scale."""
    graph = _sink(growing) if shared == "sink_softmax" else _identical_copies(growing, shared, separated="readout")
    for scale in ("init", "training"):
        stated = derive_for(graph, SGD, Assumptions(gradient_scale=scale)).param_stated["w"]
        assert (UNCORRELATED_COPY_GRADIENTS in stated) is growing, scale


@pytest.mark.parametrize("shared", COPY_SHARED)
def test_a_parameter_shared_by_identical_copies_sums_them_coherently(shared):
    """Nothing separates the copies: the parameter's gradient is their coherent sum at either gradient scale, nothing
    stated about it, K^1/2 above the CLT reading of mean-zero copies (given: not coherent, an exactly zero mean)."""
    graph = _identical_copies(shared=shared)
    use = next(op for op in graph.ops if op.param is not None and op.param.name == "w").output
    for scale in ("init", "training"):
        at = Assumptions(gradient_scale=scale)
        d = derive_for(graph, SGD, at)
        assert use in {t for t, _ in d.assumptions.init_coherent} and UNCORRELATED_COPY_GRADIENTS not in d.param_stated["w"]
        assert EXACT_COPIES in d.stated     # copies computed from copies stay exact (`provenance.read_apart`)
        clt = derive_for(graph, SGD, replace(at, init_coherent=(), broadcast_means=((use.name, BroadcastMean(None)),)))
        assert UNCORRELATED_COPY_GRADIENTS in clt.param_stated["w"]
        assert d.params["w"].grad - clt.params["w"].grad == Mono.of(width=Fraction(1, 2)), scale


@pytest.mark.parametrize("features, depth", [(True, True), (True, False), (False, True)])
def test_a_depth_reads_query_gradient_states_each_growing_sum(features, depth):
    """sum_s alpha_s (g . (v_s - h)) u_s: alpha_s's gradient over the features (`coefficient-gradient independence`),
    then over the sources through their near-orthogonal keys (`depth_read.ORTHOGONAL_KEYS`), not as copies, each
    stated where its count grows."""
    stated = derive_for(_depth_read(features, depth), SGD, Assumptions(gradient_scale="init")).param_stated["w"]
    assert (COEFFICIENT_GRADIENT_INDEPENDENCE in stated) is features
    assert (ORTHOGONAL_KEYS in stated) is depth
    assert UNCORRELATED_COPY_GRADIENTS not in stated


# a coherent sum over the copies against a CLT one, read from the engine's sum rule (`rules.sum_gains`)
COPIES = M.copy_sum().dims["heads"].size
COHERENT_GAIN = mono_max(sum_gains(COPIES, "aligned")) - mono_max(sum_gains(COPIES, "independent"))


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=lambda o: o.name)
def test_the_coherent_sum_enters_the_gradient_exponent_only_where_it_is_derived(optimizer):
    """The copies' sum is coherent (r^1/2 above the CLT one at init) only where it is derived (trainable consumers) or
    given; the frozen graph's gradient stays at its CLT init scale (whose exponent its derived inits set: W_out's
    reads the copies' change with the CLT gain, `provenance.built_parts`)."""
    trainable, frozen = derive_for(M.copy_sum(), optimizer), derive_for(M.copy_sum(trainable=False), optimizer)
    assert trainable.assumptions.copy_common == ("v_rep",) and frozen.assumptions.copy_common == ()
    (trained, at_init), (held, held_init) = _grads(True, optimizer), _grads(False, optimizer)
    assert trained == at_init + COHERENT_GAIN and held == held_init
    given, given_init = _grads(False, optimizer, copy_common=("v_rep",))      # a given assumption is not re-derived
    assert given == given_init + COHERENT_GAIN


# ----- (1) the Tensor Programs limit ---------------------------------------------------------------------------------

BASE = {"in": 8, "slot": 4, "heads": 2, "hidden": 16, "out": 8}


@copied
def _series_setup(trainable, optimizer, grow_slot=False):
    graph = M.copy_sum(trainable, grow_slot)
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    return graph, d, parameterize(d, optimizer)


GRADIENT_V = (1, ("grad V", 0))


def _limit(trainable, optimizer, lr, virtual):
    graph, d, _ = _series_setup(trainable, optimizer)
    tokens, targets = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
    return limit_vs_finite(graph, optimizer, BASE, tokens, targets, 2, ratios=(16, 64), virtual=virtual,
                           limit_seeds=6, finite_seeds=8, derivation=d, gradient_row=(1, ("V", 0)), lr=lr)


def _within(cmp) -> bool:
    """The step-1 gradient of V at r = 64 inside its band (`Comparison.deviation`, the test's two rows), and outside it
    planted an exponent off by 1/2 either way (the control)."""
    err, tol = cmp.deviation(GRADIENT_V, 64, 2)
    planted = [cmp.planted(GRADIENT_V, 64, f).deviation(GRADIENT_V, 64, 2) for f in half_order(64)]
    return abs(err) <= tol and all(abs(e) > t for e, t in planted)


class _GradientSummary(NamedTuple):
    lead: Fraction | None
    rms: dict[Fraction, float]
    unresolved: int


@cache
def _series(trainable, optimizer, lr, virtual, seed=0, grow_slot=False):
    """Orders and RMS coefficients of the limit's step-1 gradient of V, and its unresolved null tests."""
    graph, d, rules = _series_setup(trainable, optimizer, grow_slot)
    tokens, targets = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
    trace = LimitModel(graph, d, rules, optimizer, BASE, base_lr=lr, virtual=virtual, seed=seed,
                       base_eps=None).train(tokens, targets, 2)
    series = trace.grads[1][("V", 0)]
    rms = {e: float(term.coef.pow(2).mean().sqrt()) for e, term in series.terms.items()}
    result = _GradientSummary(series.lead, rms, trace.resolution.unresolved)
    del series, trace
    gc.collect()                                  # the run's graphs are cyclic: ~1.1 GB per series otherwise
    return result


@pytest.mark.slow
@pytest.mark.parametrize("optimizer, lr, virtual", [(SGD, 0.5, 128), (ADAM, 0.02, 512)], ids=["sgd", "adam"])
def test_the_tp_limit_has_a_common_part_at_step_one_iff_the_consumers_train(optimizer, lr, virtual):
    """After one step the shared value's gradient has a part r^1/2 above its CLT init order (a law of large numbers
    over the copies) when the consumers train (the trained weights build a part the copies share), and none when they
    are frozen; besides it, in both, the CLT sum of the copies' independent Gaussian parts (Z-hat of W_c, a fresh
    Gaussian per copy, at the init order). So the trained case's RMS is its coherent order plus a correction r^-1/2
    below it (not flat to 1% between ratios 16 and 64), the frozen one exactly its CLT order. The orders are the
    engine's (`_grads`)."""
    trained = _series(True, optimizer, lr, virtual)
    frozen = _series(False, optimizer, lr, virtual)
    (coherent, clt), (_, frozen_clt) = ((g.get("width") for g in _grads(t, optimizer)) for t in (True, False))
    assert trained.lead == coherent == clt + Fraction(1, 2) and trained.rms.get(coherent, 0.0) > 0.01
    assert frozen.lead == frozen_clt and frozen.rms.get(frozen_clt + Fraction(1, 2), 0.0) == 0.0
    # the copies' common part is a sum of identical terms and their Gaussian parts an exact CLT sum (`GaussianMatrix.parts`):
    # no entry is left to the null test's resolution
    assert trained.unresolved == 0
    trained_cmp, frozen_cmp = _limit(True, optimizer, lr, virtual), _limit(False, optimizer, lr, virtual)
    trainable, frozen = trained_cmp.rows[GRADIENT_V], frozen_cmp.rows[GRADIENT_V]
    # the finite RMS ratio is the limit's (the coherent order times its r^-1/2 correction) up to the seeds' sampling
    correction = abs(trainable["lim"][64] / trainable["lim"][16] / 4.0 ** float(coherent) - 1)
    sampling = 0.5 * bands.ratio_rel(trainable["squares"][64][1], trainable["squares"][16][1], 16.0 ** float(coherent))
    assert trainable["fin"][64] == pytest.approx(4.0 ** float(coherent) * trainable["fin"][16], rel=correction + sampling)
    assert _within(trained_cmp)
    assert frozen["lim"][64] == pytest.approx(4.0 ** float(frozen_clt) * frozen["lim"][16], rel=0.01)   # exactly CLT
    assert _within(frozen_cmp)


@pytest.mark.slow
@pytest.mark.parametrize("optimizer, lr", [(SGD, 0.5), (ADAM, 0.02)], ids=["sgd", "adam"])
@pytest.mark.parametrize("grow_slot, virtuals, bound", [(False, (128, 1024), 1.5), (True, (16, 64), 1.25)],
                         ids=["fixed_slot", "growing_slot"])
def test_a_weight_is_a_parity_source_only_of_sums_along_its_own_dims(optimizer, lr, grow_slot, virtuals, bound):
    """V is one draw shared by every copy of the shared value (`expand` copies it along heads, which V's entries do not
    vary along): a part of the copies' gradients odd under flipping V has a nonzero mean over the copies for the V drawn, so
    their sum is a law of large numbers, not a CLT sum (`tape.Layout.along`). Read as CLT, its particle sum scaled by
    sqrt(base / particles) grew like sqrt(particles): the step-1 CLT coefficient was 0.27, 0.36, 0.48 at 128, 512, 2048
    particles per base unit with V of fixed size (in x slot), 0.10, 0.20, 0.37 at 16, 64, 256 with a growing slot (SGD;
    W_c's init then one r^1/2 too small; now 0.088, 0.090, 0.086). Now it does not depend on the particle count beyond
    Monte Carlo error: with a fixed slot the RMS of 16 sampled Gaussian entries (relative spread 1 / sqrt(32) = 0.18
    per seed, 0.10 for the mean of three, 0.14 for a ratio of two such means) within 1.5x where the artifact was 2.8x
    (sqrt(8)); with a growing slot 512 or more entries (spread under 0.04 for the ratio) within 1.25x where it was 2x.
    The law-of-large-numbers coefficient with a fixed slot within the band of its seeds' difference (its per-seed spread
    is 11% at 128 particles, 6% at 1024; ten seeds' means 0.0207 and 0.0193, a 1.7-sigma gap, possibly a finite-particle
    share of the CLT part, not derived). Eight seeds give each side's standard error 7 degrees of freedom."""
    seeds = 3 if grow_slot else 8
    series = {v: [_series(True, optimizer, lr, v, seed, grow_slot) for seed in range(seeds)] for v in virtuals}
    coarse, fine = virtuals
    clt = series[coarse][0].lead - Fraction(1, 2)
    mean = {v: statistics.fmean(s.rms.get(clt, 0.0) for s in series[v][:3]) for v in virtuals}
    assert 1 / bound < mean[fine] / mean[coarse] < bound
    if not grow_slot:
        lln = {v: [s.rms.get(0, 0.0) for s in series[v]] for v in virtuals}
        band = math.hypot(*(bands.mean(x) for x in lln.values()))
        assert abs(statistics.fmean(lln[fine]) - statistics.fmean(lln[coarse])) <= band, lln


@pytest.mark.slow
def test_growing_slot_step_one_relu_mask_is_pre_asymptotic():
    """With a growing slot z = W_c v_rep is r^-1/2 at init (coefficient ~0.96) and its step-1 change r^0 (~0.14), so the
    limit's relu mask is that of the change alone; the init part still dominates until r ~ 50 and relu has no Taylor
    correction to carry it. A unit off at step 0 for every token gets no W_c update: its change is r^-1 (through V
    alone), so there the limit's lead is the init part, mask off. The limit's step-1 gradient at W_c's output matches
    the finite network's gradient taken with that mask (1{z1 - z0 > 0, unit updated} dL/dz) within its seed bands (64
    seeds each, the bootstrap-t: the t band rejects at 2.3x its level at eight) at r = 16 and 64; the
    finite gradient itself (mask 1{z1 > 0}) is 0.75-0.85 of it there (W_c^T of it, the shared value's gradient,
    follows): a known pre-asymptotic gap, not a rule."""
    graph = M.copy_sum(True, True)
    d = derive_for(graph, SGD, init_independent_of=("depth",))
    rules = parameterize(d, SGD)
    tokens, targets = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
    traces = [LimitModel(graph, d, rules, SGD, BASE, base_lr=0.5, virtual=16, seed=s, base_eps=None)
              .train(tokens, targets, 2) for s in range(GROWTH_SEEDS)]
    for r in (16, 64):
        assert not any(converged(t.values[1][("W_c", 0)], r) for t in traces)
        limits = [visible_rms(series_at(t.grads[1][("W_c", 0)], r))[0] ** 2 for t in traces]
        limit = np.sqrt(np.mean(limits))
        masked, actual = [], []
        for s in range(GROWTH_SEEDS):
            f = finite_trace(graph, d, rules, SGD, BASE, {"width": float(r)}, tokens, targets, 2, base_lr=0.5, seed=s,
                             base_eps=None)
            change = f["values"][1][("W_c", 0)] - f["values"][0][("W_c", 0)]
            updated = (f["values"][0][("W_c", 0)] > 0).any(0, keepdim=True)
            masked.append(((change > 0) * updated * f["grads"][1][("z", 0)]).double().pow(2).mean().item())
            actual.append(f["grads"][1][("W_c", 0)].double().pow(2).mean().item())
        low, high = bands.ratio_bootstrap(masked, limits, 1.0, tests=2)
        assert low <= np.mean(masked) / limit ** 2 <= high, (np.mean(masked) / limit ** 2, low, high)
        assert 0.75 < np.sqrt(np.mean(actual)) / limit < 0.85


# ----- (2) finite width ---------------------------------------------------------------------------------------------

RATIOS = (1, 2, 4, 8, 16, 32)


@cache
def _measured_trajectories(case, optimizer, lr):
    return fraction_trajectories(case, optimizer, (0, 2), lr, 32, RATIOS, range(SETS))


def _exponents(case, optimizer, steps):
    """The width exponents (of the shared value's gradient, of the copies' mean fraction) the engine derives after
    ``steps`` steps, and the competing reading's: the sum over the copies read the other way (CLT or coherent)."""
    build, _, _, _, copy, shared = CASES[case]
    graph = build()
    copies = total_size(graph.tensors[copy].dims) - total_size(graph.tensors[shared].dims)

    def of(assumptions):
        d = derive_for(graph, optimizer, assumptions)
        return tuple(float(m.get("width")) for m in (d.grad[shared], d.grad[shared] - d.grad[copy] - copies))
    expected = of(Assumptions(gradient_scale="init" if steps == 0 else "training"))
    (competing,) = {of(Assumptions(copy_common=common)) for common in ((), (copy,))} - {expected}
    return expected, competing


# base lrs (O(1) constants): SGD's 0.8 is 0.1 on the 8-position summed loss, as the mean loss's step
@pytest.mark.slow
@pytest.mark.parametrize("optimizer, lr", [(ADAM, 0.1), (SGD, 0.8)], ids=["adam", "sgd"])
@pytest.mark.parametrize("case, steps", [("copy_sum", 0), ("copy_sum_frozen", 0), ("copy_sum", 2),
                                         ("copy_sum_frozen", 2)])
def test_measured_gradient_is_clt_at_init_and_coherent_after_training_iff_the_consumers_train(optimizer, lr, case,
                                                                                               steps):
    """The shared value's gradient (RMS at its output) and the copies' mean fraction along r = heads, one seed per seed
    set: CLT at init for both graphs; after two steps coherent when the consumers train, still CLT when they are
    frozen (the engine's exponents), each told apart from the other reading."""
    runs = _measured_trajectories(case, optimizer, lr)[steps]
    by_statistic = np.asarray(runs).transpose(2, 1, 0)       # statistic, seed set, ratio
    measured = [Mean.of([log_slope(RATIOS, values) for values in over_seeds]) for over_seeds in by_statistic]
    expected, competing = _exponents(case, optimizer, steps)
    for mean, e, c in zip(measured, expected, competing):
        assert mean.conforms(e), (case, steps, mean, e)
        assert mean.rejects(c, at=e), (case, steps, mean, c)


def test_a_live_broadcast_bias_derives_on_every_ray():
    """A bias over d broadcast along identical copies c (width-growing) has its gradient's copy sum read coherent along
    c. Along a depth-only ray c does not grow, so the projection has no such sum: its structural entries are the ray's
    own (`solve._along_assumptions`; the depth ray refused the full graph's)."""
    g = Graph()
    vocab, c, d = g.dim("vocab"), g.dim("c", width=1), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "s", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(h, d, "W_res"), "res")
    g.loss(g.linear(h, vocab, "head"), CROSS_ENTROPY)
    b = g.bias(g.expand(h, (c, d), "e", new=(0,)), "b", dims=(d,), zero_init=False)
    g.loss(g.act(b, "tanh", name="t"), CROSS_ENTROPY)
    derived = derive_for(g, ADAM, init_independent_of=("depth",))
    assert ("c",) in {dims for t, dims in derived.assumptions.init_coherent if t.name == "b"}
    assert derived.params["b"].mu is not None
    rates = {"depth": Fraction(1)}
    projected = g.along(rates)
    along = solve._along_assumptions(derived.assumptions, rates, g, projected)
    assert not projected.tensors["b"].producer.has_copies and g.tensors["b"].producer.has_copies
    assert "b" not in {t.name for t, _ in along.init_coherent}
    assert dict(along.broadcast_means)["b"] != dict(derived.assumptions.broadcast_means)["b"]
    solve._check_coherent_tensors(projected, along)
    solve._check_broadcast_means(projected, along)


def _width_ray(deep: bool, at: Assumptions = Assumptions(), mid: bool = False):
    """The derivation of `_differing_copies` with a readout along the width ray, and its init gradient there as
    `solve.evaluate` reads it (resolving the carried assumptions on the ray, as a solve's ray evaluation does)."""
    d = derive_for(_differing_copies(True, deep, mid), SGD, at)
    ray = provenance.along_ray(d, {"width": Fraction(1)})
    init = solve.evaluate(ray.graph, ray.scales, replace(ray.assumptions, gradient_scale=GradientScale.INIT),
                          ray.evaluated_factors)
    return d, ray, init


@pytest.mark.parametrize("deep, mid", [(False, False), (True, False), (False, True)])
def test_a_ray_reruns_its_derivation(deep, mid):
    """Along width the ray carries the derivation's broadcast mean, kept as it is when resolved there
    (`BroadcastMean.carried`), so w's init gradient on it is the derivation's own row (`solve._reach` requires it).
    The derivation's mean is training-time (a CLT sum at init) unless the readout's output grows along depth (then
    read at init too); a readout through a depth-growing middle dim keeps it training-time, though the ray, where
    that dim is fixed, infers one at init: carried, not overwritten as an exact override (which read it n^0)."""
    d, ray, init = _width_ray(deep, mid=mid)
    full = solve.evaluate_resolved(d.graph, d.scales, replace(d.assumptions, gradient_scale=GradientScale.INIT),
                                   d.evaluated_factors)
    mean = dict(d.assumptions.broadcast_means)["w"]
    assert init.params["w"].grad == Mono.of(t=full.params["w"].grad.at({"width": Fraction(1)}))
    assert (dict(init.assumptions.broadcast_means)["w"].training_only, mean.training_only) == (not deep, not deep)
    assert dict(init.assumptions.broadcast_means)["w"].bound and mean.bound


@pytest.mark.parametrize("aux_reads", ["b", "embed"])
@pytest.mark.parametrize("scale", [GradientScale.TRAINING, GradientScale.INIT])
def test_a_supplied_mean_on_a_ray_without_copies_reruns_its_derivation(aux_reads, scale):
    """A bias over identical width-growing copies (an expand: coherent at init, where the derivation's rule reads no
    mean), a loss on an output growing along depth, and a supplied mean growing along depth: the depth ray forms no
    copies, so the use reads its own mean there (`solve._along_assumptions`); its
    gradient read through `solve.evaluate` is the derivation's row along depth (carrying the supplied mean would read
    its growth again: t^2 against t where the depth loss reads the bias)."""
    g = Graph()
    vocab, c, d = g.dim("vocab"), g.dim("c", width=1), g.dim("d", width=1)
    embed = g.linear(g.input("tokens", vocab), d, "embed")
    b = g.bias(g.expand(embed, (c, d), "e", new=(0,)), "b", dims=(d,), zero_init=False)
    g.loss(g.act(b, "tanh", name="t"), CROSS_ENTROPY)
    g.loss(g.linear({"b": b, "embed": embed}[aux_reads], g.dim("aux", depth=1), "W_aux"), CROSS_ENTROPY)
    derived = derive_for(g, SGD, Assumptions(broadcast_means=(("b", BroadcastMean(Mono.of(depth=1))),)))
    full = solve.evaluate_resolved(derived.graph, derived.scales, replace(derived.assumptions, gradient_scale=scale),
                                   derived.evaluated_factors)
    ray = provenance.along_ray(derived, {"depth": Fraction(1)})
    assert not ray.graph.tensors["b"].producer.has_copies
    on_ray = solve.evaluate(ray.graph, ray.scales, replace(ray.assumptions, gradient_scale=scale),
                            ray.evaluated_factors)
    assert on_ray.params["b"].grad == Mono.of(t=full.params["b"].grad.at({"depth": Fraction(1)}))


@pytest.mark.parametrize("scale", [GradientScale.TRAINING, GradientScale.INIT])
def test_a_supplied_mean_over_distinct_copies_is_carried_onto_a_ray_without_them(scale):
    """A bias over a dense input's width-growing copies, distinct in the forward (read apart, not coherent at init),
    read out to classes growing along depth, and a supplied mean growing along depth: the derivation's rule reads it
    (`rulelang.broadcast_pick`'s non-coherent branch), so the depth ray, forming no copies, carries it
    (`BroadcastMean.carried`, past `solve._check_broadcast_means`) and its gradient read through `solve.evaluate` is
    the derivation's row along depth (its own mean there dropped a factor t)."""
    g = Graph()
    c, d = g.dim("c", width=1), g.dim("d", width=1)
    b = g.bias(g.input("x", (c, d), encoding="dense"), "b", dims=(d,), zero_init=False)
    g.loss(g.linear(b, g.dim("classes", depth=1), "head"), CROSS_ENTROPY)
    derived = derive_for(g, SGD, Assumptions(broadcast_means=(("b", BroadcastMean(Mono.of(depth=1))),)))
    full = solve.evaluate_resolved(derived.graph, derived.scales, replace(derived.assumptions, gradient_scale=scale),
                                   derived.evaluated_factors)
    ray = provenance.along_ray(derived, {"depth": Fraction(1)})
    assert not ray.graph.tensors["b"].producer.has_copies and dict(ray.assumptions.broadcast_means)["b"].carried
    on_ray = solve.evaluate(ray.graph, ray.scales, replace(ray.assumptions, gradient_scale=scale),
                            ray.evaluated_factors)
    assert on_ray.params["b"].grad == Mono.of(t=full.params["b"].grad.at({"depth": Fraction(1)}))


def test_a_projection_keeps_an_overriding_broadcast_mean():
    """A user's broadcast mean (exactly zero) is no structural entry: the ray keeps it."""
    d, ray, _ = _width_ray(True, Assumptions(broadcast_means=(("w", BroadcastMean(None)),)))
    mean = dict(ray.assumptions.broadcast_means)["w"]
    assert mean == dict(d.assumptions.broadcast_means)["w"] and mean.exponent is None
    assert mean != dict(solve.broadcast_parameter_means(ray.graph))["w"]


@pytest.mark.parametrize("dims, source, copies, kept", [
    (("c", "c"), ("c",), ("c",), ("c", "c")),       # c summed in the forward and over copies
    (("c", "c"), ("c",), (), ("c",)),               # the copy sum gone on the ray, the forward one kept
    (("c", "h"), ("c", "h"), ("h",), ("h",)),       # named whole: the ray's
    (("z",), (), (), ("z",)),                       # a dim it does not sum over: kept, for validation to refuse
])
def test_an_overriding_coherence_entry_maps_its_copy_sum_whole(dims, source, copies, kept):
    """`solve._along_coherent`: an override's copy sum is the projection's only where it names all of it; its other
    dims stay."""
    assert solve._along_coherent("t", dims, {"t": source}, {"t": copies} if copies else {}) == kept
