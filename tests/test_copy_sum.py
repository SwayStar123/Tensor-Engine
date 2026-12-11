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
                           solve, validate)
from tensor_engine.objectives import CROSS_ENTROPY, Objective
from tensor_engine.assumptions import (COEFFICIENT_GRADIENT_INDEPENDENCE, EXACT_COPIES, UNCORRELATED_COPY_GRADIENTS,
                                      GradientScale)
from tensor_engine.errors import CoherentCopySum, DerivationError
from tensor_engine.exponents import ONE, mono_max
from tensor_engine.graph import total_size
from tensor_engine.bounds import bounds
from tensor_engine.rules import sum_gains
from tensor_engine.tp.finite import finite_trace
from tensor_engine.tp.program import LimitModel
from tensor_engine.validate import Check, gradient_reading
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives.depth_read import ORTHOGONAL_KEYS
from tests import bands
from tests.cached import cache, copied
from tests.plants.engine import read_mean_zero, routed_group
from tests.test_conformance import MLP_SIZES
from tests.slope_null import SETS, Mean, log_slope
from tests.tp_checks import Family, Sizing, converged, limit_vs_finite, series_at, visible_rms


def test_copy_common_is_derived_from_which_weights_train():
    assert provenance.copy_common(M.copy_sum()) == ["v_rep"]
    assert provenance.copy_common(M.copy_sum(trainable=False)) == []
    assert provenance.copy_common(M.deep_transformer(kv_groups=True)) == ["k_rep", "v_rep"]       # grouped-query attention
    assert provenance.copy_common(M.deep_transformer()) == []                                       # no expand at all
    # GQA's copies (and the norms' gains over heads): separated and read out, CLT at init (executed, untied and tied:
    # the v_rep copies' mean fraction falls as r^-0.52, r^-0.49, experiments/copy_gradient.py)
    for tied in (False, True):      # a tied head reads them as an independent one does (`test_any_readout_...`)
        sums = {c.site: (c.identical, c.bound)
                for c in provenance.copy_sums(M.deep_transformer(kv_groups=True, tied=tied))}
        assert {"k_rep", "v_rep"} <= sums.keys() and set(sums.values()) == {(False, None)}, sums


def _grads(trainable: bool, optimizer, **assumptions):
    """The shared value's gradient at the training scale and at init (where every sum is CLT)."""
    return tuple(derive_for(M.copy_sum(trainable), optimizer, Assumptions(gradient_scale=scale, **assumptions))
                 .params["V"].grad for scale in ("training", "init"))


SEPARATIONS = ("readout", "readout_tanh", "readout_norm")
SQUARED_SUM = Objective("mse", "sum", "mean", "mean")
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
    g.loss(x if separated is not None else g.act(x, "tanh"), SQUARED_SUM)
    return g


def _differing_copies(readout: bool, deep: bool = False, mid: bool = False, rms: bool = False) -> Graph:
    """tok -> E -> W_c (out: heads growing x n, a per-copy random projection) -> gain w over n -> tanh -> (``mid``:
    W_mid to a dim growing along depth -> tanh ->) (``readout``: W_out, its output growing along depth where ``deep``
    ->) loss: w's gradient sums over copies apart in the forward."""
    g = Graph()
    n = g.dim("n", base_size=16)
    copies = g.dim("copies", width=1, base_size=2)
    x = g.linear(g.linear(g.input("tok", g.dim("vocab", base_size=8)), n, "E"), (copies, n), "W_c")
    x = g.gain(x, "w", (n,))
    x = g.norm(x, "rms", gain=False, over=(n,), eps=0) if rms else g.act(x, "tanh")
    if mid:
        x = g.act(g.linear(x, g.dim("d_mid", base_size=8, depth=1), "W_mid"), "tanh")
    out = g.dim("out", base_size=8, depth=int(deep))
    g.loss(g.linear(x, out, "W_out") if readout else x, CROSS_ENTROPY if readout and not rms else SQUARED_SUM)
    return g


def _executed_growth(graph: Graph, at: Assumptions | None, rules=None, target: bool = True, of: str = "E",
                     ratios: tuple[int, ...] = (4, 64), joint: bool = False) -> tuple[float, list[list[float]]]:
    """The executed gradient RMS slope and per-seed squares, under each boundary's declared objective."""
    d = None if rules is not None else derive_for(graph, SGD, at)
    rules = rules if rules is not None else parameterize(d, SGD)
    base = {name: dim.base_size for name, dim in graph.dims.items()}
    rms = []
    for ratio in ratios:
        runs = []
        for seed in range(GROWTH_SEEDS):
            torch.manual_seed(seed)
            scales = AxisRatios({"width": ratio, "depth": ratio / 128 if joint else 1})
            shape = Shape(base, scales, {})
            model = GraphModel(graph, d, rules, shape).double()
            data = {"d": torch.randn(1, 1, *(shape.dim_size(graph, k) for k in graph.tensors["d"].dims),
                                     dtype=torch.float64)} if "d" in graph.tensors else {}
            ys, rec = model.forward(torch.tensor([[3]]), record=True, retain_grad=True, inputs=data)
            gen = torch.Generator().manual_seed(seed)
            targets = {}
            for t, y in zip(graph.loss_inputs, ys, strict=True):
                if graph.objectives[t].law == "mse":
                    label = torch.randn(y.shape[-1], generator=gen, dtype=y.dtype) * target
                    targets[t] = label.expand_as(y)
                elif graph.objectives[t].law == "cross_entropy":
                    targets[t] = torch.randint(y.shape[-1], y.shape[:-1], generator=gen)
                else:
                    targets[t] = None
            validate._mean(graph, ys, 1, lambda t, y: validate._objective(graph, t, y, targets[t], 1),
                           scales).backward()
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
    """Nothing after the expand separates the copies but the loss's targets (`provenance.Apart.TARGETS`, alike here): E's
    gradient sums them coherently, a stated bound (`provenance.copy_sums`, read through `Assumptions.init_coherent`;
    its CLT reading refused), at either gradient scale, with `uncorrelated copy gradients` not stated. A per-copy
    random weight after the expand separates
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
    expected = float(engine.grad["E"].get("width"))
    if separated is None:
        assert "coherent copies at x_c" in {s.name for s in engine.stated}
        with pytest.raises(CoherentCopySum):
            derive_for(g, SGD, replace(at, init_coherent=()))
    else:
        other = derive_for(g, SGD, replace(at, init_coherent=(
            (g.tensors["x_c"], provenance.coherent_at_init(g, every=True)["x_c"]),)))
        assert abs(expected - float(other.grad["E"].get("width"))) == 0.5
        assert "coherent copies at x_c" in {s.name for s in other.stated}
    shape = Shape({"vocab": 8, "n": 16, "copies": 2, "h": 16, "out": 8}, {"width": 4}, {})
    rules = parameterize(engine, SGD)
    assert GraphModel(g, None, rules, shape).coherent_copies == GraphModel(g, engine, rules, shape).coherent_copies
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
    logs = []       # per width ratio and seed: log(sum's mean square / a copy's)
    for ratio in (4, 64):
        logs.append([])
        for seed in range(4):
            torch.manual_seed(seed)
            model = GraphModel(g, d, rules, Shape({"vocab": 8, "n": 16, "copies": 2, "h": 16, "out": 8},
                                                  {"width": ratio}, {})).double()
            (y,), rec = model.forward(torch.tensor([[3]]), record=True, retain_grad=True)
            t = torch.randn(y.shape[-1], generator=torch.Generator().manual_seed(seed), dtype=y.dtype)
            ((y - t).pow(2).sum() / 2).backward()
            grad = rec["x_c"][0].grad
            logs[-1].append(math.log(float(grad.sum(-2).pow(2).mean()) / float(grad.pow(2).mean())))
    slopes = (np.array(logs[1]) - np.array(logs[0])) / (2 * np.log(16))     # each seed's RMS-ratio slope in K
    half = bands.mean(slopes)
    assert abs(slopes.mean() - 0.5) <= half < abs(slopes.mean() - 1), (slopes, half)     # CLT, not a coherent sum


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
    g.loss(g.linear(z, g.dim("out", base_size=8), "W_out") if readout else z, SQUARED_SUM)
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
        g.loss(g.linear(h, out, "W_out"), SQUARED_SUM)
        g.loss(g.act(g.stop_gradient(x, "sg"), "tanh"), SQUARED_SUM)
    else:
        w = g.act(g.linear(g.input("other", vocab), copies, "W"), "sigmoid", name="w")
        g.loss(g.linear(g.mix(w, x, copies, "sum"), out, "W_out"), SQUARED_SUM)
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
    g.loss(g.act(g.linear(x, g.dim("h", width=1, base_size=16), "W_c"), "tanh"), SQUARED_SUM)
    g.loss(g.linear(e, g.dim("out", base_size=8), "W_d"), SQUARED_SUM)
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
    """Nothing separates the copies but the loss's targets (`provenance.Apart.TARGETS`): the parameter's gradient is their
    coherent sum at either gradient scale, its mean read at init too, a stated bound; the CLT reading of mean-zero
    copies (a given mean without an exponent) is refused."""
    graph = _identical_copies(shared=shared)
    use = next(op for op in graph.ops if op.param is not None and op.param.name == "w").output
    for scale in ("init", "training"):
        at = Assumptions(gradient_scale=scale)
        d = derive_for(graph, SGD, at)
        mean = dict(d.assumptions.broadcast_means)[use.name]
        assert mean.exponent == Mono() and mean.bound and not mean.training_only
        assert f"broadcast gradient mean at {use.name}" in {s.name for s in d.param_stated["w"]}
        assert EXACT_COPIES in d.stated     # copies computed from copies stay exact (`provenance.read_apart`)
        with pytest.raises(CoherentCopySum):
            derive_for(graph, SGD, replace(at, broadcast_means=((use.name, BroadcastMean(None)),)))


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
                           seeds=Sizing(16, 0.55, 3), derivation=d, gradient_row=(1, ("V", 0)), lr=lr)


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
    frozen = frozen_cmp.rows[GRADIENT_V]
    # exactly CLT: each limit draw's mean square at 64 is 16^order times its own at 16, to rounding
    np.testing.assert_allclose(frozen["squares"][64][0], 16.0 ** float(frozen_clt) * np.array(frozen["squares"][16][0]),
                               rtol=1e-12)
    # the finite RMS follows the limit's, its r^-1/2 correction included, at both ratios
    with Family() as family:
        for r in (16, 64):
            family.match(trained_cmp, r, keys=[GRADIENT_V])
        family.match(frozen_cmp, 64, keys=[GRADIENT_V])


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
    """A bias over d broadcast along copies c (width-growing) the loss's targets alone separate has its gradient's copy
    sum read coherent along c, through its mean (a stated bound). Along a depth-only ray c does not grow: the projection
    has no such sum, and carries the derivation's mean (`solve._along_assumptions`)."""
    g = Graph()
    vocab, c, d = g.dim("vocab"), g.dim("c", width=1), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "s", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(h, d, "W_res"), "res")
    g.loss(g.linear(h, vocab, "head"), CROSS_ENTROPY)
    b = g.bias(g.expand(h, (c, d), "e", new=(0,)), "b", dims=(d,), zero_init=False)
    g.loss(g.act(b, "tanh", name="t"), CROSS_ENTROPY)
    derived = derive_for(g, ADAM, init_independent_of=("depth",))
    mean = dict(derived.assumptions.broadcast_means)["b"]
    assert mean.bound and not mean.training_only       # its copy sum, read through its mean at init too
    assert derived.params["b"].mu is not None
    rates = {"depth": Fraction(1)}
    projected = g.along(rates)
    along = solve._along_assumptions(derived.assumptions, rates, g, projected)
    assert not projected.tensors["b"].producer.has_copies and g.tensors["b"].producer.has_copies
    assert "b" not in {t.name for t, _ in along.init_coherent}
    assert dict(along.broadcast_means)["b"].carried       # the derivation's rule reads it on the ray too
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
    """A direct Gaussian CE readout adds no dominating init mean, including on the joint ray."""
    d, ray, init = _width_ray(deep, mid=mid)
    at = replace(d.assumptions, gradient_scale=GradientScale.INIT)
    full = solve.evaluate_resolved(d.graph, d.scales, at, d.evaluated_factors)
    assert init.params["w"].grad == Mono.of(t=full.params["w"].grad.at({"width": Fraction(1)}))
    mean = dict(full.assumptions.broadcast_means)["w"]
    assert dict(init.assumptions.broadcast_means)["w"].training_only and mean.training_only
    assert dict(init.assumptions.broadcast_means)["w"].bound and mean.bound
    if deep:
        joint = {"width": Fraction(1), "depth": Fraction(1)}
        fixed, coupled = init.params["w"].grad.get("t"), full.params["w"].grad.at(joint)
        assert (fixed, coupled) == (Fraction(-1, 2), 0)
        _at_slope(_executed_growth(d.graph, at, of="w"), float(fixed), tests=2)
        ratios = (64, 512)
        _at_slope(_executed_growth(d.graph, at, of="w", ratios=ratios, joint=True), float(coupled), ratios, tests=2)


def test_a_dominant_stein_bound_does_not_attain_the_rms_normalized_gains_gradient():
    """Exact RMS norm makes h·v zero, not v; a growing squared-error head still gets an upper-only mean reading."""
    d = derive_for(_differing_copies(True, deep=True, rms=True), SGD, Assumptions(gradient_scale=GradientScale.INIT))
    rates = {"width": Fraction(1), "depth": Fraction(1)}
    ray = provenance.along_ray(d, rates)
    init = solve.evaluate(ray.graph, ray.scales, ray.assumptions, ray.evaluated_factors)
    mean = dict(init.assumptions.broadcast_means)["w"]
    assert mean.bound and not mean.training_only and "w" in init.unattained_grads[0]
    assert init.params["w"].grad == Mono.of(t=1)
    assert _executed_growth(d.graph, d.assumptions, of="w", ratios=(64, 512), joint=True)[0] < init.params["w"].grad.get("t")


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
    """A user's broadcast mean (exactly zero, where the derived one is training-time: no bound to drop) is no
    structural entry: the ray keeps it."""
    d, ray, _ = _width_ray(False, Assumptions(broadcast_means=(("w", BroadcastMean(None)),)))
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


# ----- (3) at init: identical copies, copies read apart by data alone, copies a random weight separates --------------

def _copy_graph(site: str, read: str) -> Graph:
    """A sum over copies along a growing d: an expand of W1's output into d copies (``site`` "expand") or a bias
    broadcast over d (``site`` "bias"), whose copies are averaged over d (``read`` "mean"), passed through a gelu and
    averaged ("gelu": apart by the bias's data input), contracted with a per-copy weight W2 ("weight"), shifted by a
    random per-copy bias and averaged ("random_bias"), gated by a map of a per-copy weight Wp of a token and averaged
    ("gate_sigmoid": even in Wp; "gate_tanh": odd; "gate_tanh_relu": odd, then a relu), or by its square times its
    mean over d ("shared_odd") or a random map of it ("shared_odd_matrix") broadcast back: odd in Wp only through a
    factor every copy shares."""
    g = Graph()
    d, f, one, k = g.dim("d", width=1), g.dim("f", width=1), g.dim("one", base_size=1), g.dim("classes", base_size=8)
    if site == "expand":
        h = g.linear(g.input("x", (g.dim("vocab", base_size=16),), "one_hot"), (f,), "W1")
        copies = g.expand(h, (d, f), "copies", new=(0,))
    else:
        copies = g.bias(g.input("x", (d, f), "dense"), "b", dims=(f,))
    copies.layout = ("batch", ONE, d, f)
    if read == "weight":
        out = g.linear(copies, (g.dim("o", width=1),), "W2", over=(d, f))
    elif read.startswith("gate"):
        fn, *after = read.removeprefix("gate_").split("_")
        gated = g.mul(copies, _gate(g, (d, f), fn), "gated")
        out = g.feature_reduce(g.act(gated, *after, "after") if after else gated, d, (one, f), "mean", "mean", (2,),
                               True)
    elif read.startswith("shared_odd"):
        gate = g.linear(g.input("tok", (g.dim("tokens", base_size=16),), "one_hot"), (d, f), "Wp")
        gate.layout = ("batch", ONE, d, f)
        shared = (g.linear(gate, (f,), "Wm", over=(d, f)) if read.endswith("matrix")
                  else g.feature_reduce(gate, d, (f,), "S", "mean", (2,), False))
        mean = g.expand(shared, (d, f), "Sb", new=(0,))
        gated = g.mul(g.mul(copies, g.mul(gate, gate, "sq"), "m1"), mean, "m2")
        out = g.feature_reduce(gated, d, (one, f), "mean", "mean", (2,), True)
    elif read == "random_bias":
        out = g.feature_reduce(g.bias(copies, "bp", dims=(d, f), zero_init=False), d, (one, f), "mean", "mean", (2,),
                               True)
    else:
        out = g.feature_reduce(g.act(copies, "gelu", "act") if read == "gelu" else copies, d, (one, f), "mean", "mean",
                               (2,), True)
    g.loss(g.linear(out, (k,), "W_out"), CROSS_ENTROPY)
    return g


def _gate(g: Graph, dims, fn: str):
    """``fn`` of a per-copy random weight Wp of a one-hot token, laid out over ``dims``."""
    return g.act(g.linear(g.input("tok", (g.dim("tokens", base_size=16),), "one_hot"), dims, "Wp"), fn, "gate")


COPY_SITES = {"expand": ("W1", "copies"), "bias": ("b", "b")}       # the parameter reading the sum, the sum's site
COPY_BASE = {"d": 8, "f": 8, "o": 8, "e": 8, "F": 16, "h": 8, "one": 1, "classes": 8, "vocab": 16, "tokens": 16,
             "t2": 16}
COPY_SEEDS = validate.powered_seeds(46)        # 46 needed (the weight-read bias's gradient), rounded up


@pytest.mark.parametrize("site, read, reading", [("expand", "mean", "identical"), ("bias", "mean", "identical"),
                                                 ("bias", "gelu", "bound"), ("expand", "weight", "mean-zero"),
                                                 ("bias", "weight", "mean-zero"), ("expand", "gate_sigmoid", "bound"),
                                                 ("bias", "gate_sigmoid", "bound"),
                                                 ("expand", "gate_tanh", "mean-zero"),
                                                 ("bias", "gate_tanh", "mean-zero"),
                                                 ("expand", "gate_tanh_relu", "bound"),
                                                 ("expand", "random_bias", "bound"),
                                                 ("expand", "shared_odd", "bound"),
                                                 ("expand", "shared_odd_matrix", "bound")])
def test_a_sum_over_copies_is_read_at_init_as_its_copies_differ(site, read, reading):
    """Copies nothing separates (a mean over them) have identical gradients: their sum is coherent at init, not a CLT
    sum; copies apart by data alone (a gelu of the bias's input) have no derived zero mean: read coherent, an upper
    bound, stated; a per-copy random weight leaves the copies' gradients mean zero where each copy's summed term is odd
    in its own draw: the CLT reading. A relu after the odd gate, a random bias (added, not multiplied), or an odd
    factor every copy shares leaves a common part: a bound. The engine's init-scale gradient of the parameter reading
    the sum against its execution at init."""
    param, name = COPY_SITES[site]
    graph = _copy_graph(site, read)
    (c,) = (c for c in provenance.copy_sums(graph) if c.site == name)
    assert {"identical": c.identical, "bound": c.bound is not None,
            "mean-zero": not c.identical and c.bound is None}[reading]
    checks = validate.conformance(graph, ADAM, "width", ratios=(1, 2, 4, 8), base=COPY_BASE, gradient_scale="init",
                                  batch=2, seq=8, seeds=COPY_SEEDS)
    read_sum = [c for c in checks if c.name == param and c.quantity in ("grad", "param")]
    assert read_sum and validate.off(read_sum, MLP_SIZES) == []


@pytest.mark.parametrize("mean", [BroadcastMean(None), BroadcastMean(Mono.of(width=-1)),
                                  BroadcastMean(Mono.of(width=-1), bound=True)], ids=["none", "smaller", "smaller-bound"])
@pytest.mark.parametrize("scale", ["init", "training"])
def test_a_bounded_parameter_use_refuses_a_broadcast_mean_that_drops_its_bound(mean, scale):
    """A bias broadcast over copies apart by data alone has a derived bound at b: a supplied mean without an exponent,
    or one below its Theta(1), would read it below its coherent reading (n^-3/2 against the executed n^-1), refused as
    an expand's `init_coherent=()` is."""
    graph = _copy_graph("bias", "gelu")
    assert next(c for c in provenance.copy_sums(graph) if c.site == "b").bound
    with pytest.raises(CoherentCopySum):
        derive_for(graph, SGD, Assumptions(gradient_scale=scale, broadcast_means=(("b", mean),)))


@pytest.mark.parametrize("fn, after, reading", [("sigmoid", None, "bound"), ("gelu", None, "bound"),
                                                ("tanh", None, "mean-zero"), ("tanh", "relu", "bound")])
def test_a_weight_separates_a_linears_prefix_terms_to_mean_zero_only_through_an_odd_map(fn, after, reading):
    """A linear W over f applied to each of d copies of x, gated by ``fn`` of a per-copy weight Wp: W's gradient sums
    its d terms (the prefix copy sum). A map odd in Wp (tanh) leaves them mean zero (CLT); an even one (sigmoid, gelu),
    or a relu ``after`` W, keeps a common part, read coherent as a bound. The engine's init-scale gradient of W against
    execution."""
    g = Graph()
    d, f, one, k = g.dim("d", width=1), g.dim("f", width=1), g.dim("one", base_size=1), g.dim("classes", base_size=8)
    o = g.dim("o", width=1)
    copies = g.expand(g.input("x", (f,), "dense"), (d, f), "copies", new=(0,))
    y = g.linear(g.mul(copies, _gate(g, (d, f), fn), "gated"), (o,), "W", over=(f,))
    y.layout = ("batch", ONE, d, o)
    if after:
        y = g.act(y, after, "after")
        y.layout = ("batch", ONE, d, o)
    g.loss(g.linear(g.feature_reduce(y, d, (one, o), "mean", "mean", (2,), True), (k,), "W_out"), CROSS_ENTROPY)
    (c,) = (c for c in provenance.copy_sums(g) if c.site == "W")
    assert (c.bound is not None) == (reading == "bound") and not c.identical
    checks = validate.conformance(g, ADAM, "width", ratios=(1, 2, 4, 8), base=COPY_BASE, gradient_scale="init",
                                  batch=2, seq=8, seeds=COPY_SEEDS)
    read_sum = [c for c in checks if c.name == "W" and c.quantity == "param"]
    assert read_sum and validate.off(read_sum, MLP_SIZES) == []


def test_a_pretrained_weight_does_not_separate_copies_to_mean_zero():
    """A pretrained per-copy weight is a fixed matrix, its sign flip no symmetry of its law: the copies it reads apart
    are not read mean zero (structure only: execution redraws the weight)."""
    readings = []
    for pretrained in (False, True):
        g = _copy_graph("expand", "weight")
        if pretrained:
            g.freeze("W2", pretrained=True)
        (c,) = provenance.copy_sums(g)
        readings.append("bound" if c.bound else "mean-zero")
    assert readings == ["mean-zero", "bound"]


def test_a_shared_factor_is_no_copys_own_draw_in_its_own_copy_sum():
    """The broadcast Sb of a random map Wm of the per-copy gate (`_copy_graph` "shared_odd_matrix") is a copy sum of
    its own: each copy's term reads Wp through Sb itself, shared by every copy, and through the even gate^2, so it is
    not mean zero (a bound). The engine's init-scale gradient of Wm, which reads that sum, against execution."""
    graph = _copy_graph("expand", "shared_odd_matrix")
    (c,) = (c for c in provenance.copy_sums(graph) if c.site == "Sb")
    assert c.bound is not None
    checks = validate.conformance(graph, ADAM, "width", ratios=(1, 2, 4, 8), base=COPY_BASE, gradient_scale="init",
                                  batch=2, seq=8, seeds=COPY_SEEDS)
    read_sum = [c for c in checks if c.name == "Wm" and c.quantity in ("grad", "param")]
    assert read_sum and validate.off(read_sum, MLP_SIZES) == []


def _bias_gated(bias: str | None, after: bool = False, product: str | None = None, gain: bool = False,
                frozen: tuple[str, ...] = ()) -> Graph:
    """Copies of W1's output along d (``gain``: times a gain g over f they share) gated by tanh(Wp tok + bz), Wp per
    copy (``after``: tanh(Wp tok) + bz; ``product`` "inside": tanh(Wm (Wp tok + bz)) with a matrix Wm shared by the
    copies), then (``product`` "after") Wm applied to each copy, and averaged over d into a readout. ``bias``: bz over
    f shared by the copies, "zero" or "random" at init; "per-copy" over (d, f), random; None: no bz."""
    g = Graph()
    d, f, one, k = g.dim("d", width=1), g.dim("f", width=1), g.dim("one", base_size=1), g.dim("classes", base_size=8)
    h = g.linear(g.input("x", (g.dim("vocab", base_size=16),), "one_hot"), (f,), "W1")
    copies = g.expand(h, (d, f), "copies", new=(0,))
    z = g.linear(g.input("tok", (g.dim("tokens", base_size=16),), "one_hot"), (d, f), "Wp")
    copies.layout = z.layout = ("batch", ONE, d, f)

    def laid(t):
        t.layout = ("batch", ONE, d, f)
        return t

    def biased(t):
        if bias is None:
            return t
        return laid(g.bias(t, "bz", dims=(d, f) if bias == "per-copy" else (f,), zero_init=bias == "zero"))

    if gain:
        copies = laid(g.gain(copies, "g", (f,)))
    u = z if after else biased(z)
    if product == "inside":
        u = laid(g.linear(u, (f,), "Wm", over=(f,)))
    gate = laid(g.act(u, "tanh", "gate"))
    out = laid(g.mul(copies, biased(gate) if after else gate, "gated"))
    if product == "after":
        out = laid(g.linear(out, (f,), "Wm", over=(f,)))
    g.loss(g.linear(g.feature_reduce(out, d, (one, f), "mean", "mean", (2,), True), (k,), "W_out"), CROSS_ENTROPY)
    for name in frozen:
        g.freeze(name)
    return g


def _reading(c) -> str:
    return "identical" if c.identical else "bound" if c.bound else "mean-zero"


def _executed_off(graph: Graph, **scale) -> list[str]:
    """The init gradients of the trained parameters reading a copy sum and Adam's first change of their outputs (a sign
    step acts on a coherent prefix as one position, `Linear.refreshed_positions`), against execution (`validate.off`)."""
    readers = set().union(*(provenance.copy_sum_readers(graph, c.site, c.members) for c in provenance.copy_sums(graph)))
    outputs = {op.output.name for op in graph.ops if op.param is not None and op.param.name in readers}
    checks = validate.conformance(graph, ADAM, "width", ratios=(1, 2, 4, 8), base=COPY_BASE, batch=2, seq=8,
                                  seeds=COPY_SEEDS, **scale)
    read_sum = [c for c in checks if c.name in readers and c.quantity in ("grad", "param")
                or c.name in outputs and c.quantity == "delta"]
    assert {c.name for c in read_sum if c.quantity != "delta"} == readers
    return validate.off(read_sum, MLP_SIZES)


@pytest.mark.parametrize("case, readings", [
    (dict(bias="zero"), {"copies": "mean-zero", "bz": "bound"}),
    (dict(bias="random"), {"copies": "bound", "bz": "bound"}),
    (dict(bias="zero", after=True), {"copies": "mean-zero", "bz": "bound"}),
    (dict(bias="random", after=True), {"copies": "bound", "bz": "bound"}),
    (dict(bias="per-copy"), {"copies": "mean-zero"}),
    (dict(bias="random", product="after"), {"copies": "bound", "bz": "bound", "Wm": "bound"}),
    (dict(bias="random", after=True, product="after"), {"copies": "bound", "bz": "bound", "Wm": "bound"}),
    (dict(bias="random", gain=True, product="after"), {"copies": "bound", "g": "bound", "bz": "bound", "Wm": "bound"}),
    (dict(bias=None, product="after"), {"copies": "mean-zero", "Wm": "mean-zero"}),
    (dict(bias="per-copy", product="after"), {"copies": "mean-zero", "Wm": "mean-zero"}),
    (dict(bias="zero", product="inside"), {"copies": "mean-zero", "bz": "bound", "Wm": "mean-zero"})],
    ids=["zero", "random", "zero-after", "random-after", "per-copy", "random-then-matrix",
         "random-after-then-matrix", "gain-random-then-matrix", "no-bias-then-matrix", "per-copy-then-matrix",
         "zero-in-matrix-gate"])
def test_a_bias_in_an_odd_gate_is_read_by_its_gradients_parity_executed(case, readings):
    """Copies gated by a map odd in a per-copy Wp sum to mean zero where negating one copy's slice of Wp negates that
    copy's gradient summand alone (`provenance.separated`). A bias shared by the copies breaks it: its own summand is
    the gate's derivative in what Wp feeds (even), and a random one, added alike to every copy, is flipped by no one
    copy's slice, through a shared matrix Wm too; a matrix shared by the copies is no copy's own draw. A zero one, a
    bias drawn per copy (flipping with its slice) or none keep the CLT sum. The engine's init-scale gradients of every
    parameter reading a sum against execution."""
    graph = _bias_gated(**case)
    assert {c.site: _reading(c) for c in provenance.copy_sums(graph)} == readings
    assert _executed_off(graph, gradient_scale="init") == []


@pytest.mark.parametrize("product", [None, "after"])
def test_a_frozen_random_bias_in_the_gate_bounds_the_copy_sum_at_the_training_scale_executed(product):
    """With everything but W1 frozen (the gate's Wp, its random shared bias, a shared matrix Wm after the gate, the
    readout), training builds no common part (`CopySum.common`), so the default training-scale derivation reads W1's
    sum at init: a bound, the bias added alike to every copy. Its gradient against execution."""
    graph = _bias_gated("random", product=product, frozen=("Wp", "bz", "W_out") + ("Wm",) * (product is not None))
    (c,) = provenance.copy_sums(graph)
    assert _reading(c) == "bound" and not c.common
    assert _executed_off(graph) == []


def _sliced_bias(per_entry: bool) -> Graph:
    """One bias storage bz over F: its half (1/2, 1) shared by the copies inside their gate tanh(Wp tok + bz) over
    (d, f), averaged over d into a readout; ``per_entry``: its other half added per entry to a second head's W3 x."""
    from fractions import Fraction
    g = Graph()
    d, f, one, k = g.dim("d", width=1), g.dim("f", width=1), g.dim("one", base_size=1), g.dim("classes", base_size=8)
    big, half = g.dim("F", width=1), g.dim("h", width=1)
    h = g.linear(g.input("x", (g.dim("vocab", base_size=16),), "one_hot"), (f,), "W1")
    copies = g.expand(h, (d, f), "copies", new=(0,))
    z = g.linear(g.input("tok", (g.dim("tokens", base_size=16),), "one_hot"), (d, f), "Wp")
    u = g.bias(z, "shared", dims=(f,), zero_init=False, param_name="bz", param_slice=(Fraction(1, 2), Fraction(1)),
               param_dims=(big,))
    gate = g.act(u, "tanh", "gate")
    gated = g.mul(copies, gate, "gated")
    for t in (copies, z, u, gate, gated):
        t.layout = ("batch", ONE, d, f)
    logits = g.linear(g.feature_reduce(gated, d, (one, f), "mean", "mean", (2,), True), (k,), "W_out")
    if per_entry:
        y = g.bias(g.linear(g.input("x2", (g.dim("t2", base_size=16),), "one_hot"), (half,), "W3"), "own",
                   dims=(half,), zero_init=False, param_name="bz", param_slice=(Fraction(0), Fraction(1, 2)),
                   param_dims=(big,))
        logits = g.add(logits, g.linear(g.act(y, "tanh", "yt"), (k,), "W_o2"), "logits")
    g.loss(logits, CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("per_entry", [False, True], ids=["alone", "beside-a-per-entry-half"])
def test_a_shared_slice_of_a_bias_storage_is_read_by_its_own_reads_executed(per_entry):
    """A slice of a bias storage shared by the copies is a broadcast use (its slice's axis is the parameter's,
    `provenance.broadcast_axes`), never skipped, and is no draw added per entry because another slice of the same
    storage is (`provenance.slice_facts` reads a storage by every read of it): W1's and bz's sums are bounds. Init
    gradients against execution."""
    graph = _sliced_bias(per_entry)
    assert {c.site: _reading(c) for c in provenance.copy_sums(graph)} == {"copies": "bound", "shared": "bound"}
    assert _executed_off(graph, gradient_scale="init") == []


def _zero_factor(case: str) -> Graph:
    """Copies of W1 x laid (f, d) times tanh(Wp tok) (a), contracted over d with y into a readout. ``case``
    "zero_site": y = z0e tanh(Wp tok), z0e the copies of a zero-init Z0 tok2 (a's mean over d read out apart);
    "even" / "odd":
    y = tanh(z0e + b)^2 / tanh(z0e + b) times tanh(Wp tok), b drawn per entry."""
    g = Graph()
    d, f, one, k = g.dim("d", width=1), g.dim("f", width=1), g.dim("one", base_size=1), g.dim("classes", base_size=8)

    def laid(t):
        t.layout = ("batch", ONE, f, d)
        return t

    def tok(name, n):
        return g.input(name, (g.dim(n, base_size=16),), "one_hot")

    z0 = laid(g.expand(g.linear(tok("tok2", "t2"), (f,), "Z0", zero_init=True), (f, d), "z0e", new=(1,)))
    copies = laid(g.expand(g.linear(tok("x", "vocab"), (f,), "W1"), (f, d), "copies", new=(1,)))
    tz = laid(g.act(laid(g.linear(tok("tok", "tokens"), (f, d), "Wp")), "tanh", "tz"))
    a = laid(g.mul(copies, tz, "a"))
    if case == "zero_site":
        m = g.reshape(g.contract(laid(g.mul(z0, tz, "y")), tz, d, "s"), (one, f), "m")
        am = g.reshape(g.feature_reduce(a, d, (f, one), "am", "mean", (3,), True), (one, f), "am2")
        g.loss(g.linear(am, (k,), "W_a"), CROSS_ENTROPY)        # its own readout: s carries the key axis, am does not
    else:
        t = laid(g.act(laid(g.bias(z0, "b", dims=(f, d), zero_init=False)), "tanh", "tb"))
        y = laid(g.mul(laid(g.mul(t, t, "tb2")) if case == "even" else t, tz, "y"))
        m = g.reshape(g.contract(a, y, d, "s"), (one, f), "m")
    g.loss(g.linear(m, (k,), "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("case, readings", [
    ("zero_site", {"z0e": "bound", "copies": "mean-zero"}),
    ("even", {"copies": "bound", "z0e": "bound"}),
    ("odd", {"copies": "mean-zero", "z0e": "bound"})])
def test_a_factor_zero_at_init_is_no_slice_fact_of_its_derivative_executed(case, readings):
    """A factor or copied value exactly zero at init has slice facts of that point only, but the summand differentiates
    through it (d(z0e h) / dz0e = h): read not derived (a bound), and a draw added per entry to a zero value is no
    zero (`provenance.slice_facts`). The z0e copies' summands are tanh(Wp tok)^2 (even) or carry tanh'(b) (even);
    W1's carry tanh(b)^2 tanh(Wp tok)^2 (even) or tanh(b) tanh(Wp tok)^2 (odd in b's slice: the CLT sum). Init
    gradients against execution."""
    graph = _zero_factor(case)
    assert {c.site: _reading(c) for c in provenance.copy_sums(graph)} == readings
    assert _executed_off(graph, gradient_scale="init") == []


def test_a_per_entry_bias_read_twice_flips_with_neither_read():
    """A bias drawn per entry but added in two gates (one parameter, two reads) cannot flip with each read's input:
    it stays a draw of its own, and the gates odd in Wp and Wq only jointly with it leave W1's sum a bound. (Guards
    `provenance.slice_facts`' `reread_params` exclusion: without it each read alone would qualify.)"""
    g = Graph()
    d, f, one, k = g.dim("d", width=1), g.dim("f", width=1), g.dim("one", base_size=1), g.dim("classes", base_size=8)
    laid = []
    copies = g.expand(g.linear(g.input("x", (g.dim("vocab", base_size=16),), "one_hot"), (f,), "W1"), (d, f),
                      "copies", new=(0,))
    gated = copies
    for n, w in ((1, "Wp"), (2, "Wq")):
        z = g.linear(g.input(f"tok{n}", (g.dim(f"t{n}", base_size=16),), "one_hot"), (d, f), w)
        u = g.bias(z, f"b{n}", dims=(d, f), zero_init=False, param_name="bz")
        gate = g.act(u, "tanh", f"gate{n}")
        gated = g.mul(gated, gate, f"gated{n}")
        laid += [z, u, gate, gated]
    for t in (copies, *laid):
        t.layout = ("batch", ONE, d, f)
    g.loss(g.linear(g.feature_reduce(gated, d, (one, f), "mean", "mean", (2,), True), (k,), "W_out"), CROSS_ENTROPY)
    assert {c.site: _reading(c) for c in provenance.copy_sums(g)} == {"copies": "bound"}


def test_copies_differing_only_through_a_shared_matrix_are_not_identical_executed():
    """copies * tanh(Wm relu(Wp tok)): the per-copy Wp reaches the gate only through the shared matrix Wm, whose
    leaves the lineage reads as copies, and relu leaves no slice flip: the copies differ (not `copies.exact_axes`), so
    their sum is a bound, not identical. Init gradients against execution."""
    g = Graph()
    d, f, e, one, k = (g.dim("d", width=1), g.dim("f", width=1), g.dim("e", width=1), g.dim("one", base_size=1),
                       g.dim("classes", base_size=8))
    copies = g.expand(g.linear(g.input("x", (g.dim("vocab", base_size=16),), "one_hot"), (e,), "W1"), (d, e),
                      "copies", new=(0,))
    z = g.linear(g.input("tok", (g.dim("tokens", base_size=16),), "one_hot"), (d, f), "Wp")
    inner = g.act(z, "relu", "inner")
    z.layout = inner.layout = ("batch", ONE, d, f)
    v = g.linear(inner, (e,), "Wm", over=(f,))
    gate = g.act(v, "tanh", "gate")
    gated = g.mul(copies, gate, "gated")
    for t in (copies, v, gate, gated):
        t.layout = ("batch", ONE, d, e)
    g.loss(g.linear(g.feature_reduce(gated, d, (one, e), "mean", "mean", (2,), True), (k,), "W_out"), CROSS_ENTROPY)
    assert {c.site: _reading(c) for c in provenance.copy_sums(g)} == {"copies": "bound", "Wm": "bound"}
    assert _executed_off(g, gradient_scale="init") == []


def test_a_depth_tied_per_entry_bias_is_read_at_every_layer_so_never_taken_as_zero():
    """A per-entry bias in a block's gate, tied over depth: one op, but every layer reads its entries
    (`provenance.reread_params`), so no slice flip carries it along with one layer's input: it stays a flip of its
    own and the gate is sliced by no draw (`provenance.slice_facts`)."""
    g = Graph()
    d, f, one, k = g.dim("d", width=1), g.dim("f", width=1), g.dim("one", base_size=1), g.dim("classes", base_size=8)
    copies = g.expand(g.linear(g.input("x", (g.dim("vocab", base_size=16),), "one_hot"), (f,), "W1"), (d, f),
                      "copies", new=(0,))
    s = g.stream(copies, "stream", depth=Mono.of(depth=1))
    z = g.linear(g.input("tok", (g.dim("tokens", base_size=16),), "one_hot"), (d, f), "Wp")
    u = g.bias(z, "b", dims=(d, f), zero_init=False)
    gate = g.act(u, "tanh", "gate")
    x = g.mul(g.norm(s, "ln", gain=False, over=(f,)), gate, "gated")
    y = g.linear(x, (f,), "Wb", over=(f,))
    out = g.residual(s, y, "res")
    for t in (copies, s, z, u, gate, x, x.producer.inputs[0], y, out):
        t.layout = ("batch", ONE, d, f)
    g.tie_depth("b")
    g.loss(g.linear(g.feature_reduce(out, d, (one, f), "mean", "mean", (2,), True), (k,), "W_out"), CROSS_ENTROPY)
    facts = provenance.slice_facts(g)
    assert "b" in facts.flips and not facts.sliced["gate"]


def _span_prefix(fixed: bool, between: str | None = None) -> Graph:
    """Copies x_c = U v_c along a growing d (v_c: a per-copy lookup over r, ``fixed`` r or growing with width), mapped
    alike by a gain or a bias over f (``between``), W applied to each, averaged over d into a readout: W's prefix terms
    sum over d copies confined to U's span (one direction more after a bias)."""
    g = Graph()
    d, f, one, k = g.dim("d", width=1), g.dim("f", width=1), g.dim("one", base_size=1), g.dim("classes", base_size=8)
    r, o = g.dim("r", **({} if fixed else {"width": 1})), g.dim("o", width=1)
    v = g.linear(g.input("tok", (g.dim("tokens", base_size=16),), "one_hot"), (d, r), "V")
    x = g.linear(v, (f,), "U", over=(r,))
    x.layout = ("batch", ONE, d, f)
    if between is not None:
        x = g.gain(x, "gn", (f,)) if between == "gain" else g.bias(x, "bb", dims=(f,))
    y = g.linear(x, (o,), "W", over=(f,))
    for t, last in ((v, r), (x, f), (y, o)):
        t.layout = ("batch", ONE, d, last)
    g.loss(g.linear(g.feature_reduce(y, d, (one, o), "mean", "mean", (2,), True), (k,), "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("fixed, between", [(True, None), (True, "gain"), (True, "bias"), (False, None)],
                         ids=["fixed_rank", "through_a_gain", "through_a_bias", "growing_rank"])
def test_a_prefix_confined_to_a_fixed_rank_span_counts_its_positions_by_that_rank_executed(fixed, between):
    """W's prefix terms g_c (U v_c)^T = (sum_c g_c v_c^T) U^T: rank r, so a sign step reads r positions, not d
    (`linear.span_rank`, `SPAN_RANK_POSITIONS`): at a fixed r its P_eff is O(1), and Adam's first change of W's output
    against execution (read as d positions: engine 0, executed +0.31; through a gain or a bias, which map every copy
    alike, +0.29 / +0.30). A growing r is no cap."""
    from tensor_engine.assumptions import SPAN_RANK_POSITIONS
    g = _span_prefix(fixed, between)
    d = derive_for(g, ADAM, Assumptions(gradient_scale="init"))
    w = g.tensors["W"].producer
    assert w.attrs.get("span_rank", False) == fixed and (w.attrs["positions"] == ONE or not fixed)
    assert (SPAN_RANK_POSITIONS in d.param_stated["W"]) == fixed
    if not fixed:
        return
    checks = validate.conformance(g, ADAM, "width", ratios=(1, 2, 4, 8), base={**COPY_BASE, "r": 4},
                                  gradient_scale="init", batch=2, seq=8, seeds=COPY_SEEDS)
    delta = [c for c in checks if c.name == "W" and c.quantity == "delta"]
    assert delta and validate.off(delta, MLP_SIZES) == []


@pytest.mark.parametrize("site, given", [
    ("expand", dict(init_coherent=())),
    ("bias", dict(broadcast_means=(("b", BroadcastMean(None)),))),
    ("bias", dict(broadcast_means=(("b", BroadcastMean(Mono.of(width=-1))),)))], ids=["expand", "bias-none", "bias-1/n"])
def test_a_supplied_assumption_reading_identical_copies_below_coherent_is_refused(site, given):
    """Copies averaged over d are identical (`CopySum.identical`): a supplied `init_coherent` leaving their sum out, or
    a broadcast mean below its derived Theta(1), would read them CLT (gradient n^-3/2 against the derived n^-1); refused
    as a bound's is (`solve._check_copy_sums`), never silently taken."""
    graph = _copy_graph(site, "mean")
    (c,) = provenance.copy_sums(graph)
    assert c.identical
    with pytest.raises(CoherentCopySum):
        derive_for(graph, SGD, Assumptions(gradient_scale="init", **given))


def _grouped_members(fn: str, readout: bool) -> Graph:
    """tok -> E (fixed d; growing d with ``readout``) -> a broadcast group of G members (growing) -> ``fn`` -> the members
    averaged into a fixed readout, or (``readout``) merged into a readout over G h."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=16), g.dim("d", base_size=8, **({"width": 1} if readout else {}))
    members, h, k = g.dim("G", width=1), g.dim("h", base_size=8), g.dim("classes", base_size=8)
    one = g.dim("one", base_size=1)
    y = g.act(g.grouped(g.linear(g.input("tok", (vocab,), "one_hot"), (d,), "E"), members, (h,), "W_g"), fn, "a")
    if readout:
        g.loss(g.linear(g.reshape(y, (g.dim("merged", width=1),), "merge"), (k,), "W_out"), CROSS_ENTROPY)
    else:
        y.layout = ("batch", ONE, members, h)
        g.loss(g.linear(g.feature_reduce(y, members, (one, h), "mean", "mean", (2,), True), (k,), "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("fn, readout, reading", [("abs", False, "bound"), ("abs", True, "mean-zero"),
                                                  ("tanh", True, "mean-zero")])
def test_a_broadcast_groups_members_are_summed_as_copies_executed(fn, readout, reading):
    """dx = sum_c W_c^T dy_c over a broadcast group's members (claims.GROUPED_MEMBER_SUM) is a sum over copies
    separated by each member's own W_c (`provenance.copy_sums`' members): after a map even in W_c (abs) averaged into a
    fixed readout, its Stein term is common to the members: coherent, a bound (read CLT: E's grad -1/2 against the
    executed -0.21, rising); a readout over the members' rows, odd in each one's slice, keeps the CLT sum. E's init
    gradient against execution."""
    graph = _grouped_members(fn, readout)
    (c,) = provenance.copy_sums(graph)
    assert c.members and _reading(c) == reading
    base = {"vocab": 16, "d": 8, "G": 8, "h": 8, "classes": 8, "merged": 64, "one": 1}
    checks = validate.conformance(graph, SGD, "width", ratios=(1, 2, 4, 8), base=base, gradient_scale="init",
                                  batch=2, seq=8, seeds=COPY_SEEDS)
    grads = [c for c in checks if c.name == "E" and c.quantity in ("grad", "param")]
    assert grads and validate.off(grads, MLP_SIZES) == []


@pytest.mark.parametrize("summed", [False, True], ids=["read-out", "summed"])
def test_a_repeat_carries_the_members_to_their_readout(summed):
    """A repeat of the members' axis (repeat_interleave, as GQA's or GDN's shared q / k heads) copies each member's
    entries apart, summing none (`Primitive.repeats`): the members' copies reach the readout's rows odd in each one's
    slice past an even map (abs), so their sum stays CLT; read as summed at the repeat, they would be a bound. Planted
    (``summed``): the repeated axis summed before the readout, the copies meet behind the even map there: a bound."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=16), g.dim("d", base_size=8, width=1)
    members, h, k = g.dim("G", base_size=4, width=1), g.dim("h", base_size=8, width=1), g.dim("classes", base_size=8)
    y = g.act(g.grouped(g.linear(g.input("tok", (vocab,), "one_hot"), (d,), "E"), members, (h,), "W_g"), "abs", "a")
    repeated = g.dim("G2", base_size=8, width=1)
    y = g.expand(y, (repeated, h), "repeat", new=())
    if summed:
        y.layout = ("batch", ONE, repeated, h)
        y = g.feature_reduce(y, repeated, (g.dim("one", base_size=1), h), "sum", "sum", (2,), True)
    else:
        y = g.reshape(y, (g.dim("merged", width=2),), "merge")
    g.loss(g.linear(y, (k,), "W_out"), CROSS_ENTROPY)
    (c,) = [c for c in provenance.copy_sums(g) if c.members]
    assert _reading(c) == ("bound" if summed else "mean-zero")
    assert not summed or "not odd on every path" in c.bound


@pytest.mark.parametrize("tied", [(), ("W_gate",), ("W_up",)], ids=["untied", "tied-gate", "tied-up"])
def test_a_later_layers_draws_separate_a_broadcast_gates_copies_only_untied(tied):
    """x + g(x) f(x), the gate one scalar per position expanded over d: its copies reach the next layer's W_up and
    W_gate through the stream, odd in their column slices there, a fresh draw (`separated`'s ``fresh``), so the sum is
    mean zero. Planted: one of them depth-tied, the same draw as the layer's own, it moves the copies' value: a bound."""
    g = M.gated_residual(broadcast=True)
    if tied:
        g.tie_depth(*tied)
    (c,) = provenance.copy_sums(g)
    assert c.site == "gate_d" and _reading(c) == ("bound" if tied else "mean-zero")


def _heads_group(fn: str) -> Graph:
    """tok -> E -> G members growing in heads at the fixed fan-in d -> ``fn`` -> summed -> a readout over h."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=16), g.dim("d", base_size=8)
    members, h, k = g.dim("G", base_size=4, heads=1), g.dim("h", base_size=8, width=1), g.dim("classes", base_size=8)
    y = g.act(g.grouped(g.linear(g.input("tok", (vocab,), "one_hot"), (d,), "E"), members, (h,), "W_g"), fn, "a")
    y.layout = ("batch", ONE, members, h)
    g.loss(g.linear(g.feature_reduce(y, members, (g.dim("one", base_size=1), h), "sum", "sum", (2,), True), (k,),
                    "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("fn, planted", [("tanh", False), ("abs", True)], ids=["odd", "planted-even"])
def test_a_member_sum_growing_at_a_fixed_fan_in_keeps_its_clt_size_executed(fn, planted, monkeypatch):
    """`UNCORRELATED_COPY_GRADIENTS`' count condition along heads at a fixed fan-in: the members' coherent Stein terms
    are each set by their share of the O(1) logits, so the mean-zero (tanh) sum stays CLT-sized: E's init gradient
    conforms. Read linearly, the logits are additive over the W_c, so the condition holds; the plant is an under-read
    the check must catch: past abs (a common mean, a bound) the members read mean zero (`read_mean_zero`), and the
    conformance fires."""
    graph = _heads_group(fn)
    if planted:
        read_mean_zero(monkeypatch, lambda graph, c: c.members)
    (c,) = provenance.copy_sums(graph)
    assert c.members and _reading(c) == "mean-zero"
    base = {"vocab": 16, "d": 8, "G": 4, "h": 8, "classes": 8, "one": 1}
    checks = validate.conformance(graph, SGD, "heads", ratios=(1, 4, 16, 64), base=base, gradient_scale="init",
                                  batch=2, seq=8, seeds=COPY_SEEDS)
    grads = [c for c in checks if c.name == "E" and c.quantity in ("grad", "param")]
    assert grads and bool(validate.off(grads, MLP_SIZES)) is planted


@pytest.mark.parametrize("routed", [True, False])
def test_identical_members_of_a_routed_group_are_a_bound(routed, monkeypatch):
    """Members nothing separates are identical, but a route reaches only k of the G: their sum over all G, read
    coherent, is an upper bound (sqrt(k G) times its RMS over all), so the gradients reading it are not attained. The
    route's weights separate the members of every graph, so their separation is stubbed away to reach the reading."""
    monkeypatch.setattr(provenance, "separated", lambda *args: {(frozenset(), False)})
    graph = routed_group()[0] if routed else _grouped_members("abs", False)
    (c,) = [c for c in provenance.copy_sums(graph) if c.members]
    assert _reading(c) == ("bound" if routed else "identical")
    assumptions = solve.resolve_assumptions(graph, Assumptions())
    assert (c in provenance.bounded_copy_sums(graph, assumptions)) == routed


def test_a_batched_groups_span_has_a_block_per_member():
    """A batched group's G members each map their own input (a block-diagonal map): its output vectors over (G, h)
    span rank G r, not r, so W reading them over that fan-in is not capped (`linear.span_rank`)."""
    from tensor_engine.primitives.linear import span_rank, use_axes
    g = Graph()
    members, r, h, o = g.dim("G", width=1), g.dim("r", base_size=4), g.dim("h", base_size=4), g.dim("o", width=1)
    v = g.linear(g.input("tok", (g.dim("tokens", base_size=16),), "one_hot"), (members, r), "V")
    w = g.linear(g.grouped(v, members, (h,), "U"), (o,), "W", over=(members, h)).producer
    assert span_rank(w, *use_axes(w)) is None


def test_a_scale_varying_along_the_copies_is_no_shared_map():
    """A free multiplier varying along d (as a fixed table may) scales each copy apart: their span is no longer U's,
    so W2 is not capped (`Primitive.keeps_span`)."""
    from tensor_engine.primitives.linear import span_rank, use_axes
    g = _span_prefix(True)
    w = g.tensors["W"].producer
    x = w.inputs[0]
    t = g.scale(x, None, "tab", free_axes=("d",))
    t.layout = x.layout
    w2 = g.linear(t, (g.dims["o"],), "W2", over=(g.dims["f"],)).producer
    assert span_rank(w, *use_axes(w)) is not None and span_rank(w2, *use_axes(w2)) is None


def test_only_underived_axis_links_make_a_copy_sum_a_bound(monkeypatch):
    """A copy sum whose separators cannot be read for want of axis links (`UnlinkedAxes`) is a stated bound; any other
    refusal on the way is not swallowed into one."""
    from tensor_engine.errors import UnlinkedAxes
    for error, bound in ((UnlinkedAxes("no links"), True), (DerivationError("boom"), False)):
        def raising(*args, error=error, **kwargs):
            raise error
        graph = _copy_graph("expand", "weight")
        monkeypatch.setattr(provenance, "separated", raising)
        if bound:
            (c,) = provenance.copy_sums(graph)
            assert c.bound and "no links" in c.bound
        else:
            with pytest.raises(DerivationError, match="boom"):
                provenance.copy_sums(graph)


def test_an_incomparable_span_cap_refuses_only_a_sign_step():
    """Only a sign step reads P_eff (`rules.update_gains`): W's P_eff (seq) capped at the rank of its inputs' span (n)
    is no one power, so Adam is refused and SGD and Muon derive (`solve._check_sign_positions`)."""
    from tensor_engine import MUON
    from tests.plants.engine import _incomparable_span
    for optimizer in (SGD, MUON):
        g = _incomparable_span()
        assert derive_for(g, optimizer).params["W"].grad is not None and "incomparable" in g.tensors["W"].producer.attrs
    with pytest.raises(DerivationError, match="a sign step's P_eff"):
        derive_for(_incomparable_span(), ADAM)


@pytest.mark.parametrize("case", ["span", "members", "incomparable"])
def test_the_copy_sums_do_not_read_what_their_refresh_writes(case):
    """`refresh_use_attrs` writes P_eff and ``coherent_members`` after `_derive`'s copy sums and absorption are
    memoized (no `provenance.refreshing` scope): both are the same before and after it."""
    from tensor_engine import absorption
    from tensor_engine.primitives.base import REFRESHED, refresh_use_attrs
    from tests.plants.engine import _incomparable_span
    g = {"span": lambda: _span_prefix(True), "members": lambda: _grouped_members("abs", False),
         "incomparable": _incomparable_span}[case]()

    def memos():
        with provenance.memoized({}):
            return provenance.copy_sums(g), absorption.contributions(g)
    before = memos()
    refresh_use_attrs(g)
    assert any(set(op.attrs) & {*REFRESHED, "builder_positions"} for op in g.ops)     # it wrote something
    assert memos() == before


@pytest.mark.parametrize("positions", [ONE, Mono.of(positions=1)], ids=["fixed", "growing"])
def test_a_transformers_first_step_derives_over_its_positions(positions):
    """A standard transformer's matrices over a (growing) positions axis: their prefix copies are not read coherent
    (`copy_sums`), so its first step is not refused (`step_constants._rule`) and steps them."""
    from tensor_engine.step_constants import step_constants
    from tensor_engine.torch_optim import DEFAULT_BETAS
    from tests.derivation_grid import BASE
    g = M.deep_transformer(modern=True, positions=positions)
    d = derive_for(g, ADAM)
    ratios = {"width": 1.0, "depth": 1.0} | ({"positions": 1.0} if positions.powers else {})
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(BASE, ratios, {"stream": 2}))
    assert not model.coherent_copies
    stepped = {name for name, _ in step_constants(model, ADAM, betas=DEFAULT_BETAS).params}
    assert {"embed", "W_v", "W_o", "W_gate", "W_up", "W_down"} <= stepped
