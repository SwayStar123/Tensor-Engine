"""The sum over repeated uses (`expand` backward, `claims.BROADCAST_BACKWARD_SUM`): coherent where training has built a part of
the copies' gradients that they share, a CLT sum otherwise (todo P0.7.1).

The reading is derived per expand op from the graph (`provenance.copy_common`: a trainable weight, not upstream of the expand,
on or after a consumer of its copies) and applies at the training gradient scale only; at init copies whose gradient
summand is odd in each copy's own draw of a random weight have mean-zero gradients, a CLT sum under the stated
`uncorrelated copy gradients`; copies nothing separates are identical, a coherent sum at either scale; others (apart by
data alone, an even map or derivative, a shared odd factor or added draw) read coherent, a stated upper bound
(`provenance.copy_sums`, section 3). Checked against (1) the Tensor Programs limit of the same graph (`tp.program`,
which the engine's reading did not enter) and (2) finite-width execution (`experiments/copy_gradient.py`: the gradient
at the shared value's output along width over independent seed sets (`tests/slope_null.py`), Adam and SGD).
"""
import gc
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch

from experiments.copy_gradient import CASES, mean_fractions
from tensor_engine import (ADAM, SGD, Assumptions, BroadcastMean, Graph, Mono, derive_for, parameterize, provenance,
                           validate)
from tensor_engine.assumptions import COEFFICIENT_GRADIENT_INDEPENDENCE, EXACT_COPIES, UNCORRELATED_COPY_GRADIENTS
from tensor_engine.errors import CoherentCopySum, DerivationError
from tensor_engine.exponents import ONE, mono_max
from tensor_engine.graph import total_size
from tensor_engine.bounds import bounds
from tensor_engine.rules import sum_gains
from tensor_engine.tp.finite import finite_trace
from tensor_engine.tp.program import LimitModel
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.model_zoo import models as M
from tests.cached import copied
from tests.test_conformance import MLP_SIZES
from tests.slope_null import SETS, Mean, log_slope
from tests.tp_checks import converged, limit_vs_finite, series_at, visible_rms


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
    g.loss(x if separated is not None else g.act(x, "tanh"))
    return g


def _differing_copies(readout: bool) -> Graph:
    """tok -> E -> W_c (out: heads growing x n, a per-copy random projection) -> gain w over n -> tanh -> (``readout``:
    W_out ->) loss: w's gradient sums over copies apart in the forward."""
    g = Graph()
    n = g.dim("n", base_size=16)
    copies = g.dim("copies", width=1, base_size=2)
    x = g.linear(g.linear(g.input("tok", g.dim("vocab", base_size=8)), n, "E"), (copies, n), "W_c")
    x = g.act(g.gain(x, "w", (n,)), "tanh")
    g.loss(g.linear(x, g.dim("out", base_size=8), "W_out") if readout else x)
    return g


def _executed_growth(graph: Graph, at: Assumptions | None, rules=None, target: bool = True, of: str = "E") -> float:
    """The width slope of the gradient RMS of ``of`` (E: at its output; a broadcast parameter: its own; GraphModel
    float64; loss |y - t|^2 / 2 summed over the loss inputs, t a fixed Gaussian target over y's last dim, alike in
    every copy, or zero; a dense input "d" standard Gaussian) between ratios 4 and 64, the RMS over four seeds at each;
    run at the derivation under ``at``, or with ``rules`` and no derivation."""
    d = None if rules is not None else derive_for(graph, SGD, at)
    rules = rules if rules is not None else parameterize(d, SGD)
    base = {"vocab": 8, "n": 16, "copies": 2, "h": 16, "out": 8}
    rms = []
    for ratio in (4, 64):
        runs = []
        for seed in range(4):
            torch.manual_seed(seed)
            model = GraphModel(graph, d, rules, Shape(base, {"width": ratio}, {})).double()
            data = {"d": torch.randn(1, 1, *(base[k.name] * ratio ** int(k.size.get("width")) for k in
                                             graph.tensors["d"].dims), dtype=torch.float64)} if "d" in graph.tensors else {}
            ys, rec = model.forward(torch.tensor([[3]]), record=True, retain_grad=True, inputs=data)
            sum((y - torch.randn(y.shape[-1], generator=torch.Generator().manual_seed(seed), dtype=y.dtype) * target)
                .pow(2).sum() / 2 for y in ys).backward()
            grad = rec[of][0].grad if of == "E" else dict(model.named_parameters())[f"params.{of}__0"].grad
            runs.append(float(grad.pow(2).mean()))
        rms.append(np.sqrt(np.mean(runs)))
    return float(np.log(rms[1] / rms[0]) / np.log(16))


@pytest.mark.parametrize("separated", [None, *SEPARATIONS])
def test_identical_copies_sum_coherently_and_separated_ones_as_clt_executed(separated):
    """Nothing after the expand separates the copies but the loss's targets (`provenance.TARGETS`, alike here): E's
    gradient sums them coherently, a stated bound (`provenance.copy_sums`, read through `Assumptions.init_coherent`;
    its CLT reading refused), at either gradient scale, with `uncorrelated copy gradients` not stated. A per-copy
    random weight after the expand separates them where a readout (then a tanh or a norm over its fixed outputs) reads
    them: a CLT sum, the assumption stated. E's executed gradient grows with width at the engine's exponent (measured
    1.00 against 1; -0.51, -0.47 against -1/2; 0.03 against 0), half an order away from the other reading's (the
    copies' sum read the other way)."""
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
    measured = _executed_growth(g, at)
    assert measured == pytest.approx(expected, abs=0.1), (measured, expected)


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
    g.loss(g.linear(z, g.dim("out", base_size=8), "W_out") if readout else z)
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
    assert _executed_growth(g, at, target=readout) == pytest.approx(expected, abs=0.1)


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
        g.loss(g.act(g.stop_gradient(x, "sg"), "tanh"))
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
    expected, measured = float(d.grad["E"].get("width")), _executed_growth(g, at)
    assert measured == pytest.approx(expected, abs=0.1)
    if not stopped:
        assert measured - (expected - 0.5) > 0.3       # the CLT reading, half an order below, under-states it


def test_a_bound_beside_a_lower_order_attained_path_is_not_attained_executed():
    """E feeds copies a per-copy W_c reads straight into the loss (a bounded coherent sum, n^1) and a readout W_d (an
    attained path of lower order): the attained path does not reach the bound's order, so E's gradient and update are
    upper bounds (`solve._attained_by_order`), not checked two-sided. Executed, E's gradient grows below the bound
    (0.73 with a Gaussian target, 0.80 with a zero one, against n^1)."""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=8), g.dim("n", base_size=16)
    e = g.linear(g.input("tok", vocab), n, "E")
    x = g.expand(e, (g.dim("copies", width=1, base_size=2), n), "x_c", new=(0,))
    g.loss(g.act(g.linear(x, g.dim("h", width=1, base_size=16), "W_c"), "tanh"))
    g.loss(g.linear(e, g.dim("out", base_size=8), "W_d"))
    at = Assumptions(gradient_scale="init")
    d = derive_for(g, SGD, at)
    assert "E" in d.unattained_grads[0] and "E" in d.unattained_grads[1] and d.attained_delta.get("E") is None
    assert not {"W_c", "W_d"} & d.unattained_grads[0]          # the control: their own gradients are attained
    assert {("grad", "E"), ("param", "E"), ("delta", "E")} <= set(bounds(d, d, "width", None))
    expected = float(d.grad["E"].get("width"))
    for target in (True, False):
        assert _executed_growth(g, at, target=target) < expected        # the bound holds, not attained


def test_a_parameter_reaching_the_copies_through_a_stop_gradient_does_not_read_their_sum():
    """x_c copies stop_gradient(E) + F, then W_c per copy -> tanh -> loss (a bounded sum): only F's gradient reads
    it."""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=8), g.dim("n", base_size=16)
    tok = g.input("tok", vocab)
    x = g.add(g.stop_gradient(g.linear(tok, n, "E"), "sg"), g.linear(tok, n, "F"), "x")
    x = g.expand(x, (g.dim("copies", width=1, base_size=2), n), "x_c", new=(0,))
    g.loss(g.act(g.linear(x, g.dim("h", width=1, base_size=16), "W_c"), "tanh"))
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
    g.loss(g.act(x, "tanh"))
    g.loss(g.linear(x, g.dim("h", width=1), "W_c"))
    d = derive_for(g, SGD)
    assert "x_c" in {t.name for t, _ in d.assumptions.init_coherent}
    assert UNCORRELATED_COPY_GRADIENTS not in d.param_stated["E"]
    assert "an upper bound" in {s.name: s.statement for s in d.stated}["coherent copies at x_c"]


def test_a_per_copy_weight_the_loss_reads_through_does_not_separate_the_copies_executed():
    """expand -> W_c (per copy) -> tanh -> loss: each copy's gradient W_c^T f(W_c x) is even in W_c, read in the forward
    too: its Stein term, summed over W_c's growing output, is common to the copies and coherent over them; no readout
    follows: read coherent, a stated upper bound (n^1 for E's gradient), not CLT (n^1/2). Executed with the readout
    control's rules for E and W_c (the same fans) and a zero target (the loss gradient all logit-dependent): E's
    gradient grows like the coherent sum, slope 0.94 between ratios 4 and 64 (0.78 with a Gaussian target, whose
    logit-independent part adds the CLT term a K beside the common b K^2)."""
    control = derive_for(_identical_copies(separated="readout"), SGD, Assumptions(gradient_scale="init"))
    rules = parameterize(control, SGD)
    graph = _identical_copies(separated="direct")
    d = derive_for(graph, SGD, Assumptions(gradient_scale="init"))
    assert "coherent copies at x_c" in {s.name for s in d.stated} and d.grad["E"] == Mono.of(width=1)
    slope = _executed_growth(graph, None, {name: rules[name] for name in ("E", "W_c")}, target=False)
    assert slope == pytest.approx(1, abs=0.1), slope


def test_copies_apart_in_the_forward_are_mean_zero_only_through_a_readout_executed():
    """A gain w over the features of per-copy projections (copies apart in the forward): its gradient sums
    f(W_c x) (W_c x) over the copies, whose Stein term in W_c is common unless a readout reads them. With one: a CLT
    sum under `uncorrelated copy gradients` (engine n^-1/2, measured -0.46); without: its mean is read at init too, a
    stated upper bound (engine n^1, measured 0.96)."""
    at = Assumptions(gradient_scale="init")
    for readout in (True, False):
        graph = _differing_copies(readout)
        d = derive_for(graph, SGD, at)
        stated = {s.name for s in d.param_stated["w"]}
        assert UNCORRELATED_COPY_GRADIENTS.name in stated
        assert ("broadcast gradient mean at w" in stated) is not readout
        expected = float(d.params["w"].grad.get("width"))
        assert expected == (-0.5 if readout else 1)
        assert _executed_growth(graph, at, of="w") == pytest.approx(expected, abs=0.1)


def test_a_sum_no_trained_gradient_reads_is_no_sum():
    """Copies of a graph input (nothing trained upstream) or behind a stop-gradient: no trained gradient reads their
    sum, nothing is read or refused."""
    g = Graph()
    n, copies = g.dim("n", width=1, base_size=16), g.dim("copies", width=1, base_size=2)
    x = g.expand(g.input("x", n, encoding="dense"), (copies, n), "x_c", new=(0,))
    g.loss(g.act(g.linear(x, g.dim("h", width=1, base_size=16), "W_c"), "tanh"))
    stopped = Graph()
    n, copies = stopped.dim("n", base_size=16), stopped.dim("copies", width=1, base_size=2)
    e = stopped.linear(stopped.input("tok", stopped.dim("vocab", base_size=8)), n, "E")
    stopped.loss(stopped.act(stopped.stop_gradient(stopped.expand(e, (copies, n), "x_c", new=(0,)), "sg"), "tanh"))
    stopped.loss(stopped.linear(e, stopped.dim("out", base_size=8), "W_out"))
    for graph in (g, stopped):
        assert provenance.copy_sums(graph) == []
        derive_for(graph, SGD)


def _sink(growing: bool) -> Graph:
    """A sink softmax over keys growing (or not) with ``keys``: its sink w's gradient sums over the keys' weights."""
    g = Graph()
    heads, key_dim = g.dim("heads", width=1), g.dim("key_dim")
    queries, keys = (g.input(name, (heads, key_dim), encoding="dense") for name in ("queries", "keys"))
    probs = g.sink_softmax(g.contract(queries, keys, key_dim, "scores"), "probs", sink="w",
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
    """Nothing separates the copies but the loss's targets (`provenance.TARGETS`): the parameter's gradient is their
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
    then over the sources, the query's copies (`uncorrelated copy gradients`), each stated where its count grows."""
    stated = derive_for(_depth_read(features, depth), SGD, Assumptions(gradient_scale="init")).param_stated["w"]
    assert (COEFFICIENT_GRADIENT_INDEPENDENCE in stated) is features
    assert (UNCORRELATED_COPY_GRADIENTS in stated) is depth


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


def _limit(trainable, optimizer, lr, virtual):
    tokens, targets = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
    cmp = limit_vs_finite(M.copy_sum(trainable), optimizer, BASE, tokens, targets, 2, ratios=(16, 64), virtual=virtual,
                          limit_seeds=2, finite_seeds=4, gradients=True, lr=lr)
    return cmp.rows[(1, ("grad V", 0))]


@copied
def _series(trainable, optimizer, lr, virtual, seed=0, grow_slot=False):
    """The limit's step-1 gradient of the shared value V (its series in r) and the run's null tests."""
    graph = M.copy_sum(trainable, grow_slot)
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    tokens, targets = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
    trace = LimitModel(graph, d, parameterize(d, optimizer), optimizer, BASE, base_lr=lr, virtual=virtual, seed=seed,
                       base_eps=None).train(tokens, targets, 2)
    result = trace.grads[1][("V", 0)], trace.resolution
    del graph, d, trace
    gc.collect()                                  # the run's graphs are cyclic: ~1.1 GB per series otherwise
    return result


def _rms(series, e):
    return float(series.terms[Fraction(e)].coef.pow(2).mean().sqrt()) if Fraction(e) in series.terms else 0.0


@pytest.mark.slow
@pytest.mark.parametrize("optimizer, lr, virtual", [(SGD, 0.5, 128), (ADAM, 0.02, 512)], ids=["sgd", "adam"])
def test_the_tp_limit_has_a_common_part_at_step_one_iff_the_consumers_train(optimizer, lr, virtual):
    """After one step the shared value's gradient has a part r^1/2 above its CLT init order (a law of large numbers
    over the copies) when the consumers train (the trained weights build a part the copies share), and none when they
    are frozen; besides it, in both, the CLT sum of the copies' independent Gaussian parts (Z-hat of W_c, a fresh
    Gaussian per copy, at the init order). So the trained case's RMS is its coherent order plus a correction r^-1/2
    below it (not flat to 1% between ratios 16 and 64), the frozen one exactly its CLT order. The orders are the
    engine's (`_grads`)."""
    trained, tests = _series(True, optimizer, lr, virtual)
    frozen, _ = _series(False, optimizer, lr, virtual)
    (coherent, clt), (_, frozen_clt) = ((g.get("width") for g in _grads(t, optimizer)) for t in (True, False))
    assert trained.lead == coherent == clt + Fraction(1, 2) and _rms(trained, coherent) > 0.01
    assert frozen.lead == frozen_clt and _rms(frozen, frozen_clt + Fraction(1, 2)) == 0.0
    # the copies' common part is a sum of identical terms and their Gaussian parts an exact CLT sum (`GaussianMatrix.parts`):
    # no entry is left to the null test's resolution
    assert tests.unresolved == 0
    trainable, frozen = _limit(True, optimizer, lr, virtual), _limit(False, optimizer, lr, virtual)
    assert trainable["fin"][64] == pytest.approx(4.0 ** float(coherent) * trainable["fin"][16], rel=0.2)
    assert trainable["fin"][64] == pytest.approx(trainable["lim"][64], rel=0.3)
    assert frozen["lim"][64] == pytest.approx(4.0 ** float(frozen_clt) * frozen["lim"][16], rel=0.01)   # exactly CLT
    assert frozen["fin"][64] == pytest.approx(frozen["lim"][64], rel=0.3)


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
    The law-of-large-numbers coefficient with a fixed slot within 10%."""
    def mean(virtual, e):
        return sum(_rms(_series(True, optimizer, lr, virtual, seed, grow_slot)[0], e) for seed in range(3)) / 3
    coarse, fine = virtuals
    clt = _series(True, optimizer, lr, coarse, 0, grow_slot)[0].lead - Fraction(1, 2)
    assert 1 / bound < mean(fine, clt) / mean(coarse, clt) < bound
    if not grow_slot:
        assert mean(fine, 0) == pytest.approx(mean(coarse, 0), rel=0.1)


@pytest.mark.slow
def test_growing_slot_step_one_relu_mask_is_pre_asymptotic():
    """With a growing slot z = W_c v_rep is r^-1/2 at init (coefficient ~0.96) and its step-1 change r^0 (~0.14), so the
    limit's relu mask is that of the change alone; the init part still dominates until r ~ 50 and relu has no Taylor
    correction to carry it. The limit's step-1 gradient at W_c's output matches the finite network's gradient taken
    with the change's mask (1{z1 - z0 > 0} dL/dz) within 10% at r = 16 and 64; the finite gradient itself (mask
    1{z1 > 0}) is 0.75-0.85 of it there (W_c^T of it, the shared value's gradient, follows): a known pre-asymptotic
    gap, not a rule."""
    graph = M.copy_sum(True, True)
    d = derive_for(graph, SGD, init_independent_of=("depth",))
    rules = parameterize(d, SGD)
    tokens, targets = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
    traces = [LimitModel(graph, d, rules, SGD, BASE, base_lr=0.5, virtual=16, seed=s, base_eps=None)
              .train(tokens, targets, 2) for s in range(2)]
    for r in (16, 64):
        assert not any(converged(t.values[1][("W_c", 0)], r) for t in traces)
        limit = np.sqrt(np.mean([visible_rms(series_at(t.grads[1][("W_c", 0)], r))[0] ** 2 for t in traces]))
        masked, actual = [], []
        for s in range(4):
            f = finite_trace(graph, d, rules, SGD, BASE, {"width": float(r)}, tokens, targets, 2, base_lr=0.5, seed=s,
                             base_eps=None)
            change = f["values"][1][("W_c", 0)] - f["values"][0][("W_c", 0)]
            masked.append(((change > 0) * f["grads"][1][("z", 0)]).double().pow(2).mean().item())
            actual.append(f["grads"][1][("W_c", 0)].double().pow(2).mean().item())
        assert np.sqrt(np.mean(masked)) / limit == pytest.approx(1, abs=0.1)
        assert 0.75 < np.sqrt(np.mean(actual)) / limit < 0.85


# ----- (2) finite width ---------------------------------------------------------------------------------------------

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
    ratios = (1, 2, 4, 8, 16, 32)
    runs = [mean_fractions(case, optimizer, steps, lr, 32, ratios, (k,)) for k in range(SETS)]
    measured = [Mean.of([log_slope(ratios, run[i]) for run in runs]) for i in range(2)]
    expected, competing = _exponents(case, optimizer, steps)
    for mean, e, c in zip(measured, expected, competing):
        assert mean.conforms(e), (case, steps, mean, e)
        assert mean.rejects(c, at=e), (case, steps, mean, c)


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
    g.loss(g.linear(out, (k,), "W_out"))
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
    g.loss(g.linear(g.feature_reduce(y, d, (one, o), "mean", "mean", (2,), True), (k,), "W_out"))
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
    g.loss(g.linear(g.feature_reduce(out, d, (one, f), "mean", "mean", (2,), True), (k,), "W_out"))
    for name in frozen:
        g.freeze(name)
    return g


def _reading(c) -> str:
    return "identical" if c.identical else "bound" if c.bound else "mean-zero"


def _executed_off(graph: Graph, **scale) -> list[str]:
    """The init gradients of the trained parameters reading a copy sum and Adam's first change of their outputs (a sign
    step acts on a common part coherently, `provenance.shared_along`), against execution (`validate.off`)."""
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


def test_a_sign_step_reads_a_shared_random_bias_through_a_matrix_as_a_common_part_executed():
    """Wm applied to copies gated by tanh(Wp tok + bz), bz random and shared: the terms Wm's prefix sums share a part no
    one copy's slice of Wp flips (`provenance.shared_along`: `COMMON`), which Adam's sign step acts on coherently. Its
    first change of Wm's output against execution, at widths 32-128 (at 8-64 the common part is pre-asymptotic)."""
    graph = _bias_gated("random", product="after")
    assert provenance.shared_along(graph, graph.tensors["gated"], 0, prefix=True) == provenance.COMMON
    checks = validate.conformance(graph, ADAM, "width", ratios=(4, 8, 16), base=COPY_BASE, gradient_scale="init",
                                  batch=2, seq=8, seeds=COPY_SEEDS)
    delta = [c for c in checks if c.name == "Wm" and c.quantity == "delta"]
    assert delta and validate.off(delta, MLP_SIZES) == []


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
    g.loss(logits)
    return g


@pytest.mark.parametrize("per_entry", [False, True], ids=["alone", "beside-a-per-entry-half"])
def test_a_shared_slice_of_a_bias_storage_is_read_by_its_own_reads_executed(per_entry):
    """A slice of a bias storage shared by the copies is a broadcast use (its slice's axis is the parameter's,
    `Primitive.param_slice_attr`), never skipped, and is no draw added per entry because another slice of the same
    storage is (`provenance.slice_facts` reads a storage by every read of it): W1's and bz's sums are bounds. Init
    gradients against execution."""
    graph = _sliced_bias(per_entry)
    assert {c.site: _reading(c) for c in provenance.copy_sums(graph)} == {"copies": "bound", "shared": "bound"}
    assert _executed_off(graph, gradient_scale="init") == []


def _zero_factor(case: str) -> Graph:
    """Copies of W1 x laid (f, d) times tanh(Wp tok) (a), contracted over d with y into a readout. ``case``
    "zero_site": y = z0e tanh(Wp tok), z0e the copies of a zero-init Z0 tok2 (plus a's mean over d); "even" / "odd":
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
        s = g.reshape(g.contract(laid(g.mul(z0, tz, "y")), tz, d, "s"), (one, f), "s2")
        m = g.add(s, g.reshape(g.feature_reduce(a, d, (f, one), "am", "mean", (3,), True), (one, f), "am2"), "m")
    else:
        t = laid(g.act(laid(g.bias(z0, "b", dims=(f, d), zero_init=False)), "tanh", "tb"))
        y = laid(g.mul(laid(g.mul(t, t, "tb2")) if case == "even" else t, tz, "y"))
        m = g.reshape(g.contract(a, y, d, "s"), (one, f), "m")
    g.loss(g.linear(m, (k,), "W_out"))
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
    g.loss(g.linear(g.feature_reduce(gated, d, (one, f), "mean", "mean", (2,), True), (k,), "W_out"))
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
    g.loss(g.linear(g.feature_reduce(gated, d, (one, e), "mean", "mean", (2,), True), (k,), "W_out"))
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
    g.loss(g.linear(g.feature_reduce(out, d, (one, f), "mean", "mean", (2,), True), (k,), "W_out"))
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
    g.loss(g.linear(g.feature_reduce(y, d, (one, o), "mean", "mean", (2,), True), (k,), "W_out"))
    return g


@pytest.mark.parametrize("fixed, between", [(True, None), (True, "gain"), (True, "bias"), (False, None)],
                         ids=["fixed_rank", "through_a_gain", "through_a_bias", "growing_rank"])
def test_a_prefix_confined_to_a_fixed_rank_span_counts_its_positions_by_that_rank_executed(fixed, between):
    """W's prefix terms g_c (U v_c)^T = (sum_c g_c v_c^T) U^T: rank r, so a sign step reads r positions, not d
    (`linear.span_rank`, `SPAN_RANK_POSITIONS`): at a fixed r its P_eff is O(1), and Adam's first change of W's output
    against execution (read as d positions: engine 0, executed +0.31; through a gain or a bias, which map every copy
    alike, +0.29 / +0.30). A growing r is no cap (there W's prefix is read a common part, `provenance.shared_along`;
    executed -0.19, an over-statement)."""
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


def _fan_in_copies_over_positions() -> Graph:
    """Copies of E's output along a growing c read as W's fan-in, at P_eff growing along seq: P_eff (seq) and the fan-in
    read apart (n) are incomparable."""
    g = Graph(seq=Mono.of(seq=1), positions=Mono.of(seq=1))
    c, f, o, k = g.dim("c", width=1), g.dim("f", width=1), g.dim("o", width=1), g.dim("classes", base_size=8)
    x = g.expand(g.linear(g.input("x", (g.dim("vocab", base_size=16),), "one_hot"), (f,), "E"), (c, f), "copies",
                 new=(0,))
    g.loss(g.linear(g.act(g.linear(x, (o,), "W", over=(c, f)), "tanh"), (k,), "W_out"))
    return g


def test_an_incomparable_fan_in_cap_refuses_only_a_sign_step():
    """Only a sign step reads P_eff (`rules.update_gains`), so the min of an incomparable P_eff and fan-in read apart
    refuses Adam and derives SGD and Muon (`solve._check_sign_positions`)."""
    from tensor_engine import MUON
    for optimizer in (SGD, MUON):
        assert derive_for(_fan_in_copies_over_positions(), optimizer).params["W"].grad is not None
    with pytest.raises(DerivationError, match="a sign step's P_eff"):
        derive_for(_fan_in_copies_over_positions(), ADAM)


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


def _grouped_members(fn: str, readout: bool) -> Graph:
    """tok -> E (fixed d; growing d with ``readout``) -> a broadcast group of G members (growing) -> ``fn`` -> the members
    averaged into a fixed readout, or (``readout``) merged into a readout over G h."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=16), g.dim("d", base_size=8, **({"width": 1} if readout else {}))
    members, h, k = g.dim("G", width=1), g.dim("h", base_size=8), g.dim("classes", base_size=8)
    one = g.dim("one", base_size=1)
    y = g.act(g.grouped(g.linear(g.input("tok", (vocab,), "one_hot"), (d,), "E"), members, (h,), "W_g"), fn, "a")
    if readout:
        g.loss(g.linear(g.reshape(y, (g.dim("merged", width=1),), "merge"), (k,), "W_out"))
    else:
        y.layout = ("batch", ONE, members, h)
        g.loss(g.linear(g.feature_reduce(y, members, (one, h), "mean", "mean", (2,), True), (k,), "W_out"))
    return g


@pytest.mark.parametrize("fn, readout, reading", [("abs", False, "bound"), ("abs", True, "mean-zero"),
                                                  ("tanh", True, "mean-zero")])
def test_a_broadcast_groups_members_are_summed_as_copies_executed(fn, readout, reading):
    """dx = sum_c W_c^T dy_c over a broadcast group's members (claims.GROUPED_MEMBER_SUM) is a sum over copies
    separated by each member's own W_c (`provenance.copy_sums`' members): after a map even in W_c (abs) averaged into a
    fixed readout, its Stein term is common to the members: coherent, a bound (read CLT: E's grad -1/2 against the
    executed -0.22, rising); a readout over the members' rows, odd in each one's slice, keeps the CLT sum. E's init
    gradient against execution."""
    graph = _grouped_members(fn, readout)
    (c,) = provenance.copy_sums(graph)
    assert c.members and _reading(c) == reading
    base = {"vocab": 16, "d": 8, "G": 8, "h": 8, "classes": 8, "merged": 64, "one": 1}
    checks = validate.conformance(graph, SGD, "width", ratios=(1, 2, 4, 8), base=base, gradient_scale="init",
                                  batch=2, seq=8, seeds=COPY_SEEDS)
    grads = [c for c in checks if c.name == "E" and c.quantity in ("grad", "param")]
    assert grads and validate.off(grads, MLP_SIZES) == []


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
