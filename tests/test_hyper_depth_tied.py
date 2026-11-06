"""A depth-tied `hyper_residual` stream whose writes have no Jacobian through the stream (gates and branch read the
embedding): the L writes are one vector and sum like L, which only the forward depth bound sees
(claims.HYPER_DEPTH_SUM_COHERENT); the orthogonal bound (claims.HYPER_DEPTH_BOUND) accepted L^-1/2."""
import numpy as np
import pytest

from tensor_engine import ADAM, MUON, SGD, Graph, Mono, derive_for, parameterize, roles
from tensor_engine.assumptions import Coherence
from tensor_engine.rules import aligned_gain
from tensor_engine.solve import DerivationError
from tests.slope_null import SETS, approaches

DEPTHS = (2, 4, 8, 16, 32)
BASE = {"vocab": 32, "d": 32, "n": 3, "d_ff": 64}


def input_written_graph(scale, tied, eps=0.0):
    g = Graph()
    vocab, d, n, d_ff = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("d_ff", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    X = g.stream(g.expand(x, (n, d), "copies"), "stream", depth=Mono.of(depth=1))
    C = g.act(g.bias(g.linear(x, (n,), "W_post"), "S_post", zero_init=True), "sigmoid", name="C")
    B = g.sinkhorn(g.bias(g.linear(x, (n, n), "W_res"), "S_res", zero_init=True), n, n, "B", eps=eps)
    branch = g.linear(g.act(g.linear(x, d_ff, "W_up"), "relu", name="act"), d, "W_down")
    X = g.hyper_residual(X, B, C, branch, "res", scale=scale)
    head = g.bias(g.linear(g.norm(X, "xf", gain=False), (n,), "W_head_pre"), "S_head_pre", zero_init=True)
    pre = g.act(head, "sigmoid", name="head_pre")
    g.loss(g.linear(g.norm(g.mix(pre, X, n, "collapse"), "ln_f"), vocab, "head"))
    if tied:
        g.tie_depth(*{op.param.name for op in roles.blocks(g)["stream"].ops if op.param is not None})
    return g


@pytest.mark.parametrize("opt", [ADAM, MUON, SGD])
@pytest.mark.parametrize("eps", [0.0, 1e-6])
def test_tied_input_written_stack_has_no_derivation_at_inverse_sqrt_depth(opt, eps):
    """With a depth-independent init the tied stack at L^-1/2 is rejected by the coherent bound (exact and executed
    Sinkhorn column sums)."""
    with pytest.raises(DerivationError, match="writes of res summed over depth"):
        derive_for(input_written_graph(Mono.of(depth="-1/2"), True, eps), opt, init_independent_of=("depth",))


def test_tied_input_written_stack_derives_at_inverse_depth_untied_at_either():
    half, one = Mono.of(depth="-1/2"), Mono.of(depth=-1)
    tied = derive_for(input_written_graph(one, True), ADAM, init_independent_of=("depth",))
    assert tied.assumptions.depth_tied == ("res",)
    for scale in (half, one):
        d = derive_for(input_written_graph(scale, False), ADAM, init_independent_of=("depth",))
        assert d.assumptions.depth_tied == ()


def _write_sum(alpha, tied, first_seed, seeds=3):
    import torch

    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import _inputs, _ratios
    scale = Mono.of(depth=alpha)
    d = derive_for(input_written_graph(scale, False), ADAM, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    graph = input_written_graph(scale, tied)
    out = []
    for depth in DEPTHS:
        acc = []
        for seed in range(first_seed, first_seed + seeds):
            torch.manual_seed(seed)
            shape = Shape(BASE, _ratios("depth", depth / DEPTHS[0]), {"stream": DEPTHS[0]})
            model = GraphModel(graph, d, rules, shape)
            with torch.no_grad():
                _, rec = model(None, record=True, inputs=_inputs(graph, shape, 2, 8))
            start = rec["copies"][0]
            acc.append(((rec["res"][-1] - start).pow(2).mean().sqrt() / start.pow(2).mean().sqrt()).item())
        out.append(float(np.mean(acc)))
    return out


def _derived_sum_exponent(alpha, tied):
    """The depth exponent of the writes' sum relative to the start: the write's scale plus the sum's gain, coherent when
    the engine reads the blocks' writes as one vector (`roles.depth_tied_residuals`), random otherwise."""
    graph = input_written_graph(Mono.of(depth=alpha), tied)
    how = Coherence.ALIGNED if "res" in roles.depth_tied_residuals(graph) else Coherence.INDEPENDENT
    return float(Mono.of(depth=alpha).get("depth") + aligned_gain(Mono.of(depth=1), how).get("depth"))


@pytest.mark.slow
@pytest.mark.parametrize("alpha", ["-1", "-1/2"])
@pytest.mark.parametrize("tied", [False, True])
def test_measured_sum_of_input_written_hyper_blocks_is_coherent_when_tied(alpha, tied):
    """Executor at init (depths 2 .. 32, SETS independent seed sets of 3 seeds; both graphs run the untied graph's
    parameterization): the log-log slope of RMS(final stream - start) / RMS(start) approaches the derived sum exponent
    (tied: coherent, untied: random) as the depth grows, its distance falling at every window, and rejects the other
    reading with power."""
    curves = [_write_sum(alpha, tied, 3 * k) for k in range(SETS)]
    derived, other = _derived_sum_exponent(alpha, tied), _derived_sum_exponent(alpha, not tied)
    approaches(curves, DEPTHS, derived, other)
