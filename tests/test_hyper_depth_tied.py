"""A depth-tied `hyper_residual` stream whose writes have no Jacobian through the stream (gates and branch read the
embedding): the L writes are one vector and sum like L, which only the forward depth bound sees
(claims.HYPER_DEPTH_SUM_COHERENT); the orthogonal bound (claims.HYPER_DEPTH_BOUND) accepted L^-1/2."""
import pytest

from tensor_engine import ADAM, MUON, SGD, Assumptions, Graph, Mono, copies, derive_for, provenance, roles
from tensor_engine.assumptions import GradientScale, ORTHOGONAL_BLOCK_DEVIATIONS
from tensor_engine.exponents import ONE
from tensor_engine.primitives.hyper_residual import conformance_graph, identity
from tensor_engine.solve import DerivationError


def input_written_graph(scale, tied, eps=0.0):
    g = Graph()
    vocab, d, n, d_ff = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("d_ff", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    X = g.stream(g.expand(x, (n, d), "copies", new=(0,)), "stream", depth=Mono.of(depth=1))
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


def test_random_mixing_bias_keeps_the_near_identity_refusal():
    """A sum of centered draws need not have a single flip witness. Charging L instead hides the failed budget."""
    g = conformance_graph(near_identity=True, streams=4, random_biases=True)
    d = derive_for(g, ADAM, Assumptions(gradient_scale=GradientScale.INIT))
    assert d.params["S_res"].sigma == Mono.of(depth="-1/2")
    refusal, = [i for i in d.issues if "refuted premise: near-identity mixing" in str(i)]
    assert "S_res" in refusal.params and "not O(1)" in str(refusal)


def test_second_use_of_mixing_keeps_the_stated_orthogonality():
    """The second state already sees D: the assumption is not a conditional-centering proof for D times state."""
    g = conformance_graph(near_identity=True, streams=4, reuse_mixing=True)
    d = derive_for(g, ADAM, Assumptions(gradient_scale=GradientScale.INIT))
    assert ORTHOGONAL_BLOCK_DEVIATIONS in d.stated
    assert d.grad["W_head_pre"] == Mono.of(depth="-1/2", width="-3/2")


@pytest.mark.parametrize("branch", ["same", "tanh", "relu", "input"])
def test_block_product_needs_one_local_flip_on_exactly_one_side(branch):
    """u ⊗ u and u ⊗ tanh(u) are even, u ⊗ relu(u) mixed. Only u ⊗ x has the local flip of W."""
    g = Graph()
    n = g.dim("n", base_size=3)
    x = g.input("x", n, encoding="dense")
    depth = Mono.of(depth=1)
    stream = g.stream(g.expand(x, (n, n), "copies", new=(0,)), "s", depth=depth)
    matrix = g.offset(g.linear(x, (n, n), "D"), "M", table="eye", table_value=identity(n))
    u = g.linear(x, n, "W")
    b = x if branch == "input" else u if branch == "same" else g.act(u, branch)
    op = g.hyper_residual(stream, matrix, u, b, "out").producer

    def kept(a=Assumptions()):
        return copies.kept_over_depth(g, op, "n", [ONE, -depth], [], a)[0]

    gain = Mono.of(depth="1/2") if branch == "input" else depth
    assert kept() == [gain, gain - depth]
    if branch == "input":
        assert kept(Assumptions(depth_tied=("out",))) == [depth, ONE]
        with provenance.memoized({"W": "zero"}):
            assert kept() == [depth, ONE]


def test_cached_opposite_reply_cannot_supply_a_flip_without_the_core(monkeypatch):
    from tensor_engine import core
    a, b = provenance.Parity.of({"u": -1}), provenance.Parity()
    assert provenance.opposite_in(a, b, {"u"})
    monkeypatch.setattr(core, "_LIB", None)
    assert not provenance.opposite_in(a, b, {"u"})
