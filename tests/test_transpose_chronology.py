"""The per-use chronology guard (`chronology`, P51 Theorem 1A, claims.TRANSPOSE_EVENT_PROGRAM): which sources it
certifies, hypothesis by hypothesis, and at which uses the init reading of `random backward independence` is
discharged (read per vector, no uncertified sum after it; P51 4.5, claims.TRANSPOSE_SUM_PROGRAM, certifies the sites).
Each graph that passes has a twin just outside one hypothesis that keeps the statement. Executed checks run the shipped
ops (float64; the guard's own graphs through `GraphModel`, a few single-op programs on `torch_ops`): a certified
program's backward ratio (or site sum) in the limit band and the theorem's, and programs outside the guard whose ratio
leaves them (the tied embedding / unembedding control is `test_backward_chronology`'s). Token inputs are dense one-hot
data unless a test is about a lookup, whose columns sum their positions' gradients (break-it round 2). A trainable
parameter's gradient re-sums the transposed vectors below it over the step's examples (break-it round 3), so a use is
discharged only with every parameter upstream frozen: each hypothesis is checked on such a twin.
"""
from __future__ import annotations

import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import Assumptions, Graph, Mono, chronology, derive_for, provenance, torch_ops
from tensor_engine.assumptions import (RANDOM_BACKWARD_INDEPENDENCE, TRAINED_RANDOM_BACKWARD_INDEPENDENCE,
                                       TRANSPOSE_PROGRAM_BRIDGE)
from tensor_engine.calculus import SGD
from tensor_engine.claims import TRANSPOSE_EVENT_PROGRAM, TRANSPOSE_SUM_PROGRAM
from tensor_engine.init_law import InitLaw, stated
from tensor_engine.model_zoo import models as M
from tensor_engine.norm_ball import NormBall
from tensor_engine.parameterization import parameterize
from tensor_engine.roles import blocks
from tensor_engine.primitives import of
from tensor_engine.torch_model import GraphModel, Shape, loss_fn

INIT = Assumptions(gradient_scale="init")
SEEDS = 8
SIGMAS = 4                  # two-sided ~6e-5 per check for a ratio of seed means (`test_backward_chronology`)
DELTA = 0.05                # the theorem's failure probability at the executed positive check
HALF = Mono.of(width=Fraction(1, 2))
TRAINED_MLP = {"W_in", "b_in", "W_h1", "b_h1"}      # upstream of W_h1^T g and of the fixed-fan-out W_out^T g


def _chronology(graph: Graph) -> chronology.Chronology:
    """The guard's output on the graph `derive_for` derives at init gradients."""
    d = derive_for(graph, SGD, INIT)
    reads = provenance.backward_reads(d.graph, d.assumptions, d.scales)
    return chronology.analyse(d.graph, {op.output.name: frozenset(f) for op, f in reads.items()})


def _certified(graph: Graph) -> dict[str, bool]:
    """The guard's certified sources -> orientation."""
    return dict(_chronology(graph).flipped)


def _discharged(graph: Graph) -> set[str]:
    """The uses (by output) at whose backward the guard discharges the init reading."""
    d = derive_for(graph, SGD, INIT)
    chron = _chronology(graph)
    return {op.output.name for op in d.graph.ops if op.param is not None and of(op).matrix_use(op) is not None
            and chronology.ordered(chron, op)}


def _carriers(graph: Graph, assumptions: Assumptions = INIT, stated=RANDOM_BACKWARD_INDEPENDENCE) -> set[str]:
    return {name for name, found in derive_for(graph, SGD, assumptions).param_stated.items() if stated in found}


def _frozen(graph: Graph, *names: str) -> Graph:
    """``graph`` with parameters ``names`` frozen (still fresh draws, no gradient of their own)."""
    graph.freeze(*names)
    return graph


def _untrained(graph: Graph) -> set[str]:
    """The matrix uses (by output) with no trainable parameter upstream of their input (`Graph.upstream_ops`)."""
    return {op.output.name for op in graph.ops if op.param is not None and of(op).matrix_use(op) is not None
            and not any(up.param is not None and up.param.trainable for up in Graph.upstream_ops(op.inputs[:1]))}


def _chain(width_out: int = 1, uses: Mono | None = None, zero_init: bool = False, seq: Mono = Mono()) -> Graph:
    """tok -> E -> W -> tanh -> loss: W^T g is read on E's gradient. ``width_out``: W's fan-out exponent (fan-in n),
    ``uses``: W's vectors per position, ``seq``: the sequence's positions."""
    g = Graph(seq=seq)
    vocab, n, m = g.dim("vocab"), g.dim("n", width=1), g.dim("m", width=width_out)
    x = g.linear(g.input("tok", vocab, encoding="dense"), n, "E")
    g.loss(g.act(g.linear(x, m, "W", uses=uses, zero_init=zero_init), "tanh"))
    return g


# ----- (b) chronology over the complete init forward + loss + reverse pass ------------------------------------------

def test_ordinary_untied_networks_are_certified_and_discharge_the_init_reading():
    """Every matrix of an MLP and of an unrolled untied transformer is used forward, then transposed in the reverse
    pass: all certified (a fixed-fan-in input map in its transposed orientation). The MLP's biases sum each W^T g over
    the step's examples (break-it round 2): the init reading stays stated upstream of every hidden backward. The
    transformer's residual stream sums each block's norm Jacobian on W^T g with the skip gradient (no term of the sum
    lemma, P51 4.5): every use's vector reaches an uncertified sum, none is discharged."""
    for graph in (M.mlp(), M.transformer()):
        matrices = {name for name, p in graph.params.items() if p.is_matrix}
        assert _certified(graph).keys() == matrices
    assert _discharged(M.mlp()) == set()
    assert _carriers(M.mlp()) == TRAINED_MLP
    assert _carriers(M.mlp(), stated=TRANSPOSE_PROGRAM_BRIDGE) == set()
    assert _carriers(M.transformer(), stated=TRANSPOSE_PROGRAM_BRIDGE) == set()
    assert _discharged(M.transformer()) == set()
    assert _carriers(M.mlp(), Assumptions(), TRAINED_RANDOM_BACKWARD_INDEPENDENCE) == TRAINED_MLP
    assert _certified(M.mlp()) == {"W_in": True, "W_h1": False, "W_out": False}


def _tied() -> Graph:
    g = Graph()
    vocab, n = g.dim("vocab", width=1), g.dim("n", width=1)
    x = g.linear(g.input("tok", vocab, encoding="dense"), n, "E")
    g.loss(g.linear(x, vocab, "U", shared="E", parameter_transpose=True))
    return g


def test_tied_embedding_and_unembedding_is_not_certified():
    """Chronology T e, T^T h, then the reverse pass's T g: a forward-type use after a transposed-type one in either
    orientation (P51 6.1; executed: `test_backward_chronology`)."""
    assert "E" not in _certified(_tied())
    assert _carriers(_tied()) == {"E"}


def _reuse(detach: bool = False) -> Graph:
    """E -> x, h = W x read out, and W^T y on y = tanh(h) (``detach``: y cut from the gradient)."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    h = g.linear(g.linear(g.input("tok", vocab, encoding="dense"), n, "E"), n, "W")
    y = g.act(h, "tanh", "y")
    g.loss(y)
    g.loss(g.linear(g.stop_gradient(y, "y_cut") if detach else y, n, "Wt", shared="W", parameter_transpose=True))
    return g


def test_a_transposed_forward_reuse_is_not_certified_unless_its_gradient_is_cut():
    """W x, then W^T y forward: the reverse pass applies W again (W g, the backward of W^T y) after W^T y. Detaching y
    removes that reverse use: W x precedes W^T y and the reverse W^T g, so W is certified and, E frozen, the reading
    at W x is discharged; a trainable E keeps it (its gradient re-sums W^T g over the step's examples)."""
    assert "W" not in _certified(_reuse())
    assert _discharged(_frozen(_reuse(), "E")) == set()
    assert _certified(_reuse(detach=True))["W"] is False
    assert _discharged(_frozen(_reuse(detach=True), "E")) == {"W"}
    assert "E" in _carriers(_reuse(detach=True)), "a trainable parameter upstream"
    assert "E" in _carriers(_reuse(detach=True), Assumptions(), TRAINED_RANDOM_BACKWARD_INDEPENDENCE)


def test_a_detach_elsewhere_does_not_certify():
    """A stop_gradient that cuts no offending reverse use (on the readout's own branch) leaves the reuse failing."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    h = g.linear(g.linear(g.input("tok", vocab, encoding="dense"), n, "E"), n, "W")
    y = g.act(h, "tanh", "y")
    g.loss(g.stop_gradient(g.act(y, "relu", "side"), "side_cut"))
    g.loss(y)
    g.loss(g.linear(y, n, "Wt", shared="W", parameter_transpose=True))
    assert "W" not in _certified(g)
    assert "E" in _carriers(g)


def _crossed(cycle: bool) -> Graph:
    """A ya -> z and B yb, then A^T x and B^T z (ya, yb data). With ``cycle`` x reads B's output and z A's, so A's
    transposed use must follow B's forward one and B's A's: each source alone can be ordered, both at once cannot.
    Without it x reads a third matrix V's and B's output is read out on its own."""
    g = Graph()
    n = g.dim("n", width=1)
    ya, yb = g.input("ya", n, encoding="dense"), g.input("yb", n, encoding="dense")
    z = g.act(g.linear(ya, n, "A"), "tanh", "z")
    b = g.act(g.linear(yb, n, "B"), "tanh", "b")
    x = b if cycle else g.act(g.linear(yb, n, "V"), "tanh", "x")
    if not cycle:
        g.loss(b)
    g.loss(g.linear(x, n, "At", shared="A", parameter_transpose=True))
    g.loss(g.linear(z, n, "Bt", shared="B", parameter_transpose=True))
    return g


def test_a_cycle_through_two_shared_matrices_is_caught():
    """A and B, each orderable alone (forward-type: its transposed use, before its stored one), close a cycle
    together: neither is certified, and the readings at A^T x's and B^T z's backward stay stated on B and A. Without
    the cycle both are certified in that orientation and, A and V frozen, both transposed uses are discharged;
    trainable, A and V re-sum the transposed vectors below them over the step's examples and keep the reading."""
    certified = _certified(_crossed(cycle=False))
    assert certified["A"] is True and certified["B"] is True
    assert _discharged(_frozen(_crossed(cycle=False), "A", "V")) == {"At", "Bt", "V"}
    assert _carriers(_crossed(cycle=False)) == {"A", "V"}, "a trainable parameter upstream"
    assert not {"A", "B"} & _certified(_crossed(cycle=True)).keys()
    assert _discharged(_frozen(_crossed(cycle=True), "A", "B")) == set()
    assert _carriers(_crossed(cycle=True)) == {"A", "B"}


def _block(depth: Mono, tied: bool, transposed: bool = False) -> Graph:
    """tok -> embed -> a residual stream of ``depth`` blocks writing tanh(W h) (``transposed``: then W^T of it) ->
    zero-init readout. ``tied``: one W at every layer (a recurrence)."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    h = g.stream(g.linear(g.input("tok", vocab, encoding="dense"), n, "embed"), "stream", depth=depth)
    branch = g.act(g.linear(h, n, "W"), "tanh", "a")
    if transposed:
        branch = g.linear(branch, n, "Wt", shared="W", parameter_transpose=True)
    h = g.residual(h, branch, "res")
    g.loss(g.linear(h, vocab, "R", zero_init=True))
    if tied:
        g.tie_depth("W")
    return g


def test_depth_tied_weights_count_their_layers_and_order_across_them():
    """A depth-tied W is used at every layer: its caps are times L. At L = n^1/2 it is certified; at L = n its cap
    reaches its fan-in (a layer-local W, one source per layer, still passes there); on an own depth axis no fan grows
    with L. A depth-tied W used forward then transposed inside the block fails through the stream's loop (layer 2's
    W x after layer 1's W^T)."""
    half, full, own = Mono.of(width=Fraction(1, 2)), Mono.of(width=1), Mono.of(depth=1)
    assert _certified(_block(half, tied=True))["W"] is False
    assert "embed" in _carriers(_block(half, tied=True))
    assert "W" not in _certified(_block(full, tied=True))
    assert "embed" in _carriers(_block(full, tied=True))
    assert _certified(_block(full, tied=False))["W"] is False
    assert "W" not in _certified(_block(own, tied=False))
    assert "W" not in _certified(_block(half, tied=True, transposed=True))


# ----- (a) source identity, counted access and the init law ----------------------------------------------------------

def test_packed_rows_read_by_one_use_are_one_source():
    """A fused projection to 3 n rows sliced into three parts is one source used once forward and once transposed
    (discharged with E frozen)."""
    g = Graph()
    vocab, n, packed = g.dim("vocab"), g.dim("n", width=1), g.dim("packed", width=1, base_size=3)
    y = g.linear(g.linear(g.input("tok", vocab, encoding="dense"), n, "E"), packed, "W")
    parts = [g.slice(y, (n,), f"part{i}", {0: (Fraction(i, 3), Fraction(i + 1, 3))}) for i in range(3)]
    g.loss(g.act(g.add(g.add(parts[0], parts[1]), parts[2]), "tanh"))
    assert _certified(g)["W"] is False
    assert _discharged(_frozen(g, "E")) == {"W"}


def _columns(ball: bool) -> Graph:
    """W read as a lookup table (its columns at token ids) and as a dense map W z, z from V: W z's backward is read on
    V's gradient. ``ball``: the lookup renormalises W's columns, a read of their norms."""
    g = Graph()
    v, n, d_in = g.dim("v", width=1), g.dim("n", width=1), g.dim("in")
    looked = g.linear(g.input("tok", v), n, "W")
    if ball:
        g.limit_columns(looked, NormBall(1.0))
    z = g.act(g.linear(g.input("x", d_in, encoding="dense"), v, "V"), "tanh", "z")
    g.loss(g.act(g.add(looked, g.linear(z, n, "Wz", shared="W")), "tanh"))
    return g


def test_a_weight_read_by_a_non_matrix_access_is_not_certified():
    """With V frozen, W z's reading is discharged unless the lookup reads W's column norms."""
    assert _certified(_columns(ball=False))["W"] is False
    assert "Wz" in _discharged(_frozen(_columns(ball=False), "V"))
    assert "W" not in _certified(_columns(ball=True))
    assert _discharged(_frozen(_columns(ball=True), "V")) == set()


def test_only_a_gaussian_draw_is_a_source():
    """A pretrained W (its value carries training) and a kept traced init are no Gaussian draws: nothing is
    discharged, E frozen; a zero-init W is no source and reads no random backward; a fresh frozen W is still a draw."""
    pretrained = _chain()
    pretrained.freeze("W", pretrained=True)
    assert "W" not in _certified(pretrained)
    assert _discharged(_frozen(pretrained, "E")) == set()
    kept = Graph()
    kept.init_laws["W"] = "rescaled"
    vocab, n = kept.dim("vocab"), kept.dim("n", width=1)
    kept.loss(kept.act(kept.linear(kept.linear(kept.input("tok", vocab, encoding="dense"), n, "E"), n, "W"), "tanh"))
    assert "W" not in _certified(kept)
    assert _discharged(_frozen(kept, "E")) == set()
    assert "W" not in _certified(_chain(zero_init=True))
    assert _certified(_frozen(_chain(), "W"))["W"] is False
    assert _discharged(_frozen(_chain(), "E", "W")) == {"W"}


def test_a_non_gaussian_init_law_states_what_the_guard_discharges():
    """The derivation reads its draws as Gaussian; a uniform or orthogonal law is chosen at execution, where its own
    statement (`init_law.stated`, returned by `codegen` and `Traced.init_`) names the init reading the guard
    discharged, on a graph whose sources it certifies."""
    graph = _frozen(_chain(), "E")
    assert _certified(graph) and _discharged(graph) == {"W"}
    assert stated(InitLaw.GAUSSIAN, graph) == ()
    for law in (InitLaw.UNIFORM, InitLaw.ORTHOGONAL):
        (law_stated,) = stated(law, graph)
        assert RANDOM_BACKWARD_INDEPENDENCE.name in law_stated.statement


# ----- (c), (d) the caps and the ray condition -------------------------------------------------------------------------

@pytest.mark.parametrize("width_out, certified", [(1, True), (0, True), (2, False)])
def test_a_fan_ratio_growing_with_width_is_not_certified(width_out, certified):
    """rho = fan-out / fan-in must not grow: a fixed or proportional fan-out passes, n^2 rows over n columns does not
    (and the other orientation has W^T g before W x). E frozen, the certified use is discharged."""
    assert ("W" in _certified(_chain(width_out))) is certified
    assert _discharged(_frozen(_chain(width_out), "E")) == ({"W"} if certified else set())


@pytest.mark.parametrize("uses, certified", [(Mono.of(width=Fraction(1, 2)), True), (Mono.of(width=1), False)])
def test_a_use_count_growing_as_fast_as_the_fan_in_is_not_certified(uses, certified):
    assert ("W" in _certified(_chain(uses=uses))) is certified
    assert _discharged(_frozen(_chain(uses=uses), "E")) == ({"W"} if certified else set())


@pytest.mark.parametrize("seq, certified", [(Mono.of(width=Fraction(1, 2)), True), (Mono.of(width=1), False)])
def test_a_sequence_as_long_as_the_fan_in_is_not_certified(seq, certified):
    """A use applies its matrix at every position: the sequence bounds its vectors from above where the declared use
    count does not grow."""
    assert ("W" in _certified(_chain(seq=seq))) is certified
    assert _discharged(_frozen(_chain(seq=seq), "E")) == ({"W"} if certified else set())


@pytest.mark.parametrize("rate, certified", [(Fraction(2, 5), True), (Fraction(3, 5), False)])
def test_a_use_counts_its_uses_at_every_position(rate, certified):
    """Vectors per use are uses x positions: n^rate uses at each of n^rate positions pass on fan-in n only while
    2 rate < 1."""
    scale = Mono.of(width=rate)
    assert ("W" in _certified(_chain(uses=scale, seq=scale))) is certified
    assert _discharged(_frozen(_chain(uses=scale, seq=scale), "E")) == ({"W"} if certified else set())


def test_a_graph_without_a_scaling_axis_certifies_nothing():
    """The theorem is asymptotic in the fan-in: with no axis nothing grows and no source is certified (nor is the
    reading, gated on a growing fan-out, made)."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n")
    g.loss(g.act(g.linear(g.linear(g.input("tok", vocab, encoding="dense"), n, "E"), n, "W"), "tanh"))
    assert not g.scaling_axes
    assert _certified(g) == {}


def test_one_large_count_drops_every_source_it_outgrows():
    """u is a max over the certified sources: a second source with fan-in n^1/2 is dropped once W's count reaches it,
    while W itself, at fan-in n, stays."""
    g = Graph()
    vocab, n, small = g.dim("vocab"), g.dim("n", width=1), g.dim("small", width=Fraction(1, 2))
    x = g.act(g.linear(g.linear(g.input("tok", vocab, encoding="dense"), small, "E"), small, "S"), "tanh")
    g.loss(g.act(g.linear(g.linear(x, n, "P"), n, "W", uses=Mono.of(width=Fraction(3, 4))), "tanh"))
    certified = _certified(g)
    assert "W" in certified and "S" not in certified


# ----- read per vector: no window fold at the use, no growing copy sum after it ----------------------------------------

def _copies_contracted() -> Graph:
    """x -> V (fixed slot) -> expand into ~n heads -> W_c contracting the heads x slot copies -> loss: expand's backward
    sums the copies' slices of W_c^T g, whose Z-dot parts (proportional to the copied v) add coherently."""
    g = Graph()
    d_in, slot, heads, n = g.dim("in"), g.dim("slot"), g.dim("heads", width=1), g.dim("hidden", width=1)
    v = g.linear(g.input("x", d_in), slot, "V")
    g.loss(g.linear(g.expand(v, (heads, slot), "v_rep", new=(0,)), n, "W_c"))
    return g


def _copies_shared(rate: Fraction) -> Graph:
    """tok -> E -> expand into n^rate copies -> W applied to each copy -> loss: expand sums W^T g_h over the copies."""
    g = Graph()
    vocab, n, r = g.dim("vocab"), g.dim("n", width=1), g.dim("r", base_size=2, width=rate)
    x = g.linear(g.input("tok", vocab, encoding="dense"), n, "E")
    g.loss(g.linear(g.expand(x, (r, n), "x_rep", new=(0,)), n, "W", over=(n,)))
    return g


def test_a_growing_copy_sum_after_the_use_keeps_the_statement():
    """W_c and W are certified sources, read per vector, but their transposed vectors (or slices of one) are summed
    over copies by expand's backward: nothing is discharged with V, E frozen, for a fixed number of copies too (a
    constant bounds the sum from above, nothing from below)."""
    assert _certified(_copies_contracted()) == {"W_c": False}
    assert _discharged(_frozen(_copies_contracted(), "V")) == set()
    assert _carriers(_copies_contracted()) == {"V"}
    assert _certified(_copies_shared(Fraction(1, 2))) == {"E": True, "W": False}
    for rate in (Fraction(1, 2), Fraction(0)):
        assert _discharged(_frozen(_copies_shared(rate), "E")) == set()


def _experts(batched: bool, rate: int) -> Graph:
    """tok -> E -> G = 4 n^rate experts W_g x, as one broadcast use (the stacked G n x n matrix) or batched on
    expand(x)."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    experts = g.dim("experts", base_size=4, width=rate)
    x = g.linear(g.input("tok", vocab, encoding="dense"), n, "E")
    if batched:
        x = g.expand(x, (experts, n), "x_rep", new=(0,))
    g.loss(g.grouped(x, experts, n, "W"))
    return g


@pytest.mark.parametrize("rate", [1, 0])
def test_a_grouped_use_broadcast_or_batched_on_copies(rate):
    """`Grouped.matrix_use`: a broadcast use applies the stacked members (rows G n), a batched one each member. With
    a growing group the stacked rho grows (broadcast refused) and expand sums a growing number of members' W_g^T g_g
    (batched: certified per member, not discharged). With a fixed group the stacked use is the theorem's object
    (band [1, 1 + G]: discharged, E frozen); the batched spelling still sums copies (conservative)."""
    assert ("W" in _certified(_experts(False, rate))) is (rate == 0)
    assert _certified(_experts(True, rate))["W"] is False
    assert _discharged(_frozen(_experts(False, rate), "E")) == (set() if rate else {"W"})
    assert _discharged(_frozen(_experts(True, rate), "E")) == set()
    assert _carriers(_experts(False, rate)) == {"E"}, "a trainable parameter upstream"


@pytest.mark.parametrize("base, grouped", [(1, False), (3, False), (3, True)])
def test_a_convolution_folds_its_windows_and_keeps_the_statement(base, grouped):
    """A convolution's backward (grouped or not) sums the transposed vectors of the windows that overlap each input
    position (col2im), not one W^T g: its source is certified, the reading at it is not discharged (a one-wide kernel
    too: its position map is not position-wise)."""
    g = Graph()
    vocab, n, kernel = g.dim("vocab"), g.dim("n", width=1), g.dim("kernel", base_size=base)
    groups = g.dim("groups", base_size=2)
    x = g.linear(g.input("tok", vocab, encoding="dense"), (groups, n) if grouped else n, "E")
    y = g.grouped_conv(x, groups, n, n, kernel, "W") if grouped else g.conv(x, n, kernel, "W")
    g.loss(g.act(y, "tanh"))
    assert _certified(g) == {"E": True, "W": False}
    assert _discharged(_frozen(g, "E")) == set()


@pytest.mark.parametrize("seq", [Mono(), HALF])
def test_a_mix_over_positions_after_the_use_keeps_the_statement(seq):
    """A position-mixing op (here a convolution, its own use folded) between the input and W sums W's per-position
    transposed vectors in its backward, a fixed number of them too (break-it 4: a repeated gather cancels them):
    W's reading stays stated."""
    g = Graph(seq=seq)
    vocab, n, kernel = g.dim("vocab"), g.dim("n", width=1), g.dim("kernel", base_size=3)
    mixed = g.conv(g.linear(g.input("tok", vocab, encoding="dense"), n, "E"), n, kernel, "C")
    g.loss(g.act(g.linear(g.act(mixed, "tanh"), n, "W"), "tanh"))
    assert {"E", "C", "W"} <= _certified(g).keys()
    assert _discharged(_frozen(g, "E", "C")) == set()


# ----- executed through the shipped ops --------------------------------------------------------------------------------

def _positive_terms(d: int, m: int, seed: int) -> tuple[float, float]:
    """tok -> E (one-hot column) -> W (m x d, N(0, 1/d)) -> cross-entropy (`torch_model.loss_fn`): |W^T g|^2 and its
    CLT size |g|^2 at W's backward."""
    gen = torch.Generator().manual_seed(seed)
    E = torch.randn(d, 8, generator=gen, dtype=torch.float64)
    W = torch.randn(m, d, generator=gen, dtype=torch.float64) / math.sqrt(d)
    tok = torch.zeros(1, 8, dtype=torch.float64)
    tok[0, seed % 8] = 1
    x = torch_ops.linear(tok, E.requires_grad_(), 1, 1)
    x.retain_grad()
    logits = torch_ops.linear(x, W, 1, 1)
    logits.retain_grad()
    loss_fn([logits], torch.tensor([seed % m])).backward()
    return float(x.grad.pow(2).sum()), float(logits.grad.pow(2).sum())


def _ratio_of_means(pairs: list[tuple[float, float]]) -> tuple[float, float]:
    """mean(num) / mean(den) over the seeds and its delta-method standard error."""
    num, den = (sum(v) / len(pairs) for v in zip(*pairs))
    ratio = num / den
    residuals = [a - ratio * b for a, b in pairs]
    mean = sum(residuals) / len(pairs)
    return ratio, math.sqrt(sum((r - mean) ** 2 for r in residuals) / (len(pairs) - 1) / len(pairs)) / den


def _log_growth(small: tuple[float, float], large: tuple[float, float]) -> tuple[float, float]:
    """log(large / small) of two ratios of seed means (`_ratio_of_means`) and its delta-method standard error."""
    (a, a_se), (b, b_se) = small, large
    return math.log(b / a), math.hypot(a_se / a, b_se / b)


def _limit(rhos: tuple[float, ...]) -> tuple[float, float]:
    """The theorems' band as eps -> 0 (fan-in -> infinity at fixed counts): [1, 1 + rho] for one use
    (claims.TRANSPOSE_EVENT_PROGRAM), [1, 1 + R] at a site of len(rhos) terms (claims.TRANSPOSE_SUM_PROGRAM). The
    executed controls run at CPU widths, where the theorems are silent (eps > 1): they compare against this limit with a
    seed-SE margin."""
    if len(rhos) == 1:
        return TRANSPOSE_EVENT_PROGRAM.evaluate(rho=rhos[0], counts=(1,), sources=1, delta=DELTA, d=10 ** 30)
    return TRANSPOSE_SUM_PROGRAM.evaluate(rhos=rhos, counts=(1,) * len(rhos), cap=1, sources=len(rhos), delta=DELTA,
                                          d=10 ** 30)


def _model(graph: Graph, sizes: dict, ratio: int, seed: int) -> GraphModel:
    """``graph`` as `GraphModel` executes it (float64) at the engine's SGD init, width ``ratio``."""
    d = derive_for(graph, SGD, INIT)
    torch.manual_seed(seed)
    return GraphModel(graph, d, parameterize(d, SGD), Shape(sizes, {"width": ratio}, {})).double()


def _hot(tokens: list[int]) -> dict[str, torch.Tensor]:
    """The dense input ``tok``: one-hot rows of 8 at ``tokens`` (one position each), batch 1."""
    return {"tok": torch.nn.functional.one_hot(torch.tensor([tokens]), 8).double()}


def _clt(model: GraphModel, graph: Graph, record: dict, name: str) -> float:
    """The CLT size of use ``name``'s transposed vector: s^2 fan-in |delta|^2 (s^2: its entries' mean square)."""
    W = model.used_parameter(next(op for op in graph.ops if op.output.name == name), 0).detach()
    return W.pow(2).mean().item() * W.shape[-1] * record[name][0].grad.pow(2).sum().item()


def test_a_certified_program_lies_in_the_limit_band_and_the_theorems():
    """The executed program of a certified graph (E frozen) at d = 2^14, m = 256, with rho, the sources and their use
    counts read from the guard: the ratio of seed means lies in the limit band [1, 1 + rho] (P39) up to SIGMAS
    standard errors, and each seed's ratio in the theorem's band at delta (one vector per use)."""
    d, m = 2 ** 14, 256
    g = Graph()
    vocab, n, out = g.dim("vocab", base_size=8), g.dim("n", width=1, base_size=d), g.dim("out", base_size=m)
    g.loss(g.linear(g.linear(g.input("tok", vocab, encoding="dense"), n, "E"), out, "W"))
    g.freeze("E")
    chron = _chronology(g)
    assert chron.flipped == {"E": True, "W": False} and _discharged(g) == {"W"}
    stored = g.params["W"]
    rows, cols = (math.prod(dim.base_size for dim in dims) for dims in (stored.out_dims, stored.in_dims))
    rows, cols = (cols, rows) if chron.flipped["W"] else (rows, cols)
    band = chron.band(rows / cols, 1, DELTA, cols)
    pairs = [_positive_terms(d, m, seed) for seed in range(SEEDS)]
    for seed, (num, den) in enumerate(pairs):
        assert band[0] <= num / den <= band[1], seed
    ratio, se = _ratio_of_means(pairs)
    lower, upper = _limit((rows / cols,))
    assert lower - SIGMAS * se <= ratio <= upper + SIGMAS * se, (ratio, se)


def _expert_terms(batched: bool, ratio: int, seed: int) -> tuple[float, float]:
    """`_experts` executed by `GraphModel` at n = 16 ratio, G = 2 ratio, quadratic loss: E's output gradient (expand's
    or the broadcast backward's sum of the members' W_g^T g_g) and its CLT size sum_g s^2 fan-in |g_g|^2."""
    g = _experts(batched, 1)
    model = _model(g, {"vocab": 8, "n": 16, "experts": 2}, ratio, seed)
    (y,), record = model.forward(None, record=True, retain_grad=True, inputs=_hot([seed % 8]))
    y.pow(2).sum().div(2).backward()
    return record["E"][0].grad.pow(2).sum().item(), _clt(model, g, record, "W")


def test_a_growing_copy_sum_leaves_every_band_executed():
    """Negative control (`_experts`, G growing with n): both spellings execute the same program, whose input gradient
    over its CLT size grows with G (about G + 1), past the per-vector band's limit 1 + rho (square members); the guard
    keeps the init reading stated on E in both."""
    by_width = []
    for ratio in (2, 8):
        found = [_ratio_of_means([_expert_terms(batched, ratio, seed) for seed in range(SEEDS)])
                 for batched in (False, True)]
        assert found[0] == pytest.approx(found[1], rel=1e-12)
        by_width.append(found[1])
    (small, small_se), (large, large_se) = by_width
    assert small - SIGMAS * small_se > _limit((1.0,))[1], (small, small_se)
    assert large - small > SIGMAS * math.hypot(small_se, large_se), (small, large)
    assert _carriers(_experts(False, 1)) == _carriers(_experts(True, 1)) == {"E"}


def _transposed_forward_terms(n: int, seed: int) -> tuple[float, float]:
    """P51 6.3: u = S e, v = S^T u, loss e . v - c |v|^2 / 2 at c = 1/3, so u's gradient is S (e - c v), a third use
    after S, S^T. Its |.|^2 / n and the CLT size s^2 |g|^2 (s^2 = 1/n)."""
    gen = torch.Generator().manual_seed(seed)
    S = torch.randn(n, n, generator=gen, dtype=torch.float64) / math.sqrt(n)
    e = torch.ones(1, n, dtype=torch.float64)
    u = torch_ops.linear(e, S, 1, 1).requires_grad_()
    v = torch_ops.linear(u, S, 1, 1, transpose=True)
    v.retain_grad()
    ((e * v).sum() - v.pow(2).sum() / 6).backward()
    return float(u.grad.pow(2).sum() / n), float(v.grad.pow(2).sum() / n)


def _transposed_forward_graph() -> Graph:
    g = Graph()
    n = g.dim("n", width=1)
    u = g.linear(g.input("e", n, encoding="dense"), n, "S")
    g.loss(g.linear(u, n, "St", shared="S", parameter_transpose=True))
    return g


def test_a_transposed_forward_transposed_program_leaves_the_band_and_stays_stated():
    """Out of order (S, S^T forward, then S in the reverse pass) the backward ratio falls below the ordered lower end
    1 (limit (rho + 1) / (rho^2 + 3 rho + 1) = 2/5 at rho = 1; its finite-n value is not derived, so only the ordering
    against the band's limit is checked, by SIGMAS standard errors of the ratio of seed means). The guard refuses S and
    the engine states the init reading on S's gradient."""
    for n in (256, 512):
        ratio, se = _ratio_of_means([_transposed_forward_terms(n, seed) for seed in range(SEEDS)])
        assert ratio + SIGMAS * se < _limit((1.0,))[0], (n, ratio, se)
    assert "S" not in _certified(_transposed_forward_graph())
    assert "S" in _carriers(_transposed_forward_graph())


def test_two_uses_of_a_source_on_one_tensor_keep_the_statement():
    """tok -> E -> x, W x twice (a shared use) summed into the loss: W is ordered and certified, but its two transposed
    vectors add at x's gradient (a two-copy sum, cancelled by opposite gradients), so neither use is discharged (E
    frozen)."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    x = g.linear(g.input("tok", vocab, encoding="dense"), n, "E")
    g.loss(g.add(g.act(g.linear(x, n, "W"), "tanh"), g.linear(x, n, "W2", shared="W")))
    assert _certified(g)["W"] is False
    assert _discharged(_frozen(g, "E")) == set()


def _mixed_copies(members: bool) -> Graph:
    """tok -> E -> mix into K = 2 (n/16)^1/2 weighted copies (zero-init gate weights) -> W per copy (shared, or one
    member each) -> tanh -> loss: the mix's backward sums the copies' W^T g (break-it 2)."""
    g = Graph()
    vocab, n, one = g.dim("vocab"), g.dim("n", width=1), g.dim("one", base_size=1)
    k = g.dim("k", base_size=2, width=Fraction(1, 2))
    tok = g.input("tok", vocab, encoding="dense")
    w = g.act(g.linear(tok, (one, k), "P", zero_init=True), "sigmoid", "w")
    out = g.mix(w, g.linear(tok, (one, n), "E"), one, "out")
    g.loss(g.act(g.grouped(out, k, n, "W") if members else g.linear(out, n, "W", over=(n,)), "tanh"))
    return g


@pytest.mark.parametrize("members", [False, True])
def test_weighted_copies_by_a_mix_keep_the_statement(members):
    """A mix with targets copies its values (`Mix.backward_copies`): W after it is not discharged (E frozen; the
    zero-init gate P cannot be, but it reaches W only through the mix weight w), as for the expand spelling."""
    assert _discharged(_frozen(_mixed_copies(members), "E")) == set()


def test_one_tensor_read_twice_by_an_op_keeps_the_statement():
    """concat([x, x]) then W: W's transposed vector is summed over the two copies of x."""
    g = Graph()
    vocab, n, two = g.dim("vocab"), g.dim("n", width=1), g.dim("two", base_size=2, width=1)
    x = g.linear(g.input("tok", vocab, encoding="dense"), n, "E")
    g.loss(g.act(g.linear(g.concat([x, x], (two,), "xx"), n, "W"), "tanh"))
    assert _certified(g)["W"] is False
    assert _discharged(_frozen(g, "E")) == set()


def _opposite_uses() -> Graph:
    """x = E tok, W x and W (-x) read out (break-it 3): x's gradient is W^T (g_a - g_b), the sum of two transposed
    vectors of one source on different tensors."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    x = g.linear(g.input("tok", vocab, encoding="dense"), n, "E")
    g.loss(g.linear(x, n, "W"))
    g.loss(g.linear(g.scale(x, Mono(), "y", base_factor=-1.0), n, "W2", shared="W"))
    return g


def _opposite_terms(n: int, seed: int) -> tuple[float, float]:
    """`_opposite_uses` executed (torch_ops) with cross-entropy on both readouts at one label: |grad_x|^2 and the two
    uses' CLT size s^2 n (|g_a|^2 + |g_b|^2), s^2 n = 1."""
    gen = torch.Generator().manual_seed(seed)
    W = torch.randn(n, n, generator=gen, dtype=torch.float64)
    x = torch.randn(1, n, generator=gen, dtype=torch.float64).requires_grad_()
    a = torch_ops.linear(x, W, 1, 1, 1 / math.sqrt(n))
    b = torch_ops.linear(-x, W, 1, 1, 1 / math.sqrt(n))
    a.retain_grad()
    b.retain_grad()
    label = torch.tensor([seed % n])
    (torch.nn.functional.cross_entropy(a, label) + torch.nn.functional.cross_entropy(b, label)).backward()
    return float(x.grad.pow(2).sum()), float(a.grad.pow(2).sum() + b.grad.pow(2).sum())


def test_two_transposed_vectors_of_one_source_summed_at_a_fan_in_keep_the_statement():
    """Both uses are certified and each W^T g is in its band, but their sum at x cancels: its ratio to the CLT size
    falls about as 1/n (executed), not Theta(1): below the two-term band's limit and, between n = 64 and 512, by more
    than (512 / 64)^1/2 (halfway to 1/n on the log scale), each by SIGMAS standard errors. The fan-in at x keeps the
    init reading stated (E frozen: nothing discharged)."""
    small, large = (_ratio_of_means([_opposite_terms(n, seed) for seed in range(SEEDS)]) for n in (64, 512))
    assert large[0] + SIGMAS * large[1] < _limit((1.0, 1.0))[0], large
    slope, se = _log_growth(small, large)
    assert slope + SIGMAS * se < -math.log(512 / 64) / 2, (small, large)
    assert _certified(_opposite_uses())["W"] is False
    assert _discharged(_frozen(_opposite_uses(), "E")) == set()


def _repeated_gather() -> Graph:
    """x = E tok at two positions, position 0 gathered twice, the copy at position 1 negated (RoPE at base 1, position
    scale pi), read out by W (break-it 4): the gather's backward adds W^T g_0 and W^T g_1 at x's position 0."""
    g = Graph(seq=Mono())
    vocab, n = g.dim("vocab", base_size=8), g.dim("n", width=1, base_size=16)
    xs = g.slice(g.linear(g.input("tok", vocab, encoding="dense"), n, "E"), (n,), "xs", position_index=(1, (0, 0)))
    g.loss(g.linear(g.rope(xs, "r", n, base=1.0, position_scale=math.pi), vocab, "W"))
    return g


def _gather_terms(ratio: int, seed: int) -> tuple[float, float]:
    """`_repeated_gather` through `GraphModel` at the engine's SGD init, cross-entropy at one label: |grad x_0|^2 and
    W's CLT size s^2 fan_in |g|^2."""
    g = _repeated_gather()
    model = _model(g, {"vocab": 8, "n": 16}, ratio, seed)
    (y,), rec = model.forward(None, record=True, retain_grad=True, inputs=_hot([seed % 8, (seed + 3) % 8]))
    loss_fn([y], torch.tensor([[seed % 8, seed % 8]])).backward()
    return float(rec["E"][0].grad[0, 0].pow(2).sum()), _clt(model, g, rec, "W")


def test_a_repeated_gather_upstream_keeps_the_statement():
    """A fixed position map that may repeat (here a gather of one position twice) sums the positions' W^T g: they
    cancel, the ratio to the CLT size falling with width (executed, by SIGMAS standard errors: below the two-term limit
    band and, from n = 32 to 1024, by more than 32^1/2, halfway to 1/n on the log scale): W's use, a fixed-fan-out
    readout, is not discharged (E frozen) and its init reading stays stated."""
    small, large = (_ratio_of_means([_gather_terms(ratio, seed) for seed in range(SEEDS)]) for ratio in (2, 64))
    assert large[0] + SIGMAS * large[1] < _limit((0.0, 0.0))[0], large
    slope, se = _log_growth(small, large)
    assert slope + SIGMAS * se < -math.log(64 / 2) / 2, (small, large)
    assert _certified(_repeated_gather())["W"] is False
    assert _discharged(_frozen(_repeated_gather(), "E")) == set()


def _readout() -> Graph:
    """tok -> E -> x -> W (n -> 8 vocab) -> loss: W^T g has a fixed fan-out."""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=8), g.dim("n", width=1)
    g.loss(g.linear(g.linear(g.input("tok", vocab, encoding="dense"), n, "E"), vocab, "W"))
    return g


def test_a_fixed_fan_out_readout_reads_its_backward_like_any_linear():
    """claims.LINEAR_BACKWARD_RANDOM's reading of W^T g rests on g's dependence on W0, whatever the fan-out: certified
    (rho -> 0), discharged with E frozen. CX-D (break-it round 3): a trainable dense E, read once, sums W^T d_b x_b^T
    over the step's examples; on the batch {x, -x} at one label its gradient is W^T (d_1 - d_2) x^T, a cancelling sum
    of one source's vectors (measured ~ n^-3/2 against the engine's n^-1): the init reading stays stated on E."""
    assert _certified(_readout()) == {"E": True, "W": False}
    assert _discharged(_frozen(_readout(), "E")) == {"W"}
    assert _discharged(_readout()) == set(), "a trainable parameter upstream (E re-sums W^T g over examples)"
    assert _carriers(_readout()) == {"E"}
    assert _carriers(_readout(), stated=TRANSPOSE_PROGRAM_BRIDGE) == set()
    assert _carriers(_readout(), Assumptions(), TRAINED_RANDOM_BACKWARD_INDEPENDENCE) == {"E"}


# ----- sums at a fan-in: P51 4.5 (claims.TRANSPOSE_SUM_PROGRAM) ------------------------------------------------------

def _gated() -> Graph:
    """tok -> E -> x, read by up U and gate G (silu), their product read out by D: x's gradient is U^T d_u + G^T d_g."""
    g = Graph()
    vocab, n, hidden = g.dim("vocab"), g.dim("n", width=1), g.dim("hidden", width=1)
    x = g.linear(g.input("tok", vocab, encoding="dense"), n, "E")
    gate = g.act(g.linear(x, hidden, "G"), "silu", "gate")
    g.loss(g.linear(g.mul(g.linear(x, hidden, "U"), gate), vocab, "D"))
    return g


def _readers(upstream: str | None = None, readers: int = 2) -> Graph:
    """tok -> E -> x, read by ``readers`` matrices A0, A1, ..., each read out: x's gradient is sum_j A_j^T g_j.
    ``upstream``: "conv" makes x a convolution's output (its backward folds the windows), "loss" also puts x in the
    loss (a direct gradient term)."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    x = g.linear(g.input("tok", vocab, encoding="dense"), n, "E")
    if upstream == "conv":
        x = g.conv(x, n, g.dim("kernel", base_size=3), "C")
    if upstream == "loss":
        g.loss(x)
    for j in range(readers):
        g.loss(g.act(g.linear(x, n, f"A{j}"), "tanh", f"a{j}"))
    return g


def _stack(depth: Mono, tied: bool = False, conditioned: bool = False) -> Graph:
    """tok -> embed -> a norm-free residual stream of ``depth`` blocks writing W2 tanh(W1 h) -> readout R: the stream's
    gradient sums R^T g and every layer's W1^T delta. ``tied``: one W1, W2 at every layer; ``conditioned``: each block
    also reads c = C tok, computed once before the stream (c's gradient sums every layer's Wc^T delta)."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    c = g.linear(g.input("c", vocab, encoding="dense"), n, "C") if conditioned else None
    h = g.stream(g.linear(g.input("tok", vocab, encoding="dense"), n, "embed"), "stream", depth=depth)
    a = g.linear(h, n, "W1")
    if conditioned:
        a = g.add(a, g.linear(c, n, "Wc"))
    h = g.residual(h, g.linear(g.act(a, "tanh", "a"), n, "W2"), "res")
    g.loss(g.linear(h, vocab, "R"))
    if tied:
        g.tie_depth("W1")
        g.tie_depth("W2")
    return g


def _crossing(unordered: bool) -> Graph:
    """tok -> E -> x, read by A and B; loss <B x, B w> - <A x, u> (u data). ``unordered``: w = A^T u, a transposed-type
    use of A before B's forward use B w (no program order puts every forward use of A, B before every transposed one);
    otherwise w = V u for a third source V."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    x = g.linear(g.input("tok", vocab, encoding="dense"), n, "E")
    u = g.input("u", n, encoding="dense")
    a = g.linear(x, n, "A")
    w = g.linear(u, n, "At", shared="A", parameter_transpose=True) if unordered else g.linear(u, n, "V")
    g.loss(g.mul(g.linear(x, n, "B"), g.linear(w, n, "Bw", shared="B")))
    g.loss(g.mul(a, u))
    return g


def _twice() -> Graph:
    """tok -> E -> x, read twice by W (a shared use), both read out, one negated: x's gradient is W^T (g_a + g_b)."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    x = g.linear(g.input("tok", vocab, encoding="dense"), n, "E")
    g.loss(g.linear(x, n, "W"))
    g.loss(g.scale(g.linear(x, n, "W2", shared="W"), Mono(), "nb", base_factor=-1.0))
    return g


def _exponents(d) -> tuple:
    """A derivation's tensor and parameter exponents."""
    params = {name: (p.sigma, p.mu, p.grad_out, p.activation, p.grad_init, p.eps_gradient)
              for name, p in d.params.items()}
    return d.forward, d.delta, d.grad, d.factors, params


def _sites(graph: Graph) -> frozenset[str]:
    return _chronology(graph).sites


SUMS = {"gated": (_gated, "E", ("E", "U", "G", "D"), {"U", "G", "D"}),
        "readers": (_readers, "E", ("E", "A0", "A1"), {"A0", "A1"}),
        "stack": (lambda: _stack(Mono()), "stream", ("embed", "W1", "W2", "R"), {"W1", "W2", "R"}),
        "conditioned": (lambda: _stack(Mono(), conditioned=True), "C", ("embed", "C", "W1", "Wc", "W2", "R"),
                        {"W1", "Wc", "W2", "R"}),
        "crossing_ordered": (lambda: _crossing(False), "E", ("E", "A", "B", "V"), {"A", "B", "Bw", "V"})}


@pytest.mark.parametrize("make, site, params, discharged", SUMS.values(), ids=SUMS.keys())
def test_a_certified_sum_at_a_fan_in_discharges_the_uses_below_it(make, site, params, discharged, monkeypatch):
    """Distinct certified sources, each read once per vector, globally ordered, a fixed number of terms with a common
    fan-in, nothing else summed on the way up: the fan-in is a site, and with every parameter frozen it seeds no
    uncertified sum and every use whose vector crosses only certified sums is discharged. Trainable, the parameters
    upstream re-sum those vectors over the step's examples: only the uses with none upstream are discharged (break-it
    round 3). The derivation's exponents are those with the guard off (the theorem changes statements, never
    numbers)."""
    frozen = _frozen(make(), *params)
    chron = _chronology(frozen)
    assert site in chron.sites and site not in chron.summed
    assert _discharged(frozen) == discharged
    assert site in _sites(make())
    assert _discharged(make()) == discharged & _untrained(make()), "a trainable parameter upstream"
    on = _exponents(derive_for(make(), SGD, INIT))
    monkeypatch.setattr(chronology, "ordered", lambda facts, op: False)
    assert _exponents(derive_for(make(), SGD, INIT)) == on


def test_a_discharge_needs_every_parameter_upstream_frozen():
    """`_gated` with E frozen: G and U read the frozen x, D reads U x * gate, downstream of the trainable U and G, so
    only G and U are discharged and the init reading stays on G and U (their gradients re-sum D^T g)."""
    graph = _frozen(_gated(), "E")
    assert _discharged(graph) == {"G", "U"}
    assert _carriers(graph) == {"G", "U"}


def test_a_fan_in_outside_the_sum_theorem_keeps_the_statement():
    """Just outside one hypothesis each (named in each assertion): no site where it fails, and the init reading stays
    stated upstream."""
    assert "E" not in _sites(_readers("loss")), "a term not of the form W^T delta (the loss's own gradient)"
    assert _discharged(_frozen(_readers("loss"), "E")) == set()
    transformer = M.transformer()
    assert not set(blocks(transformer)) & _sites(transformer), "a term not W^T delta (a norm's Jacobian on the stream)"
    assert _discharged(_frozen(_readers("conv"), "E", "C")) == set(), "a fold of windows upstream (it seeds a sum)"
    for graph, broken in ((_stack(HALF), "J bounded: n^1/2 layers of terms"),
                          (_stack(Mono(), tied=True), "distinct sources: a depth-tied W1 is a term at every layer")):
        assert {"W1", "W2", "R"} <= _certified(graph).keys()
        assert "stream" not in _sites(graph), broken
        assert _discharged(_frozen(graph, "embed", "W1", "W2")) == set()
    conditioned = _frozen(_stack(HALF, conditioned=True), "embed", "C", "W1", "Wc", "W2")
    assert "Wc" in _certified(conditioned)
    assert "C" not in _sites(conditioned), "J bounded: c is read once per layer of a depth ray"
    assert _discharged(conditioned) == set()
    assert "E" not in _sites(_twice()), "distinct sources: W twice"
    assert _discharged(_frozen(_twice(), "E")) == set()
    assert {"A", "B"} <= _certified(_crossing(True)).keys()
    assert "E" not in _sites(_crossing(True)), "global order: A^T u before B's forward use B w"
    assert _discharged(_frozen(_crossing(True), "E", "A", "B")) == {"Bw"}


def _unrelated(uses: Mono | None) -> Graph:
    """`_readers` beside a source U on fan-in n^2 that reads only data: four shared uses U0 .. U3 (``uses`` None), or
    one use of ``uses`` vectors per position."""
    g = _readers()
    big, n = g.dim("big", width=2), g.dims["n"]
    if uses is not None:
        g.loss(g.act(g.linear(g.input("u", big, encoding="dense"), n, "U", uses=uses), "tanh"))
        return g
    for j in range(4):
        u = g.input(f"u{j}", big, encoding="dense")
        g.loss(g.act(g.linear(u, n, f"U{j}", shared="U0" if j else None), "tanh"))
    return g


def test_a_site_band_reads_the_cap_of_every_certified_source():
    """u bounds every certified source's uses at once, not only a site's: an unrelated U used four times leaves E a
    site whose band is the theorem's at cap 4 (wider than at cap 1, U absent); U's vectors growing as fast as the
    site's d_v (n, on its own fan-in n^2) drop A0, A1 (u >= n >= d_v) and with them the site."""
    d, rho = 2 ** 20, 2 ** -10
    shared = _chronology(_unrelated(None))
    assert shared.flipped.keys() >= {"U0", "A0", "A1"} and shared.uses["U0"] == 4 and "E" in shared.sites
    band = shared.site_band([("A0", rho), ("A1", rho)], 1, DELTA, d)
    alone = TRANSPOSE_SUM_PROGRAM.evaluate(rhos=(rho, rho), counts=(1, 1), cap=1, sources=len(shared.flipped) - 1,
                                           delta=DELTA, d=d)
    assert band == TRANSPOSE_SUM_PROGRAM.evaluate(rhos=(rho, rho), counts=(1, 1), cap=4, sources=len(shared.flipped),
                                                  delta=DELTA, d=d)
    assert band[0] < alone[0] and band[1] > alone[1]
    grown = _chronology(_unrelated(Mono.of(width=1)))
    assert "U" in grown.flipped and not {"A0", "A1"} & grown.flipped.keys()
    assert "E" not in grown.sites, "u / d_v small: U's n vectors per use reach the site's fan-in n"


def _site_terms(graph: Graph, sizes: dict, ratio: int, seed: int, loss, uses: tuple[str, ...],
                inputs: dict | None = None) -> tuple[float, float]:
    """``graph`` through `GraphModel` (`_model`), ``loss`` of its outputs backpropagated: |grad x|^2 at the fan-in
    x = E's output and D, the CLT sizes of ``uses``' transposed vectors summed there."""
    model = _model(graph, sizes, ratio, seed)
    ys, record = model.forward(None, record=True, retain_grad=True, inputs={**_hot([seed % 8]), **(inputs or {})})
    loss(ys, seed).backward()
    return record["E"][0].grad.pow(2).sum().item(), sum(_clt(model, graph, record, name) for name in uses)


def _cross_entropy(ys: list[torch.Tensor], seed: int) -> torch.Tensor:
    """Cross-entropy of each output at one label."""
    return sum(torch.nn.functional.cross_entropy(y.reshape(1, -1), torch.tensor([seed % y.shape[-1]])) for y in ys)


def _squares(ys: list[torch.Tensor], seed: int) -> torch.Tensor:
    return sum(y.pow(2).sum() / 2 for y in ys)


def _pair(d: int, m: int) -> Graph:
    """x = E tok (fan-in d) read by A and B (m rows each), both read out."""
    g = Graph()
    vocab, n, out = g.dim("vocab", base_size=8), g.dim("n", width=1, base_size=d), g.dim("out", base_size=m)
    x = g.linear(g.input("tok", vocab, encoding="dense"), n, "E")
    g.loss(g.linear(x, out, "A"))
    g.loss(g.linear(x, out, "B"))
    return g


def test_a_certified_site_lies_in_the_sum_theorems_band():
    """The executed sum at a certified site (`_pair` at d = 2^18, m = 16, cross-entropy on each, one example): each
    seed's |g|^2 / D lies in the sum theorem's band at DELTA, with the terms' rho, use counts and sources read from the
    guard (which discharges A and B with E frozen)."""
    d, m = 2 ** 18, 16
    chron = _chronology(_pair(d, m))
    assert chron.sites == {"E"} and _discharged(_frozen(_pair(d, m), "E")) == {"A", "B"}
    band = chron.site_band([(name, m / d) for name in ("A", "B")], 1, DELTA, d)
    assert band is not None
    for seed in range(SEEDS):
        num, den = _site_terms(_pair(d, m), {"vocab": 8, "n": d, "out": m}, 1, seed, _cross_entropy, ("A", "B"))
        assert band[0] <= num / den <= band[1], (seed, num / den, band)


def test_one_source_twice_at_a_fan_in_cancels_executed():
    """Negative control (`_twice`, cross-entropy at one label on W x and on -W x): W^T (g_a + g_b), the label's terms
    cancelling, falls about as 1/n against D (not Theta(1)): below the two-term limit band and, between n = 64 and
    1024, by more than 16^1/2, each by SIGMAS standard errors. The guard certifies W but no site at x."""
    small, large = (_ratio_of_means([_site_terms(_twice(), {"vocab": 8, "n": 16}, ratio, seed, _cross_entropy,
                                                 ("W", "W2")) for seed in range(SEEDS)]) for ratio in (4, 64))
    assert large[0] + SIGMAS * large[1] < _limit((1.0, 1.0))[0], large
    slope, se = _log_growth(small, large)
    assert slope + SIGMAS * se < -math.log(64 / 4) / 2, (small, large)
    assert _certified(_twice())["W"] is False
    assert "E" not in _sites(_twice()), "distinct sources"


def _crossing_loss(ys: list[torch.Tensor], seed: int) -> torch.Tensor:
    """<B x, B w> - <A x, u> (`_crossing`'s outputs in order)."""
    return ys[0].sum() - ys[1].sum()


def test_an_unordered_pair_leaves_the_sum_band_executed():
    """Negative control (`_crossing`, u Gaussian): with w = A^T u, B^T B w carries w as its Z-dot part and cancels
    -A^T u = -w, so |g|^2 / D falls to about 1/2, below the two-term limit band [1, 1 + 2] (square A, B) at two widths;
    the ordered twin (w = V u) lies inside it. The guard refuses the site x on the unordered pair only."""
    lower, upper = _limit((1.0, 1.0))
    for ratio in (16, 32):
        for unordered in (True, False):
            value, se = _ratio_of_means([_site_terms(
                _crossing(unordered), {"vocab": 8, "n": 16}, ratio, seed, _crossing_loss, ("A", "B"),
                {"u": torch.randn(1, 1, 16 * ratio, generator=torch.Generator().manual_seed(seed),
                                  dtype=torch.float64)}) for seed in range(SEEDS)])
            if unordered:
                assert value + SIGMAS * se < lower, (ratio, value, se)
            else:
                assert lower - SIGMAS * se <= value <= upper + SIGMAS * se, (ratio, value, se)
    assert "E" not in _sites(_crossing(True)), "global order"
    assert "E" in _sites(_crossing(False))


def test_a_growing_number_of_terms_outgrows_every_fixed_band_executed():
    """Negative control (`_readers` at J = 2 and 8 readers, squared loss): J terms at rho = 1 sum their Z-dot parts
    coherently, so |g|^2 / D grows with J (the J-term band's limit is [1, 1 + J]): the J = 8 sum leaves the J = 2
    band's limit by SIGMAS standard errors, so no fixed band holds a growing J. Each fixed J is a site; on a depth ray
    (n^1/2 layers) the guard keeps the stream unsited."""
    found = {}
    for readers in (2, 8):
        graph = _readers(readers=readers)
        assert "E" in _sites(graph)
        found[readers] = _ratio_of_means([_site_terms(graph, {"vocab": 8, "n": 16}, 16, seed, _squares,
                                                      tuple(f"A{j}" for j in range(readers)))
                                          for seed in range(SEEDS)])
    (large, large_se) = found[8]
    assert large - SIGMAS * large_se > _limit((1.0, 1.0))[1], found
    assert "stream" not in _sites(_stack(HALF)), "J bounded"


# ----- coefficients reading a transposed vector (break-it round 1) ---------------------------------------------------

def _coefficients(kind: str, detach: bool = False) -> Graph:
    """tok -> w = sigmoid(P tok) (k coefficients), values tanh(E tok) (k x n) -> out = sum_k w_k v_k (a mix without
    targets: k = 1 "scalar", 3 "mix") or a normalised top-2-of-4 "route" -> W -> loss. w's gradient <v_k, W^T g> sums
    W^T g's coordinates (``detach``: w cut from the gradient)."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    k = g.dim("k", base_size={"scalar": 1, "mix": 3, "route": 4}[kind])
    tok = g.input("tok", vocab, encoding="dense")
    w = g.act(g.linear(tok, (k,), "P"), "sigmoid", "w")
    if detach:
        w = g.stop_gradient(w, "w_cut")
    v = g.act(g.linear(tok, (k, n), "E"), "tanh", "v")
    out = g.route(w, v, k, g.dim("top", base_size=2), "out") if kind == "route" else g.mix(w, v, k, "out")
    g.loss(g.linear(out, n, "W"))
    return g


def _coefficient_site() -> Graph:
    """x = mix(w, v), a scalar mix as in `_coefficients`, read by A and B: a certified site whose sum w's gradient
    reads."""
    g = Graph()
    vocab, n, one = g.dim("vocab"), g.dim("n", width=1), g.dim("k", base_size=1)
    tok = g.input("tok", vocab, encoding="dense")
    w = g.act(g.linear(tok, (one,), "P"), "sigmoid", "w")
    x = g.mix(w, g.act(g.linear(tok, (one, n), "E"), "tanh", "v"), one, "x")
    g.loss(g.linear(x, n, "A"))
    g.loss(g.linear(x, n, "B"))
    return g


def _coefficient_stream() -> Graph:
    """A norm-free residual stream whose branch W2 tanh(W1 h) is scaled by a scalar mix weight w, read out by R."""
    g = Graph()
    vocab, n, one = g.dim("vocab"), g.dim("n", width=1), g.dim("k", base_size=1)
    tok = g.input("tok", vocab, encoding="dense")
    h = g.stream(g.linear(tok, n, "embed"), "stream", depth=Mono())
    w = g.act(g.linear(tok, (one,), "P"), "sigmoid", "w")
    branch = g.linear(g.act(g.linear(h, n, "W1"), "tanh", "a"), (one, n), "W2")
    g.loss(g.linear(g.residual(h, g.mix(w, branch, one, "gated"), "res"), n, "R"))
    return g


COEFFICIENTS = {"scalar": lambda: _coefficients("scalar"), "mix": lambda: _coefficients("mix"),
                "route": lambda: _coefficients("route"), "site": _coefficient_site, "stream": _coefficient_stream}


@pytest.mark.parametrize("make", COEFFICIENTS.values(), ids=COEFFICIENTS.keys())
def test_a_coefficient_reading_a_transposed_vector_keeps_the_statement(make):
    """A tensor coefficient broadcast over the features (a mix weight, a route score; gating a site or a residual
    branch) has gradient <v, W^T g>, a sum of W^T g's coordinates along its Z-dot direction (executed below): with
    every parameter frozen, no use whose vector reaches it is discharged."""
    graph = make()
    frozen = _frozen(graph, *graph.params)
    assert _discharged(frozen) == set(), "read per vector: the coefficient's gradient sums W^T g's coordinates"
    assert "P" in _carriers(make())


def test_a_coefficient_cut_from_the_gradient_sums_nothing():
    """P reaches W only through the cut w: E frozen, W is discharged."""
    assert _discharged(_frozen(_coefficients("scalar", detach=True), "E")) == {"W"}


@pytest.mark.parametrize("make, use", [(lambda: _coefficients("scalar"), "W"), (_coefficient_site, "A")],
                         ids=["scalar", "site"])
def test_a_coefficient_gradient_outgrows_its_reading_executed(make, use):
    """Executed (`GraphModel`, squared loss): the derivation reads |grad w|^2 / |delta|^2 at ``use`` as n^p (its
    gradient exponents and the tensors' sizes), but the Z-dot part of W^T g along the mixed vector adds coherently in
    w's sum: between n = 32 and 1024 the ratio of seed means grows past 32^(p + 1/2), halfway to n^(p + 1) on the log
    scale, by SIGMAS standard errors."""
    graph = make()
    d = derive_for(graph, SGD, INIT)
    size = {name: sum(dim.size.get("width") for dim in graph.tensors[name].dims) for name in ("w", use)}
    p = 2 * (d.grad["w"] - d.grad[use]).get("width") + size["w"] - size[use]
    found = []
    for ratio in (2, 64):
        pairs = []
        for seed in range(SEEDS):
            model = _model(graph, {"vocab": 8, "n": 16, "k": 1}, ratio, seed)
            ys, record = model.forward(None, record=True, retain_grad=True, inputs=_hot([seed % 8]))
            _squares(ys, seed).backward()
            pairs.append((record["w"][0].grad.pow(2).sum().item(), record[use][0].grad.pow(2).sum().item()))
        found.append(_ratio_of_means(pairs))
    slope, se = _log_growth(*found)
    assert slope - SIGMAS * se > (p + Fraction(1, 2)) * math.log(64 / 2), (p, found)


GUARDED = {"mlp": M.mlp, "transformer": M.transformer, "tied": _tied, "reuse": _reuse,
           "reuse_detached": lambda: _reuse(detach=True), "chain": _chain, "gather": _repeated_gather,
           "readout": _readout, "crossed": lambda: _crossed(cycle=False), "cycle": lambda: _crossed(cycle=True),
           **{name: make for name, (make, _, _, _) in SUMS.items()},
           **{f"{name}_frozen": (lambda make=make, params=params: _frozen(make(), *params))
              for name, (make, _, params, _) in SUMS.items()},
           "gated_E_frozen": lambda: _frozen(_gated(), "E"), "twice": _twice,
           "unordered": lambda: _crossing(True), "deep": lambda: _stack(HALF), **COEFFICIENTS}


def test_some_guarded_graph_is_discharged():
    """The sweeps below are not vacuous: their frozen twins discharge uses."""
    assert any(_discharged(make()) for make in GUARDED.values())


@pytest.mark.parametrize("make", GUARDED.values(), ids=GUARDED.keys())
def test_a_discharge_reads_no_trainable_parameter_upstream(make):
    """Every discharged use's input has no trainable parameter upstream (`Graph.upstream_ops`): a parameter's gradient
    re-sums the use's transposed vectors over the step's examples (break-it round 3)."""
    assert _discharged(make()) <= _untrained(make())


@pytest.mark.parametrize("make", GUARDED.values(), ids=GUARDED.keys())
def test_a_discharge_removes_no_statement(make, monkeypatch):
    """A discharged use's backward reaches no trainable parameter's gradient, so the guard states the bridge nowhere and
    the init reading's carriers are those with the guard off."""
    on = _carriers(make())
    assert _carriers(make(), stated=TRANSPOSE_PROGRAM_BRIDGE) == set()
    monkeypatch.setattr(chronology, "ordered", lambda facts, op: False)
    assert _carriers(make()) == on


@pytest.mark.parametrize("per_feature", [False, True])
def test_a_scalar_gain_upstream_keeps_the_statement(per_feature):
    """tok -> E -> tanh -> gain -> W_h -> tanh -> loss (break-it 5). A scalar gain's gradient <h, W_h^T g> sums the
    transposed vector's coordinates along its Z-dot direction (measured by break-it 5: n, not n^1/2); a per-feature
    gain sums h * W_h^T g over the step's examples (break-it round 2): with E frozen W_h is discharged in neither, and
    with the gain frozen too it is."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    h = g.act(g.linear(g.input("tok", vocab, encoding="dense"), n, "E"), "tanh", "h")
    g.loss(g.act(g.linear(g.gain(h, "alpha", (n,) if per_feature else ()), n, "W_h"), "tanh", "y"))
    assert _certified(g)["W_h"] is False
    g.freeze("E")
    assert _discharged(g) == set()
    assert "alpha" in _carriers(g)
    assert _discharged(_frozen(g, "alpha")) == {"W_h"}


# ----- a parameter's gradient summing one source's transposed vectors (break-it round 2) -----------------------------

def _shared_bias(shared: bool, bias: bool = True) -> Graph:
    """u1 = E1 x + b, u2 = E2 x + b (one bias on two tensors: no fan-in), read out by W and by W2 (``shared``: W again;
    else an independent V), loss y1 and -y2 (CX-A): b's gradient is W^T d1 + W^T d2. ``bias`` False: u = E x."""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=8), g.dim("n", width=1)
    x = g.input("tok", vocab, encoding="dense")
    u1, u2 = g.linear(x, n, "E1"), g.linear(x, n, "E2")
    if bias:
        u1, u2 = g.bias(u1, "u1", param_name="b"), g.bias(u2, "u2", param_name="b")
    g.loss(g.linear(u1, vocab, "W"))
    g.loss(g.scale(g.linear(u2, vocab, "W2", shared="W") if shared else g.linear(u2, vocab, "V"), Mono(), "y2n",
                   base_factor=-1.0))
    return g


def _shared_lookup() -> Graph:
    """CX-A with a shared lookup E (E2 shared E) in place of the bias: E's column sums W^T d1 and W^T d2."""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=8), g.dim("n", width=1)
    tok = g.input("tok", vocab)
    g.loss(g.linear(g.linear(tok, n, "E"), vocab, "W"))
    g.loss(g.scale(g.linear(g.linear(tok, n, "E2", shared="E"), vocab, "W2", shared="W"), Mono(), "y2n",
                   base_factor=-1.0))
    return g


def _shared_dense() -> Graph:
    """CX-A with a dense E shared by two uses (E2 shared E) on one data vector, read out by W and W2 shared W: within
    one example E's gradient sums W^T d1 x^T and W^T d2 x^T (break-it round 2, measured ratio ~ n^-0.96)."""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=8), g.dim("n", width=1)
    u = g.input("u", g.dim("in", base_size=8), encoding="dense")
    g.loss(g.linear(g.linear(u, n, "E"), vocab, "W"))
    g.loss(g.scale(g.linear(g.linear(u, n, "E2", shared="E"), vocab, "W2", shared="W"), Mono(), "y2n",
                   base_factor=-1.0))
    return g


def _signed(bias: bool, lookup: bool = False) -> Graph:
    """u = E tok (+ b), times a data sign s, read out by W (CX-B; ``lookup``: E a lookup, CX-B'): over positions or
    examples with s = +1, -1, b's gradient (E's column at a repeated token) is the sum of s_p * W^T d_p."""
    g = Graph(seq=Mono())
    vocab, n = g.dim("vocab", base_size=8), g.dim("n", width=1)
    u = g.linear(g.input("tok", vocab) if lookup else g.input("tok", vocab, encoding="dense"), n, "E")
    if bias:
        u = g.bias(u, "u", param_name="b")
    g.loss(g.linear(g.mul(u, g.input("s", n, encoding="dense"), "us"), vocab, "W"))
    return g


def test_a_parameter_summing_one_sources_transposed_vectors_keeps_the_statement():
    """A parameter has no batch axis: its gradient sums its uses' output vectors over the step's examples, positions and
    uses (a bias shared by two uses read by one W, CX-A; a shared lookup or dense E, CX-A'; a bias or a lookup column
    over positions, CX-B, CX-B'; a dense E read once, CX-D, CX-E). W is certified, but its W^T g reaches that sum: not
    discharged, and the init reading stays on b or E, an independent V too (b still sums over examples). With the bias
    gone and E frozen W is discharged."""
    for graph, held in ((_shared_bias(True), "b"), (_shared_bias(False), "b"), (_shared_lookup(), "E"),
                        (_shared_dense(), "E"), (_signed(True), "b"), (_signed(False, lookup=True), "E"),
                        (_shared_bias(True, bias=False), "E1"), (_signed(False), "E")):
        assert _certified(graph)["W"] is False
        assert _discharged(graph) == set()
        assert held in _carriers(graph)
    assert _discharged(_frozen(_signed(True), "E")) == set(), "the bias sums over positions"
    assert _discharged(_frozen(_shared_bias(True, bias=False), "E1", "E2")) == {"W", "W2"}
    assert _discharged(_frozen(_signed(False), "E")) == {"W"}


def _same_label(ys: list[torch.Tensor], seed: int) -> torch.Tensor:
    """Cross-entropy of every output at every position at one label."""
    return sum(torch.nn.functional.cross_entropy(y.reshape(-1, 8), torch.full((y.numel() // 8,), seed % 8),
                                                 reduction="sum") for y in ys)


def _parameter_terms(graph: Graph, ratio: int, seed: int, inputs: dict, uses: tuple[str, ...]) -> tuple[float, float]:
    """``graph`` through `GraphModel` (`_model`, n = 16 ratio), `_same_label` backpropagated: |grad b|^2 (w.r.t. the
    effective bias) and the CLT sizes of ``uses``' transposed vectors summed in it."""
    model = _model(graph, {"vocab": 8, "n": 16}, ratio, seed)
    ys, record = model.forward(None, record=True, retain_grad=True, inputs=inputs)
    _same_label(ys, seed).backward()
    return _parameter_grad(model, graph, "b").pow(2).sum().item(), sum(_clt(model, graph, record, n) for n in uses)


def _parameter_grad(model: GraphModel, graph: Graph, name: str) -> torch.Tensor:
    """Parameter ``name``'s gradient with respect to its effective value (its use multiplier divided out)."""
    op = next(op for op in graph.ops if op.param is not None and op.param.name == name)
    return model.params[model._key(op, 0)].grad / float(model.use_multiplier(op))


def test_a_shared_bias_cancels_one_sources_transposed_vectors_executed():
    """CX-A executed: with W shared, |grad b|^2 over the two terms' CLT size falls about as 1/n (below the two-term
    limit band at rho = 8 / n and, from n = 64 to 1024, by more than 16^1/2, each by SIGMAS standard errors); with an
    independent V it lies in that band (the measurement fires on the shared source only)."""
    found = {}
    for shared in (True, False):
        for ratio in (4, 64):
            found[shared, ratio] = _ratio_of_means([_parameter_terms(
                _shared_bias(shared), ratio, seed, _hot([seed % 8]), ("W", "W2" if shared else "V"))
                for seed in range(SEEDS)])
            lower, upper = _limit((1 / (2 * ratio),) * 2)
            value, se = found[shared, ratio]
            if not shared:
                assert lower - SIGMAS * se <= value <= upper + SIGMAS * se, (ratio, value, se)
    large, large_se = found[True, 64]
    assert large + SIGMAS * large_se < _limit((1 / 128,) * 2)[0], found
    slope, se = _log_growth(found[True, 4], found[True, 64])
    assert slope + SIGMAS * se < -math.log(16) / 2, found


def _signs(ratio: int, seed: int, flip: bool, batch: bool) -> dict[str, torch.Tensor]:
    """`_signed`'s inputs: two vectors (positions, or examples if ``batch``) of tokens seed and seed + 3 and sign s = 1,
    then -1 if ``flip``."""
    shape = (2, 1) if batch else (1, 2)
    s = torch.ones(*shape, 16 * ratio, dtype=torch.float64)
    if flip:
        s.view(2, -1)[1] = -1
    tokens = torch.tensor([seed % 8, (seed + 3) % 8]).reshape(shape)
    return {"tok": torch.nn.functional.one_hot(tokens, 8).double(), "s": s}


@pytest.mark.parametrize("batch", [False, True], ids=["positions", "examples"])
def test_a_bias_over_several_vectors_leaves_every_band_executed(batch):
    """CX-B executed, over two positions or two examples (one label): with the sign flipped the bias's sum of W^T d_p
    cancels, its ratio to the CLT sizes falling about as 1/n (below the two-term limit band and, from n = 64 to 1024,
    by more than 16^1/2); unflipped it adds coherently, above the band (about 2), each by SIGMAS standard errors."""
    found = {}
    for flip in (True, False):
        for ratio in (4, 64):
            found[flip, ratio] = _ratio_of_means([_parameter_terms(_signed(True), ratio, seed,
                                                                   _signs(ratio, seed, flip, batch), ("W",))
                                                  for seed in range(SEEDS)])
    lower, upper = _limit((1 / 128,) * 2)
    large, large_se = found[True, 64]
    assert large + SIGMAS * large_se < lower, found
    slope, se = _log_growth(found[True, 4], found[True, 64])
    assert slope + SIGMAS * se < -math.log(16) / 2, found
    coherent, coherent_se = found[False, 64]
    assert coherent - SIGMAS * coherent_se > upper, found


def _signed_square() -> Graph:
    """CX-E (break-it round 3): a dense E read once, the same token at n^1/2 positions, times per-position data s, then
    a square W: E's column sums s_p * W^T d_p over the positions."""
    g = Graph(seq=HALF)
    vocab, n = g.dim("vocab", base_size=8), g.dim("n", width=1)
    x = g.linear(g.input("tok", vocab, encoding="dense"), n, "E")
    g.loss(g.linear(g.mul(x, g.input("s", n, encoding="dense"), "xs"), n, "W"))
    return g


def _signed_square_terms(ratio: int, seed: int) -> tuple[float, float]:
    """`_signed_square` through `GraphModel` at n = 16 ratio, P = 4 ratio^1/2 positions of one token, random signs s,
    squared loss: |grad E|^2 and the P transposed vectors' CLT sizes."""
    graph = _signed_square()
    model = _model(graph, {"vocab": 8, "n": 16}, ratio, seed)
    positions, gen = 4 * math.isqrt(ratio), torch.Generator().manual_seed(seed)
    s = torch.randint(0, 2, (1, positions, 16 * ratio), generator=gen, dtype=torch.float64) * 2 - 1
    tok = torch.nn.functional.one_hot(torch.full((1, positions), seed % 8), 8).double()
    ys, record = model.forward(None, record=True, retain_grad=True, inputs={"tok": tok, "s": s})
    _squares(ys, seed).backward()
    return _parameter_grad(model, graph, "E").pow(2).sum().item(), _clt(model, graph, record, "W")


def test_a_dense_matrix_read_once_resums_one_sources_vectors_executed():
    """CX-E: W is certified, but the trainable E re-sums W^T d_p over the positions, whose Z-dot parts (each along the
    one u = E's column) add coherently: |grad E|^2 over the CLT sizes is about P + 1, above the one-use limit band's
    upper end 1 + rho (square W) at n = 64 and 1024 and growing past (32 / 8)^1/2 with P, each by SIGMAS standard
    errors. The guard discharges nothing and keeps the init reading on E; with E frozen W is discharged."""
    graph = _signed_square()
    assert _certified(graph)["W"] is False
    assert _discharged(graph) == set(), "a trainable parameter upstream (E re-sums W^T g over positions)"
    assert _carriers(graph) == {"E"}
    assert _discharged(_frozen(_signed_square(), "E")) == {"W"}
    upper = _limit((1.0,))[1]
    found = [_ratio_of_means([_signed_square_terms(ratio, seed) for seed in range(SEEDS)]) for ratio in (4, 64)]
    for value, se in found:
        assert value - SIGMAS * se > upper, found
    slope, se = _log_growth(*found)
    assert slope - SIGMAS * se > math.log(32 / 8) / 2, found
