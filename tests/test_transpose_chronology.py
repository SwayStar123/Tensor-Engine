"""The standalone chronology guard (`chronology`, P51 Theorem 1A, claims.TRANSPOSE_EVENT_PROGRAM): which sources it
certifies, hypothesis by hypothesis, and which uses are read per vector, with no sum after them. Stored parameter
gradients sum batch/positions even within one use, so they retain random backward independence. Each certified graph
has a twin outside one hypothesis. Executed checks run the
shipped ops (float64 `torch_ops`, `GraphModel`, torch autograd): a certified program's backward ratio in the limit band
and the theorem's, and programs outside the guard
whose ratio leaves them (the tied embedding / unembedding control is `test_backward_chronology`'s), each statistic
calibrated by an exact reduced model of its program (the executed section's comment).
"""
from __future__ import annotations

import math
from fractions import Fraction
from functools import cache
from typing import NamedTuple

import numpy as np
import pytest
import torch
from scipy.stats import chi2, norm, t

from tensor_engine import Assumptions, Graph, Mono, chronology, derive_for, provenance, torch_ops
from tensor_engine.assumptions import (RANDOM_BACKWARD_INDEPENDENCE, TRAINED_RANDOM_BACKWARD_INDEPENDENCE,
                                       TRANSPOSE_PROGRAM_BRIDGE)
from tensor_engine.calculus import SGD
from tensor_engine.init_law import InitLaw, stated
from tensor_engine.model_zoo import models as M
from tensor_engine.norm_ball import NormBall
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives import of
from tensor_engine.primitives.base import weight_std
from tensor_engine.torch_model import GraphModel, Shape, loss_fn
from tests.test_backward_chronology import (ALPHA, CALIBRATION, CALIBRATION_SEED, _bidiagonal, _chi2_holds,
                                            _paired_difference, _ratio_of_means, _start, _upper_quantile)

INIT = Assumptions(gradient_scale="init")
SEEDS = 8
OPPOSITE_SEEDS, GATHER_SEEDS = 24, 32      # power of the paired falls at level ALPHA, by their models: 0.98, 0.997
SHARED_SEEDS = 64           # fixed-vocabulary shared-gradient cancellation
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
    """Standalone per-vector reads (by output); none discharges a stored gradient's assumptions."""
    d = derive_for(graph, SGD, INIT)
    chron = _chronology(graph)
    return {op.output.name for op in d.graph.ops if op.param is not None and of(op).matrix_use(op) is not None
            and chronology.ordered(chron, op)}


def _carriers(graph: Graph, assumptions: Assumptions = INIT, stated=RANDOM_BACKWARD_INDEPENDENCE) -> set[str]:
    return {name for name, found in derive_for(graph, SGD, assumptions).param_stated.items() if stated in found}


def _chain(width_out: int = 1, uses: Mono | None = None, zero_init: bool = False, seq: Mono = Mono()) -> Graph:
    """tok -> E -> W -> tanh -> loss: W^T g is read on E's gradient. ``width_out``: W's fan-out exponent (fan-in n),
    ``uses``: W's vectors per position, ``seq``: the sequence's positions."""
    g = Graph(seq=seq)
    vocab, n, m = g.dim("vocab"), g.dim("n", width=1), g.dim("m", width=width_out)
    g.loss(g.act(g.linear(g.linear(g.input("tok", vocab), n, "E"), m, "W", uses=uses, zero_init=zero_init), "tanh"))
    return g


# ----- (b) chronology over the complete init forward + loss + reverse pass ------------------------------------------

def test_ordinary_untied_networks_are_certified_but_parameter_sums_keep_the_init_reading():
    """Every matrix of an MLP and of an unrolled untied transformer is used forward, then transposed in the reverse
    pass: all certified (a fixed-fan-in input map in its transposed orientation). Their stored gradients sum over
    batch/positions, so neither network discharges the reading. The transformer also sums skip gradients."""
    for graph in (M.mlp(), M.transformer()):
        matrices = {name for name, p in graph.params.items() if p.is_matrix}
        assert _certified(graph).keys() == matrices
    assert _carriers(M.mlp()) == TRAINED_MLP
    assert _discharged(M.mlp()) == set()
    assert _carriers(M.mlp(), stated=TRANSPOSE_PROGRAM_BRIDGE) == set()
    assert _carriers(M.transformer(), stated=TRANSPOSE_PROGRAM_BRIDGE) == set()
    assert _discharged(M.transformer()) == set()
    assert _carriers(M.mlp(), Assumptions(), TRAINED_RANDOM_BACKWARD_INDEPENDENCE) == TRAINED_MLP
    assert _certified(M.mlp()) == {"W_in": True, "W_h1": False, "W_out": False}


def _tied() -> Graph:
    g = Graph()
    vocab, n = g.dim("vocab", width=1), g.dim("n", width=1)
    g.loss(g.linear(g.linear(g.input("tok", vocab), n, "E"), vocab, "U", shared="E", parameter_transpose=True))
    return g


def test_tied_embedding_and_unembedding_is_not_certified():
    """Chronology T e, T^T h, then the reverse pass's T g: a forward-type use after a transposed-type one in either
    orientation (P51 6.1; executed: `test_backward_chronology`)."""
    assert "E" not in _certified(_tied())
    assert _carriers(_tied()) == {"E"}


def test_an_empty_chronology_certificate_has_no_band():
    chron = _chronology(_tied())
    assert not chron.flipped and not chron.uses
    assert chron.band(rho=1.0, vectors=1, delta=DELTA, d=2 ** 14) is None


def _reuse(detach: bool = False) -> Graph:
    """E -> x, h = W x read out, and W^T y on y = tanh(h) (``detach``: y cut from the gradient)."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    h = g.linear(g.linear(g.input("tok", vocab), n, "E"), n, "W")
    y = g.act(h, "tanh", "y")
    g.loss(y)
    g.loss(g.linear(g.stop_gradient(y, "y_cut") if detach else y, n, "Wt", shared="W", parameter_transpose=True))
    return g


def test_a_transposed_forward_reuse_is_not_certified_unless_its_gradient_is_cut():
    """W x, then W^T y forward: the reverse pass applies W again (W g, the backward of W^T y) after W^T y. Detaching y
    removes that reverse use: W x precedes W^T y and the reverse W^T g, so W is certified. E's stored gradient still
    needs a sum certificate; both init and trained readings stay stated."""
    assert "W" not in _certified(_reuse())
    assert "E" in _carriers(_reuse())
    assert _certified(_reuse(detach=True))["W"] is False
    assert "E" in _carriers(_reuse(detach=True))
    assert "E" in _carriers(_reuse(detach=True), Assumptions(), TRAINED_RANDOM_BACKWARD_INDEPENDENCE)


def test_a_detach_elsewhere_does_not_certify():
    """A stop_gradient that cuts no offending reverse use (on the readout's own branch) leaves the reuse failing."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    h = g.linear(g.linear(g.input("tok", vocab), n, "E"), n, "W")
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
    the cycle both are certified in that orientation; parameter-gradient accumulation still keeps the readings."""
    certified = _certified(_crossed(cycle=False))
    assert certified["A"] is True and certified["B"] is True
    assert _discharged(_crossed(cycle=False)) == set()
    assert _carriers(_crossed(cycle=False)) == {"A", "V"}
    assert not {"A", "B"} & _certified(_crossed(cycle=True)).keys()
    assert _carriers(_crossed(cycle=True)) == {"A", "B"}


def _block(depth: Mono, tied: bool, transposed: bool = False, zero_readout: bool = True) -> Graph:
    """tok -> embed -> a residual stream of ``depth`` blocks writing tanh(W h) (``transposed``: then W^T of it) ->
    readout (zero-init by default). ``tied``: one W at every layer (a recurrence)."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    h = g.stream(g.linear(g.input("tok", vocab), n, "embed"), "stream", depth=depth)
    branch = g.act(g.linear(h, n, "W"), "tanh", "a")
    if transposed:
        branch = g.linear(branch, n, "Wt", shared="W", parameter_transpose=True)
    h = g.residual(h, branch, "res")
    g.loss(g.linear(h, vocab, "R", zero_init=zero_readout))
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


@pytest.mark.parametrize("depth", [Mono(), HALF])
def test_a_finite_width_band_refuses_unresolved_untied_layer_copies(depth):
    """Even a fixed depth exponent does not specify an exact number of independent layer draws."""
    chron = _chronology(_block(depth, tied=False, zero_readout=False))
    assert chron.flipped["W"] is False
    assert "W" in chron.summed  # a live stored gradient, not a vacuous forward-only source
    assert chron.multiplicities["W"] is None
    with pytest.raises(chronology.UnknownSourceMultiplicity, match="W: exact Gaussian source multiplicity"):
        chron.band(rho=1, vectors=1, delta=DELTA, d=4096)
    tied = _chronology(_block(depth, tied=True, zero_readout=False))
    assert tied.multiplicities["W"] == 1
    assert tied.band(rho=1, vectors=1024, delta=DELTA, d=2 ** 20) is not None


# ----- (a) source identity, counted access and the init law ----------------------------------------------------------

def test_packed_rows_read_by_one_use_are_one_source():
    """A fused projection to 3 n rows sliced into three parts is one source used once forward and once transposed."""
    g = Graph()
    vocab, n, packed = g.dim("vocab"), g.dim("n", width=1), g.dim("packed", width=1, base_size=3)
    y = g.linear(g.linear(g.input("tok", vocab), n, "E"), packed, "W")
    parts = [g.slice(y, (n,), f"part{i}", {0: (Fraction(i, 3), Fraction(i + 1, 3))}) for i in range(3)]
    g.loss(g.act(g.add(g.add(parts[0], parts[1]), parts[2]), "tanh"))
    assert _certified(g)["W"] is False
    assert "E" in _carriers(g)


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
    assert _certified(_columns(ball=False))["W"] is False
    assert _carriers(_columns(ball=False)) == {"V"}
    assert "W" not in _certified(_columns(ball=True))
    assert _carriers(_columns(ball=True)) == {"V"}


def test_only_a_gaussian_draw_is_a_source():
    """A pretrained W (its value carries training) and a kept traced init are no Gaussian draws: E's reading stays; a
    zero-init W is no source and reads no random backward; a fresh frozen W is still a draw."""
    pretrained = _chain()
    pretrained.freeze("W", pretrained=True)
    assert "W" not in _certified(pretrained)
    assert "E" in _carriers(pretrained)
    kept = Graph()
    kept.init_laws["W"] = "rescaled"
    vocab, n = kept.dim("vocab"), kept.dim("n", width=1)
    kept.loss(kept.act(kept.linear(kept.linear(kept.input("tok", vocab), n, "E"), n, "W"), "tanh"))
    assert "W" not in _certified(kept)
    assert "E" in _carriers(kept)
    assert "W" not in _certified(_chain(zero_init=True))
    frozen = _chain()
    frozen.freeze("W")
    assert _certified(frozen)["W"] is False
    assert _carriers(frozen) == {"E"}


def test_a_non_gaussian_init_law_states_the_certificate_scope():
    """The derivation reads its draws as Gaussian; a uniform or orthogonal law is chosen at execution, where its own
    statement (`init_law.stated`, returned by `codegen` and `Traced.init_`) names the init reading. The Gaussian
    per-vector certificate does not discharge the stored gradient's sum."""
    graph = _chain()
    assert _certified(graph) and _carriers(graph) == {"E"}
    assert stated(InitLaw.GAUSSIAN, graph) == ()
    for law in (InitLaw.UNIFORM, InitLaw.ORTHOGONAL):
        (law_stated,) = stated(law, graph)
        assert RANDOM_BACKWARD_INDEPENDENCE.name in law_stated.statement


# ----- (c), (d) the caps and the ray condition -------------------------------------------------------------------------

@pytest.mark.parametrize("width_out, certified", [(1, True), (0, True), (2, False)])
def test_a_fan_ratio_growing_with_width_is_not_certified(width_out, certified):
    """rho = fan-out / fan-in must not grow: a fixed or proportional fan-out passes, n^2 rows over n columns does not
    (and the other orientation has W^T g before W x)."""
    assert ("W" in _certified(_chain(width_out))) is certified
    assert "E" in _carriers(_chain(width_out))


@pytest.mark.parametrize("uses, certified", [(Mono.of(width=Fraction(1, 2)), True), (Mono.of(width=1), False)])
def test_a_use_count_growing_as_fast_as_the_fan_in_is_not_certified(uses, certified):
    assert ("W" in _certified(_chain(uses=uses))) is certified
    assert "E" in _carriers(_chain(uses=uses))


@pytest.mark.parametrize("seq, certified", [(Mono.of(width=Fraction(1, 2)), True), (Mono.of(width=1), False)])
def test_a_sequence_as_long_as_the_fan_in_is_not_certified(seq, certified):
    """A use applies its matrix at every position: the sequence bounds its vectors from above where the declared use
    count does not grow."""
    assert ("W" in _certified(_chain(seq=seq))) is certified
    assert "E" in _carriers(_chain(seq=seq))


@pytest.mark.parametrize("rate, certified", [(Fraction(2, 5), True), (Fraction(3, 5), False)])
def test_a_use_counts_its_uses_at_every_position(rate, certified):
    """Vectors per use are uses x positions: n^rate uses at each of n^rate positions pass on fan-in n only while
    2 rate < 1."""
    scale = Mono.of(width=rate)
    assert ("W" in _certified(_chain(uses=scale, seq=scale))) is certified
    assert "E" in _carriers(_chain(uses=scale, seq=scale))


def test_a_graph_without_a_scaling_axis_certifies_nothing():
    """The theorem is asymptotic in the fan-in: with no axis nothing grows and no source is certified (nor is the
    reading, gated on a growing fan-out, made)."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n")
    g.loss(g.act(g.linear(g.linear(g.input("tok", vocab), n, "E"), n, "W"), "tanh"))
    assert not g.scaling_axes
    assert _certified(g) == {}


def test_one_large_count_drops_every_source_it_outgrows():
    """u is a max over the certified sources: a second source with fan-in n^1/2 is dropped once W's count reaches it,
    while W itself, at fan-in n, stays."""
    g = Graph()
    vocab, n, small = g.dim("vocab"), g.dim("n", width=1), g.dim("small", width=Fraction(1, 2))
    x = g.act(g.linear(g.linear(g.input("tok", vocab), small, "E"), small, "S"), "tanh")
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
    x = g.linear(g.input("tok", vocab), n, "E")
    g.loss(g.linear(g.expand(x, (r, n), "x_rep", new=(0,)), n, "W", over=(n,)))
    return g


def test_a_growing_copy_sum_after_the_use_keeps_the_statement():
    """W_c and W are certified sources, read per vector, but their transposed vectors (or slices of one) are summed
    over copies by expand's backward: the init reading stays stated upstream (V, E), for a fixed number of copies too
    (a constant bounds the sum from above, nothing from below)."""
    assert _certified(_copies_contracted()) == {"W_c": False}
    assert _discharged(_copies_contracted()) == set()
    assert _carriers(_copies_contracted()) == {"V"}
    assert _certified(_copies_shared(Fraction(1, 2))) == {"E": True, "W": False}
    assert _discharged(_copies_shared(Fraction(1, 2))) == set()
    assert _carriers(_copies_shared(Fraction(1, 2))) == {"E"}
    assert _discharged(_copies_shared(Fraction(0))) == set()
    assert _carriers(_copies_shared(Fraction(0))) == {"E"}


def _experts(batched: bool, rate: int) -> Graph:
    """tok -> E -> G = 4 n^rate experts W_g x, as one broadcast use (the stacked G n x n matrix) or batched on
    expand(x)."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    experts = g.dim("experts", base_size=4, width=rate)
    x = g.linear(g.input("tok", vocab), n, "E")
    if batched:
        x = g.expand(x, (experts, n), "x_rep", new=(0,))
    g.loss(g.grouped(x, experts, n, "W"))
    return g


@pytest.mark.parametrize("rate", [1, 0])
def test_a_grouped_use_broadcast_or_batched_on_copies(rate):
    """`Grouped.matrix_use`: a broadcast use applies the stacked members (rows G n), a batched one each member. With
    a growing group the stacked rho grows (broadcast refused) and expand sums a growing number of members' W_g^T g_g
    (batched: certified per member, not discharged). With a fixed group the stacked use is the theorem's object
    (band [1, 1 + G]); both spellings keep the statement at E's stored gradient's position sum."""
    assert ("W" in _certified(_experts(False, rate))) is (rate == 0)
    assert _certified(_experts(True, rate))["W"] is False
    assert _discharged(_experts(False, rate)) == set()
    assert _carriers(_experts(False, rate)) == {"E"}
    assert _discharged(_experts(True, rate)) == set()
    assert _carriers(_experts(True, rate)) == {"E"}


def _independent_members(members: int | None, growing: bool = False) -> Graph:
    """Dense, distinct inputs per member; a trainable per-feature gain makes each W_g^T g_g live."""
    g = Graph()
    group = g.dim("members", base_size=members, width=int(growing))
    n = g.dim("n", base_size=4096, width=1)
    x = g.gain(g.input("data", (group, n), encoding="dense"), "gain", (group, n))
    g.loss(g.grouped(x, group, n, "W"))
    return g


@pytest.mark.parametrize("members", [1, 4])
def test_a_finite_width_band_counts_every_independent_grouped_member(members):
    from tensor_engine.claims import TRANSPOSE_EVENT_PROGRAM

    chron = _chronology(_independent_members(members))
    assert chron.flipped == {"W": False}
    assert chron.multiplicities == {"W": members}
    assert chron.band(rho=1, vectors=1, delta=DELTA, d=4096) == TRANSPOSE_EVENT_PROGRAM.evaluate(
        rho=1, counts=(1,), sources=members, delta=DELTA, d=4096)
    # A broadcast use instead reads the members stacked as one Gaussian matrix.
    stacked = _chronology(_experts(batched=False, rate=0))
    assert stacked.multiplicities["W"] == 1


def test_a_finite_width_band_unions_members_across_sources_but_not_shared_uses():
    from tensor_engine.claims import TRANSPOSE_EVENT_PROGRAM

    g = _independent_members(3)
    use = g.ops[-1]
    g.loss(g.grouped(use.inputs[0], g.dims["members"], g.dims["n"], "again", param_name="W"))
    group = g.dim("other_members", base_size=5)
    x = g.gain(g.input("other_data", (group, g.dims["n"]), encoding="dense"),
               "other_gain", (group, g.dims["n"]))
    g.loss(g.grouped(x, group, g.dims["n"], "V"))
    chron = _chronology(g)
    assert chron.multiplicities == {"W": 3, "V": 5}
    assert chron.uses == {"W": 2, "V": 1}
    assert chron.band(rho=1, vectors=1, delta=DELTA, d=4096) == TRANSPOSE_EVENT_PROGRAM.evaluate(
        rho=1, counts=(2, 1), sources=8, delta=DELTA, d=4096)


@pytest.mark.parametrize("members, growing", [(None, False), (4, True)])
def test_a_finite_width_band_refuses_symbolic_grouped_member_counts(members, growing):
    chron = _chronology(_independent_members(members, growing))
    assert chron.flipped == {"W": False}
    assert chron.multiplicities == {"W": None}
    with pytest.raises(chronology.UnknownSourceMultiplicity, match="W: exact Gaussian source multiplicity"):
        chron.band(rho=1, vectors=1, delta=DELTA, d=4096)


def test_many_independent_members_cannot_share_a_single_source_probability_budget():
    """Quadratic loss with W_g entries N(0, 1/n): each backward ratio is chi^2_(2n-1)/n.
    The review's G = ceil(1/p) violates the old endpoint with probability >= 1 - exp(-1). No matrices allocated."""
    from tensor_engine.claims import TRANSPOSE_EVENT_PROGRAM

    n = 4096
    old_band = TRANSPOSE_EVENT_PROGRAM.evaluate(rho=1, counts=(1,), sources=1, delta=DELTA, d=n)
    p = chi2.sf(n * old_band[1], 2 * n - 1)
    members = math.ceil(1 / p)
    assert -math.expm1(members * math.log1p(-p)) > DELTA
    chron = _chronology(_independent_members(members))
    band = chron.band(rho=1, vectors=1, delta=DELTA, d=n)
    assert band == TRANSPOSE_EVENT_PROGRAM.evaluate(rho=1, counts=(1,), sources=members, delta=DELTA, d=n)
    assert band is None or band[1] > old_band[1]


@pytest.mark.parametrize("base, grouped", [(1, False), (3, False), (3, True)])
def test_a_convolution_folds_its_windows_and_keeps_the_statement(base, grouped):
    """A convolution's backward (grouped or not) sums the transposed vectors of the windows that overlap each input
    position (col2im), not one W^T g: its source is certified, the reading at it is not discharged (a one-wide kernel
    too: its position map is not position-wise)."""
    g = Graph()
    vocab, n, kernel = g.dim("vocab"), g.dim("n", width=1), g.dim("kernel", base_size=base)
    groups = g.dim("groups", base_size=2)
    x = g.linear(g.input("tok", vocab), (groups, n) if grouped else n, "E")
    y = g.grouped_conv(x, groups, n, n, kernel, "W") if grouped else g.conv(x, n, kernel, "W")
    g.loss(g.act(y, "tanh"))
    assert _certified(g) == {"E": True, "W": False}
    assert _discharged(g) == set()
    assert _carriers(g) == {"E"}


@pytest.mark.parametrize("seq", [Mono(), HALF])
def test_a_mix_over_positions_after_the_use_keeps_the_statement(seq):
    """A position-mixing op (here a convolution, its own use folded) between the input and W sums W's per-position
    transposed vectors in its backward, a fixed number of them too (break-it 4: a repeated gather cancels them):
    W's reading stays stated."""
    g = Graph(seq=seq)
    vocab, n, kernel = g.dim("vocab"), g.dim("n", width=1), g.dim("kernel", base_size=3)
    mixed = g.conv(g.linear(g.input("tok", vocab), n, "E"), n, kernel, "C")
    g.loss(g.act(g.linear(g.act(mixed, "tanh"), n, "W"), "tanh"))
    assert {"E", "C", "W"} <= _certified(g).keys()
    assert _discharged(g) == set()


# ----- executed through the shipped ops --------------------------------------------------------------------------------
# Each executed statistic is a ratio of seed means (or a difference of two, the widths drawn from disjoint seeds, its
# standard error from the paired influences) with its delta-method se. Its law is that of an exact reduced model of the
# executed program (the derivation in each `_*_model`): CALIBRATION batches of the test's seed count of model draws,
# from a numpy stream disjoint from the test's torch seeds, give the reference (all draws' value, error truth_se) and
# the critical value c, an upper confidence bound on the (1 - ALPHA) quantile of (|stat - reference| + Z truth_se) / se
# (`test_backward_chronology`). Each check is at level ALPHA: the executed value conforms to the model (|stat -
# reference| <= c se + Z truth_se), and a band end is rejected when stat -+ c se lies beyond it (c is two-sided, so a
# one-sided rejection is at level at most ALPHA).

Z = norm.ppf(1 - ALPHA / 2)
CHUNK = 250                 # calibration batches drawn at once


class Calibrated(NamedTuple):
    truth: float
    truth_se: float
    critical: float


def _flat(arrays):
    return tuple(map(_flat, arrays)) if isinstance(arrays, tuple) else arrays.flatten()


def _calibrated(statistic, *arrays, reference=None) -> Calibrated:
    """``statistic`` (`_ratio_of_means` or `_paired_difference`) of model ``arrays`` (CALIBRATION, seeds): its value
    over all draws (of ``reference``, arrays of the same expectations, if given) and that value's error, and the
    critical value of its studentization over the batches."""
    truth, truth_se = statistic(*_flat(reference or arrays))
    stat, se = statistic(*arrays)
    return Calibrated(float(truth), float(truth_se), float(_upper_quantile(((stat - truth).abs() + Z * truth_se) / se)))


def _model(draw, key: tuple[int, ...], seeds: int = SEEDS) -> tuple[torch.Tensor, ...]:
    """The arrays (num, den, ...) of CALIBRATION batches of ``seeds`` draws of ``draw(rng, size)`` from the numpy
    stream ``key``."""
    rng = np.random.default_rng((CALIBRATION_SEED, *key))
    chunks = [draw(rng, CHUNK * seeds) for _ in range(CALIBRATION // CHUNK)]
    return tuple(torch.from_numpy(np.concatenate(v)).reshape(CALIBRATION, seeds) for v in zip(*chunks))


def _executed(terms, seeds: range) -> tuple[torch.Tensor, torch.Tensor]:
    return tuple(torch.tensor(v, dtype=torch.float64) for v in zip(*(terms(seed) for seed in seeds)))


def _conforms(stat: float, se: float, model: Calibrated) -> bool:
    return abs(stat - model.truth) <= model.critical * se + Z * model.truth_se


def test_calibration_covers_small_seed_tails_that_a_gaussian_cutoff_rejects():
    """Normal seed means with a constant denominator have an exact Student-t(SEEDS - 1) studentization. The Gaussian
    cutoff undercovers at level ALPHA; the calibrated cutoff and the operating check must cover the exact quantile."""
    draws = torch.from_numpy(np.random.default_rng(CALIBRATION_SEED).standard_normal((CALIBRATION, SEEDS)))
    model = _calibrated(_ratio_of_means, draws, torch.ones_like(draws))
    exact = t.ppf(1 - ALPHA / 2, SEEDS - 1)
    assert 2 * t.sf(Z, SEEDS - 1) > ALPHA
    assert model.critical >= exact, (model, exact)
    assert _conforms(model.truth + exact, 1.0, model), (model, exact)


def _cancelling_fan_out(r: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Logits r w and -r w (rows), label 0: softmax(r w) - softmax(-r w) and the two cross-entropy gradients' |.|^2."""
    e = np.exp(r[:, None] * w)          # O(1) logits: no overflow
    p, q = e / e.sum(-1, keepdims=True), 1 / (e * (1 / e).sum(-1, keepdims=True))
    clt = (p ** 2).sum(-1) + (q ** 2).sum(-1) - 2 * (p[:, 0] + q[:, 0]) + 2
    return p - q, clt


def _positive_terms(d: int, m: int, seed: int) -> tuple[float, float, float]:
    """tok -> E (one-hot column) -> W (m x d, N(0, 1/d)) -> cross-entropy (`torch_model.loss_fn`): |W^T g|^2, its
    CLT size |g|^2 at W's backward and d |P_x^perp W^T g|^2 / |g|^2."""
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
    back, den = x.grad, float(logits.grad.pow(2).sum())
    unit = x.detach() / x.detach().norm()
    outside = back - (back @ unit.T) * unit
    return float(back.pow(2).sum()), den, d * float(outside.pow(2).sum()) / den


def _positive_model(d: int, m: int):
    """W = W x^ x^T + W P_x^perp with W x^ ~ w independent of W P_x^perp, g a function of |x| w only: |W^T g|^2 =
    (w . g)^2 + |g|^2 chi^2_{d-1} / d exactly (|x|^2 ~ chi^2_d, w ~ N(0, I_m / d), label 0 by exchangeability). Third:
    num's mean given w and |x| (chi^2_{d-1} at its mean), the reference."""
    def draw(rng, size):
        w = rng.standard_normal((size, m)) / math.sqrt(d)
        g = np.exp(np.sqrt(rng.chisquare(d, size))[:, None] * w)      # O(1) logits: no overflow
        g /= g.sum(-1, keepdims=True)
        g[:, 0] -= 1
        den, along = (g ** 2).sum(-1), (w * g).sum(-1) ** 2
        return along + den * rng.chisquare(d - 1, size) / d, den, along + den * (d - 1) / d
    return draw


@cache
def _positive_calibrated(d: int, m: int) -> Calibrated:
    num, den, conditional = _model(_positive_model(d, m), (1, d, m))
    return _calibrated(_ratio_of_means, num, den, reference=(conditional, den))


def test_a_certified_program_lies_in_the_limit_band_and_the_theorems():
    """The executed program of a certified graph at d = 2^14, m = 256, with rho, the sources and their use counts read
    from the guard. Statistic: the ratio of seed means of |W^T g|^2 / |g|^2; null: the exact model (`_positive_model`)
    and, at its two-sided critical value (level ALPHA), not below 1 nor above 1 + rho (P39's limit band; the model's
    value lies in it). Exact: the part outside x is chi^2 with SEEDS (d - 1) degrees (two-sided, level ALPHA). Each
    seed's ratio lies in the theorem's band at delta (one vector per use). The graph's parameter-gradient reading
    remains stated: its scaling counts alone cannot certify this execution's single position."""
    d, m = 2 ** 14, 256
    g = Graph()
    vocab, n, out = g.dim("vocab", base_size=8), g.dim("n", width=1, base_size=d), g.dim("out", base_size=m)
    g.loss(g.linear(g.linear(g.input("tok", vocab), n, "E"), out, "W"))
    chron = _chronology(g)
    assert chron.flipped == {"E": True, "W": False} and _discharged(g) == set()
    assert _carriers(g) == {"E"}
    stored = g.params["W"]
    rows, cols = (math.prod(dim.base_size for dim in dims) for dims in (stored.out_dims, stored.in_dims))
    rows, cols = (cols, rows) if chron.flipped["W"] else (rows, cols)
    band = chron.band(rows / cols, 1, DELTA, cols)
    runs = [_positive_terms(d, m, seed) for seed in range(SEEDS)]
    for seed, (num, den, _) in enumerate(runs):
        assert band[0] <= num / den <= band[1], seed
    outside = sum(run[2] for run in runs)
    assert _chi2_holds(outside, SEEDS * (d - 1)), (outside, SEEDS * (d - 1))
    model = _positive_calibrated(d, m)
    assert 1 <= model.truth - Z * model.truth_se and model.truth + Z * model.truth_se <= 1 + rows / cols, model
    ratio, se = map(float, _ratio_of_means(*_executed(lambda seed: runs[seed][:2], range(SEEDS))))
    assert _conforms(ratio, se, model), (ratio, se, model)
    assert 1 - model.critical * se <= ratio <= 1 + rows / cols + model.critical * se, (ratio, se, model)


def _expert_terms(batched: bool, ratio: int, seed: int) -> tuple[float, float]:
    """`_experts` executed by `GraphModel` at n = 16 ratio, G = 2 ratio, quadratic loss: E's output gradient (expand's
    or the broadcast backward's sum of the members' W_g^T g_g) and its CLT size sum_g s^2 fan-in |g_g|^2."""
    g = _experts(batched, 1)
    d = derive_for(g, SGD, INIT)
    torch.manual_seed(seed)
    model = GraphModel(g, d, parameterize(d, SGD), Shape({"vocab": 8, "n": 16, "experts": 2}, {"width": ratio}, {}))
    (y,), record = model.double().forward(torch.tensor([[seed % 8]]), record=True, retain_grad=True)
    y.pow(2).sum().div(2).backward()
    W = model.used_parameter(next(op for op in g.ops if op.output.name == "W"), 0).detach()
    clt = W.pow(2).mean().item() * W.shape[-1] * record["W"][0].grad.pow(2).sum().item()
    return record["E"][0].grad.pow(2).sum().item(), clt


def _expert_model(ratio: int):
    """Scale-free in |x| and s (both cancel per draw; s^2 = 1/n here): in a basis with x^ first, a_g = |W_g x^|^2 ~
    chi^2_n / n and sum_g W_g^T W_g x = |x| (sum_g a_g x^ + sum_g a_g^1/2 z_g), z_g ~ N(0, I_{n-1} / n) independent,
    whose norm^2 is sum a_g K / n (K ~ chi^2_{n-1}); s^2 is the mean of the stored squares, sum a_g + (K + J) / n over
    G n^2 (J ~ chi^2 with (G - 1)(n - 1) + G (n - 1)^2 degrees). Num, den carry |x|^2 ~ chi^2_n."""
    n, G = 16 * ratio, 2 * ratio

    def draw(rng, size):
        a = rng.chisquare(n, (size, G)).sum(-1) / n
        k = rng.chisquare(n - 1, size)
        s2 = (a + (k + rng.chisquare((G - 1) * (n - 1) + G * (n - 1) ** 2, size)) / n) / (G * n * n)
        x2 = rng.chisquare(n, size)
        return x2 * (a ** 2 + a * k / n), s2 * n * x2 * a
    return draw


@cache
def _expert_calibrated() -> tuple[Calibrated, Calibrated, Calibrated]:
    """The model at ratios 2 and 8 and their paired growth."""
    small, large = (_model(_expert_model(ratio), (2, ratio)) for ratio in (2, 8))
    return (_calibrated(_ratio_of_means, *small), _calibrated(_ratio_of_means, *large),
            _calibrated(_paired_difference, large, small))


def test_a_growing_copy_sum_leaves_every_band_executed():
    """Negative control (`_experts`, G growing with n): both spellings execute the same program, whose input gradient
    over its CLT size grows with G (model: sum_g a_g + K / n, about G + 1), past the per-vector band's 1 + rho = 2.
    Statistics: the ratio of seed means at G = 4 (n = 32) and 16 (n = 128), each conforming to `_expert_model`, the
    first rejecting the null "at most 2"; the difference large - small (disjoint seeds, paired se) rejecting "at most
    0". Critical values from the model, each check at level ALPHA. The guard keeps the init reading stated on E."""
    found = []
    for ratio, seeds in ((2, range(SEEDS)), (8, range(SEEDS, 2 * SEEDS))):
        spellings = [_executed(lambda seed: _expert_terms(batched, ratio, seed), seeds) for batched in (False, True)]
        for broadcast, batched in zip(spellings[0], spellings[1]):
            assert torch.allclose(broadcast, batched, rtol=1e-12)
        found.append(spellings[1])
    small_model, large_model, growth_model = _expert_calibrated()
    for terms, model in zip(found, (small_model, large_model)):
        ratio, se = map(float, _ratio_of_means(*terms))
        assert _conforms(ratio, se, model), (ratio, se, model)
    small, small_se = map(float, _ratio_of_means(*found[0]))
    assert small - small_model.critical * small_se > 2, (small, small_se, small_model)
    growth, se = map(float, _paired_difference(found[1], found[0]))
    assert _conforms(growth, se, growth_model), (growth, se, growth_model)
    assert growth - growth_model.critical * se > 0, (growth, se, growth_model)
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


@cache
def _transposed_forward_calibrated(n: int) -> Calibrated:
    """Exact: S e, S^T S e and S (e - v / 3) all lie in B's leading 2 x 2 block (Golub-Kahan from e,
    `test_backward_chronology._bidiagonal`)."""
    def draw(rng, size):
        B, start = _bidiagonal(n, 2, size, rng), _start(n, 2, size)
        w = start - start @ B.mT @ B / 3
        return (w @ B.mT).pow(2).sum((-2, -1)).numpy() / n, w.pow(2).sum((-2, -1)).numpy() / n
    return _calibrated(_ratio_of_means, *_model(draw, (3, n)))


def _transposed_forward_graph() -> Graph:
    g = Graph()
    n = g.dim("n", width=1)
    u = g.linear(g.input("e", n, encoding="dense"), n, "S")
    g.loss(g.linear(u, n, "St", shared="S", parameter_transpose=True))
    return g


def test_a_transposed_forward_transposed_program_leaves_the_band_and_stays_stated():
    """Out of order (S, S^T forward, then S in the reverse pass) the backward ratio falls below the ordered lower end
    1 (limit (rho + 1) / (rho^2 + 3 rho + 1) = 2/5 at rho = 1). Statistic: the ratio of seed means at n = 256, 512,
    conforming to the exact bidiagonal model and rejecting the null "at least 1" (critical values from the model,
    level ALPHA each). The guard refuses S and the engine states the init reading on S's gradient."""
    for n in (256, 512):
        ratio, se = map(float, _ratio_of_means(*_executed(lambda seed: _transposed_forward_terms(n, seed),
                                                            range(SEEDS))))
        model = _transposed_forward_calibrated(n)
        assert _conforms(ratio, se, model), (n, ratio, se, model)
        assert ratio + model.critical * se < 1, (n, ratio, se, model)
    assert "S" not in _certified(_transposed_forward_graph())
    assert "S" in _carriers(_transposed_forward_graph())


def test_two_uses_of_a_source_on_one_tensor_keep_the_statement():
    """tok -> E -> x, W x twice (a shared use) summed into the loss: W is ordered and certified, but its two transposed
    vectors add at x's gradient (a two-copy sum, cancelled by opposite gradients), so neither use is discharged."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    x = g.linear(g.input("tok", vocab), n, "E")
    g.loss(g.add(g.act(g.linear(x, n, "W"), "tanh"), g.linear(x, n, "W2", shared="W")))
    assert _certified(g)["W"] is False
    assert _discharged(g) == set()
    assert _carriers(g) == {"E"}


def _mixed_copies(members: bool) -> Graph:
    """tok -> E -> mix into K = 2 (n/16)^1/2 weighted copies (zero-init gate weights) -> W per copy (shared, or one
    member each) -> tanh -> loss: the mix's backward sums the copies' W^T g (break-it 2)."""
    g = Graph()
    vocab, n, one = g.dim("vocab"), g.dim("n", width=1), g.dim("one", base_size=1)
    k = g.dim("k", base_size=2, width=Fraction(1, 2))
    tok = g.input("tok", vocab)
    w = g.act(g.linear(tok, (one, k), "P", zero_init=True), "sigmoid", "w")
    out = g.mix(w, g.linear(tok, (one, n), "E"), one, "out")
    g.loss(g.act(g.grouped(out, k, n, "W") if members else g.linear(out, n, "W", over=(n,)), "tanh"))
    return g


@pytest.mark.parametrize("members", [False, True])
def test_weighted_copies_by_a_mix_keep_the_statement(members):
    """A mix with targets copies its values (`Mix.backward_copies`): W after it is not discharged, E keeps the
    statement, as for the expand spelling."""
    assert _discharged(_mixed_copies(members)) == set()
    assert "E" in _carriers(_mixed_copies(members))


def test_one_tensor_read_twice_by_an_op_keeps_the_statement():
    """concat([x, x]) then W: W's transposed vector is summed over the two copies of x."""
    g = Graph()
    vocab, n, two = g.dim("vocab"), g.dim("n", width=1), g.dim("two", base_size=2, width=1)
    x = g.linear(g.input("tok", vocab), n, "E")
    g.loss(g.act(g.linear(g.concat([x, x], (two,), "xx"), n, "W"), "tanh"))
    assert _certified(g)["W"] is False
    assert _discharged(g) == set()
    assert _carriers(g) == {"E"}


def _opposite_uses() -> Graph:
    """x = E tok, W x and W (-x) read out (break-it 3): x's gradient is W^T (g_a - g_b), the sum of two transposed
    vectors of one source on different tensors."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    x = g.linear(g.input("tok", vocab), n, "E")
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


def _opposite_model(n: int):
    """grad_x = W^T delta / n^1/2, delta = softmax(a) - softmax(-a) a function of a = |x| w / n^1/2 only (w = W x^ ~
    N(0, I_n), independent of W P_x^perp): n |grad_x|^2 = (w . delta)^2 + |delta|^2 chi^2_{n-1} exactly (|x|^2 ~
    chi^2_n, label 0 by exchangeability); the softmaxes of the n-wide w are simulated."""
    def draw(rng, size):
        w = rng.standard_normal((size, n))
        delta, clt = _cancelling_fan_out(np.sqrt(rng.chisquare(n, size) / n), w)
        return ((w * delta).sum(-1) ** 2 + (delta ** 2).sum(-1) * rng.chisquare(n - 1, size)) / n, clt
    return draw


@cache
def _falling_calibrated(model, key: int, small: int, large: int,
                        seeds: int) -> tuple[Calibrated, Calibrated, Calibrated]:
    """``model`` (`_opposite_model`, `_gather_model`; stream ``key``) at two widths and their paired fall small -
    large."""
    draws = [_model(model(size), (key, size), seeds) for size in (small, large)]
    return (*(_calibrated(_ratio_of_means, *pair) for pair in draws), _calibrated(_paired_difference, *draws))


def _check_falls(terms, model, key: int, small: int, large: int, seeds: int) -> None:
    """The ratio of ``seeds`` means at ``small`` and ``large`` (disjoint seeds) conforming to ``model``; at ``large`` it
    rejects the null "at least 1" (the limit band's lower end), and the paired fall small - large rejects "at most 0".
    Critical values from the model, level ALPHA each."""
    found = [_executed(lambda seed: terms(size, seed), drawn)
             for size, drawn in ((small, range(seeds)), (large, range(seeds, 2 * seeds)))]
    *ratios, fall = _falling_calibrated(model, key, small, large, seeds)
    for size, pair, calibrated in zip((small, large), found, ratios):
        ratio, se = map(float, _ratio_of_means(*pair))
        assert _conforms(ratio, se, calibrated), (size, ratio, se, calibrated)
    ratio, se = map(float, _ratio_of_means(*found[1]))
    assert ratio + ratios[1].critical * se < 1, (large, ratio, se, ratios[1])
    drop, se = map(float, _paired_difference(*found))
    assert _conforms(drop, se, fall), (drop, se, fall)
    assert drop - fall.critical * se > 0, (drop, se, fall)


def test_two_transposed_vectors_of_one_source_summed_at_a_fan_in_keep_the_statement():
    """Both uses are certified and each W^T g is in its band, but their sum at x cancels: its ratio to the CLT size
    falls with width below the band (`_check_falls`, exact model `_opposite_model`; |delta|^2 is O(1/n) there). The
    fan-in at x keeps the init reading stated on E."""
    _check_falls(_opposite_terms, _opposite_model, 4, 64, 256, OPPOSITE_SEEDS)
    assert _certified(_opposite_uses())["W"] is False
    assert _discharged(_opposite_uses()) == set()
    assert _carriers(_opposite_uses()) == {"E"}


def _shared_opposite(readout: str) -> Graph:
    """`_opposite_uses` spelled by parameter sharing: x1 = E tok and x2 = E tok (shared), W x1 and
    W (-x2) read out to ``readout`` ("n" or a fixed "vocab"): no tensor fan-in, but E's gradient accumulates
    W^T g_a - W^T g_b."""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=8), g.dim("n", width=1)
    out = n if readout == "n" else vocab
    tok = g.input("tok", vocab)
    x1, x2 = g.linear(tok, n, "E"), g.linear(tok, n, "E2", shared="E")
    g.loss(g.linear(x1, out, "W"))
    g.loss(g.linear(g.scale(x2, Mono(), "neg", base_factor=-1.0), out, "W2", shared="W"))
    return g


def _accumulation(kind: str, shared: bool) -> Graph:
    """Independent certified readouts feeding P's stored gradient; no tensor-gradient fan-in on those paths."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    if kind == "depth_tied":
        stream = g.stream(g.input("data", n, encoding="dense"), "stream", depth=HALF)
        x = g.linear(g.input("tok", vocab), n, "P")
        g.loss(g.residual(stream, g.linear(x, n, "R1"), "res"))
        if shared:
            g.tie_depth("P")
        return g
    if kind == "gain":
        tok = g.input("tok", vocab)
        x1, x2 = (g.linear(tok, n, name) for name in ("E1", "E2"))
        y1 = g.gain(x1, "P", (n,))
        y2 = g.gain(x2, "P2", (n,), param_name="P" if shared else None)
    else:
        x1, x2 = (g.input(name, n, encoding="dense") for name in ("data1", "data2"))
        y1 = g.linear(x1, n, "P")
        y2 = g.linear(x2, n, "P2", shared="P" if shared else None,
                      parameter_transpose=kind == "transposed")
    g.loss(g.linear(y1, n, "R1"))
    g.loss(g.linear(y2, n, "R2"))
    return g


@pytest.mark.parametrize("kind", ["linear", "transposed", "gain", "depth_tied"])
def test_a_shared_parameter_gradient_is_never_certified_as_a_sum(kind):
    """Every accumulated term has an ordered source, including independent sources. A sum certificate is additionally
    required: sharing, transposed reuse and depth tying keep RBI on P, with no bridge. The untied twin still sums
    positions within one operation, so it also keeps the reading."""
    for shared in (False, True):
        g = _accumulation(kind, shared)
        chron = _chronology(g)
        readers = [op for op in g.ops if op.output.name in {"R1", "R2"}]
        assert all(op.param.name in chron.flipped for op in readers)
        assert all(not chronology.ordered(chron, op) for op in readers)
        outputs = {op.output.name for op in g.ops if op.param is not None and op.param.name == "P"}
        assert outputs <= chron.summed
        assert "P" in _carriers(g)
        assert "P" not in _carriers(g, stated=TRANSPOSE_PROGRAM_BRIDGE)


def _shared_terms(n: int, seed: int, readout: str) -> tuple[float, float]:
    """`_shared_opposite` executed at one token: |grad E|^2 and the two contributions' CLT size. Fixed vocabulary:
    W is 8 x n with std 1/n (E entries order one); square readout: W is n x n with std 1/sqrt(n)."""
    gen = torch.Generator().manual_seed(seed)
    rows, std = (n, 1 / math.sqrt(n)) if readout == "n" else (8, 1 / n)
    W = torch.randn(rows, n, generator=gen, dtype=torch.float64, requires_grad=True)
    E = torch.randn(8, n, generator=gen, dtype=torch.float64).T.contiguous().requires_grad_()
    tok = torch.nn.functional.one_hot(torch.tensor([0]), 8).to(torch.float64)
    a = torch_ops.linear(torch_ops.embedding(tok, E), W, 1, 1, std)
    b = torch_ops.linear(-torch_ops.embedding(tok, E), W, 1, 1, std)
    a.retain_grad()
    b.retain_grad()
    label = torch.tensor([seed % rows])
    (torch.nn.functional.cross_entropy(a, label) + torch.nn.functional.cross_entropy(b, label)).backward()
    return float(E.grad.pow(2).sum()), n * std ** 2 * float(a.grad.pow(2).sum() + b.grad.pow(2).sum())


def _shared_readout_model(n: int):
    """Fixed-vocab `_shared_terms`: a = |x| w/n, w ~ N(0, I_8), |x|^2 ~ chi^2_n. Conditional on x and w,
    n^2 |grad E|^2 = (w . delta)^2 + |delta|^2 chi^2_{n-1}, delta = softmax(a) - softmax(-a). CLT size = clt/n.
    Thus numerator is Theta(n^-2), denominator Theta(n^-1); their ratio vanishes as 1/n."""
    def draw(rng, size):
        w = rng.standard_normal((size, 8))
        delta, clt = _cancelling_fan_out(np.sqrt(rng.chisquare(n, size)) / n, w)
        return ((w * delta).sum(-1) ** 2 + (delta ** 2).sum(-1) * rng.chisquare(n - 1, size)) / n ** 2, clt / n
    return draw


def _position_accumulation() -> Graph:
    """One dense-input use per parameter; implicit batch/positions can still cancel E's stored gradient."""
    g = Graph()
    one, n, vocab = g.dim("one", base_size=1), g.dim("n", width=1), g.dim("vocab", base_size=8)
    g.loss(g.linear(g.linear(g.input("u", one, encoding="dense"), n, "E"), vocab, "W"))
    return g


def test_one_parameter_use_does_not_certify_a_single_batch_or_position():
    g = _position_accumulation()
    chron = _chronology(g)
    assert chron.flipped["W"] is False
    assert "E" in chron.summed
    assert _discharged(g) == set()
    assert _carriers(g) == {"E"}
    assert _carriers(g, stated=TRANSPOSE_PROGRAM_BRIDGE) == set()
    # Freezing E removes its stored gradient, leaving the certified per-vector read of W.
    g.freeze("E")
    assert "E" not in _chronology(g).summed
    assert _discharged(g) == {"W"}


def _position_terms(n: int, seed: int, axis: str) -> tuple[float, float]:
    """`_position_accumulation` at u = (+1, -1) over sequence or batch, one linear call per parameter. Mean CE with
    identical labels gives grad E = W^T (softmax(a) - softmax(-a)) / 2, W's effective std 1/n, a = W E[:, 0]."""
    gen = torch.Generator().manual_seed(seed)
    W = torch.randn(8, n, generator=gen, dtype=torch.float64, requires_grad=True)
    E = torch.randn(n, 1, generator=gen, dtype=torch.float64, requires_grad=True)
    u = torch.tensor([1.0, -1.0], dtype=torch.float64).reshape((1, 2, 1) if axis == "sequence" else (2, 1, 1))
    logits = torch_ops.linear(torch_ops.linear(u, E, 1, 1), W, 1, 1, 1 / n)
    logits.retain_grad()
    loss_fn([logits], torch.full(u.shape[:-1], seed % 8, dtype=torch.long)).backward()
    return float(E.grad.pow(2).sum()), float(logits.grad.pow(2).sum()) / n


@pytest.mark.parametrize("axis", ["sequence", "batch"])
def test_one_parameter_use_accumulating_opposite_positions_keeps_the_statement_executed(axis):
    """The dense +/- input executes one E and one W use with no fan-out or feature contraction. The exact reduced
    model is `_shared_readout_model`, both terms divided by four by the mean loss (ratios unchanged): the numerator
    is Theta(n^-2), denominator Theta(n^-1). Model-calibrated checks reject the per-vector band and a non-falling
    ratio; the engine must keep RBI on E instead of replacing it with the bridge."""
    _check_falls(lambda n, seed: _position_terms(n, seed, axis), _shared_readout_model, 6, 64, 256, SHARED_SEEDS)
    g = _position_accumulation()
    assert _certified(g)["W"] is False
    assert _discharged(g) == set()
    assert _carriers(g) == {"E"}
    assert _carriers(g, stated=TRANSPOSE_PROGRAM_BRIDGE) == set()


@pytest.mark.parametrize("readout", ["n", "vocab"])
def test_a_shared_parameter_accumulating_opposite_transposed_vectors_keeps_the_statement(readout):
    """E's gradient sums its two uses' output gradients (`Primitive.param_activation`): W^T g_a - W^T g_b, the
    fan-in control's sum. Both readout shapes execute their own graph with an exact reduced model: square
    `_opposite_model`, fixed-vocab `_shared_readout_model`. Neither readout is discharged; E keeps the init reading."""
    model, key, seeds = (_opposite_model, 4, OPPOSITE_SEEDS) if readout == "n" else (
        _shared_readout_model, 6, SHARED_SEEDS)
    _check_falls(lambda n, seed: _shared_terms(n, seed, readout), model, key, 64, 256, seeds)
    g = _shared_opposite(readout)
    assert _certified(g)["W"] is False
    assert _discharged(g) == set()
    assert _carriers(g) == {"E"}
    assert _carriers(g, stated=TRANSPOSE_PROGRAM_BRIDGE) == set()


def _repeated_gather() -> Graph:
    """x = E tok at two positions, position 0 gathered twice, the copy at position 1 negated (RoPE at base 1, position
    scale pi), read out by W (break-it 4): the gather's backward adds W^T g_0 and W^T g_1 at x's position 0."""
    g = Graph(seq=Mono())
    vocab, n = g.dim("vocab", base_size=8), g.dim("n", width=1, base_size=16)
    xs = g.slice(g.linear(g.input("tok", vocab), n, "E"), (n,), "xs", position_index=(1, (0, 0)))
    g.loss(g.linear(g.rope(xs, "r", n, base=1.0, position_scale=math.pi), vocab, "W"))
    return g


@cache
def _gather_derived() -> tuple[Graph, object, object]:
    g = _repeated_gather()
    d = derive_for(g, SGD, INIT)
    return g, d, parameterize(d, SGD)


def _gather_model_at(ratio: int) -> GraphModel:
    """A fresh draw of `_repeated_gather`'s engine init at ``ratio`` from torch's global stream."""
    return GraphModel(*_gather_derived(), Shape({"vocab": 8, "n": 16}, {"width": ratio}, {})).double()


def _gather_terms(ratio: int, seed: int) -> tuple[float, float]:
    """`_repeated_gather` through `GraphModel` at the engine's SGD init, cross-entropy at one label: |grad x_0|^2 and
    W's CLT size s^2 fan_in |g|^2."""
    torch.manual_seed(seed)
    model = _gather_model_at(ratio)
    (y,), rec = model.forward(torch.tensor([[seed % 8, (seed + 3) % 8]]), record=True, retain_grad=True)
    loss_fn([y], torch.tensor([[seed % 8, seed % 8]])).backward()
    W = model.used_parameter(next(op for op in model.graph.ops if op.output.name == "W"), 0).detach()
    return (float(rec["E"][0].grad[0, 0].pow(2).sum()),
            W.pow(2).mean().item() * W.shape[-1] * float(rec["W"][0].grad.pow(2).sum()))


def _gather_model(ratio: int):
    """At the engine's init stds (`weight_std`: x_0 entries sigma, W's tau, 8 x n): logits t w and -t w, t = |x_0| ~
    sigma chi_n, w = W x^_0 ~ N(0, tau^2 I_8); grad x_0 = W^T delta with |.|^2 = (w . delta)^2 + tau^2 |delta|^2 K, and
    s^2 = (|w|^2 + tau^2 (K + J)) / 8 n (K ~ chi^2_{n-1}, J ~ chi^2_{7 (n - 1)}), exactly; the loss's mean over the
    two positions cancels in the ratio."""
    model = _gather_model_at(ratio)
    sigma, tau = (weight_std(next(op for op in model.graph.ops if op.output.name == name), model.ctx)
                  for name in ("E", "W"))
    n = 16 * ratio

    def draw(rng, size):
        w = tau * rng.standard_normal((size, 8))
        delta, clt = _cancelling_fan_out(sigma * np.sqrt(rng.chisquare(n, size)), w)
        k, j = rng.chisquare(n - 1, size), rng.chisquare(7 * (n - 1), size)
        s2 = ((w ** 2).sum(-1) + tau ** 2 * (k + j)) / (8 * n)
        return (w * delta).sum(-1) ** 2 + tau ** 2 * (delta ** 2).sum(-1) * k, s2 * n * clt
    return draw


def test_a_repeated_gather_upstream_keeps_the_statement():
    """A fixed position map that may repeat (here a gather of one position twice) sums the positions' W^T g: they
    cancel, the ratio to the CLT size falling with width below the band (`_check_falls`, exact model `_gather_model`):
    W's use, a fixed-fan-out readout, is not discharged and its init reading stays stated."""
    _check_falls(_gather_terms, _gather_model, 5, 2, 64, GATHER_SEEDS)
    assert _certified(_repeated_gather())["W"] is False
    assert _discharged(_repeated_gather()) == set()
    assert _carriers(_repeated_gather()) == {"E"}
    assert _carriers(_repeated_gather(), stated=TRANSPOSE_PROGRAM_BRIDGE) == set()


def _readout() -> Graph:
    """tok -> E -> x -> W (n -> 8 vocab) -> loss: W^T g has a fixed fan-out."""
    g = Graph()
    vocab, n = g.dim("vocab", base_size=8), g.dim("n", width=1)
    g.loss(g.linear(g.linear(g.input("tok", vocab), n, "E"), vocab, "W"))
    return g


def test_a_fixed_fan_out_readout_reads_its_backward_like_any_linear():
    """claims.LINEAR_BACKWARD_RANDOM's reading of W^T g rests on g's dependence on W0, whatever the fan-out: certified
    (rho -> 0), but E's position accumulation keeps the init reading stated, as well as the trained reading."""
    assert _certified(_readout()) == {"E": True, "W": False}
    assert _discharged(_readout()) == set()
    assert _carriers(_readout()) == {"E"}
    assert _carriers(_readout(), stated=TRANSPOSE_PROGRAM_BRIDGE) == set()
    assert _carriers(_readout(), Assumptions(), TRAINED_RANDOM_BACKWARD_INDEPENDENCE) == {"E"}


GUARDED = {"mlp": M.mlp, "transformer": M.transformer, "tied": _tied, "reuse": _reuse,
           "reuse_detached": lambda: _reuse(detach=True), "chain": _chain, "gather": _repeated_gather,
           "readout": _readout, "crossed": lambda: _crossed(cycle=False), "cycle": lambda: _crossed(cycle=True)}


@pytest.mark.parametrize("make", GUARDED.values(), ids=GUARDED.keys())
def test_stored_gradient_readings_do_not_use_per_vector_chronology(make, monkeypatch):
    """Per-vector certificates have no sum lemma and cannot change a parameter's reported readings."""
    held = _carriers(make())
    assert held

    def no_sum_certificate(*args, **kwargs):
        pytest.fail("parameter assumptions must not consult per-vector chronology")

    monkeypatch.setattr(chronology, "analyse", no_sum_certificate)
    assert _carriers(make()) == held
    assert _carriers(make(), stated=TRANSPOSE_PROGRAM_BRIDGE) == set()


@pytest.mark.parametrize("gain", ["scalar", "per_feature", "one_of_two_axes", "both_axes"])
def test_a_scalar_gain_upstream_keeps_the_statement(gain):
    """tok -> E -> tanh -> gain -> W_h -> tanh -> loss (break-it 5). A scalar gain's gradient <h, W_h^T g> sums the
    transposed vector's coordinates along its Z-dot direction (measured by break-it 5: n, not n^1/2): W_h is not
    discharged. A per-feature gain sums nothing over features, but still sums batch/positions. On (n, n) features a
    gain over one axis sums over the other (dims counted with multiplicity). Freezing the upstream parameters
    isolates this feature contraction: only the gains covering every feature axis then allow a per-vector use."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    features = (n, n) if gain in {"one_of_two_axes", "both_axes"} else (n,)
    gain_dims = () if gain == "scalar" else features if gain == "both_axes" else (n,)
    h = g.act(g.linear(g.input("tok", vocab), features, "E"), "tanh", "h")
    g.loss(g.act(g.linear(g.gain(h, "alpha", gain_dims), features, "W_h"), "tanh", "y"))
    summed = gain in {"scalar", "one_of_two_axes"}
    assert _certified(g)["W_h"] is False
    assert _discharged(g) == set()
    assert "alpha" in _carriers(g)
    assert "alpha" not in _carriers(g, stated=TRANSPOSE_PROGRAM_BRIDGE)
    g.freeze("E")
    g.freeze("alpha")
    assert _discharged(g) == (set() if summed else {"W_h"})
