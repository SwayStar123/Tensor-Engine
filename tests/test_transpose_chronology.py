"""The per-use chronology guard (`chronology`, P51 Theorem 1A, claims.TRANSPOSE_EVENT_PROGRAM): which sources it
certifies, hypothesis by hypothesis, and whether the init reading of `random backward independence` is discharged at
the uses it reads. Each graph that passes has a twin just outside one hypothesis that keeps the statement. Executed
checks run the shipped ops (float64 `torch_ops`, torch autograd): a certified program's backward ratio inside the
theorem's band at the claim's constants, and a transposed-forward-transposed program whose ratio leaves the ordered
band (the tied embedding / unembedding control is `test_backward_chronology`'s).
"""
from __future__ import annotations

import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import Assumptions, Graph, Mono, chronology, claims, derive_for, provenance, torch_ops
from tensor_engine.assumptions import RANDOM_BACKWARD_INDEPENDENCE, TRAINED_RANDOM_BACKWARD_INDEPENDENCE
from tensor_engine.calculus import SGD
from tensor_engine.model_zoo import models as M
from tensor_engine.norm_ball import NormBall
from tensor_engine.torch_model import loss_fn

INIT = Assumptions(gradient_scale="init")
SEEDS = 8
SIGMAS = 4                  # two-sided ~6e-5 per check for a ratio of seed means (`test_backward_chronology`)
DELTA = 0.05                # the theorem's failure probability at the executed positive check


def _certified(graph: Graph) -> dict[str, bool]:
    """The guard's certified sources -> orientation, on the graph `derive_for` derives at init gradients."""
    d = derive_for(graph, SGD, INIT)
    reads = provenance.backward_reads(d.graph, d.assumptions, d.scales)
    return dict(chronology.analyse(d.graph, {op.output.name: frozenset(f) for op, f in reads.items()}).flipped)


def _carriers(graph: Graph, assumptions: Assumptions = INIT, stated=RANDOM_BACKWARD_INDEPENDENCE) -> set[str]:
    return {name for name, found in derive_for(graph, SGD, assumptions).param_stated.items() if stated in found}


def _chain(width_out: int = 1, uses: Mono | None = None, zero_init: bool = False, seq: Mono = Mono()) -> Graph:
    """tok -> E -> W -> tanh -> loss: W^T g is read on E's gradient. ``width_out``: W's fan-out exponent (fan-in n),
    ``uses``: W's vectors per use, ``seq``: the sequence's positions."""
    g = Graph(seq=seq)
    vocab, n, m = g.dim("vocab"), g.dim("n", width=1), g.dim("m", width=width_out)
    g.loss(g.act(g.linear(g.linear(g.input("tok", vocab), n, "E"), m, "W", uses=uses, zero_init=zero_init), "tanh"))
    return g


# ----- (b) chronology over the complete init forward + loss + reverse pass ------------------------------------------

def test_ordinary_untied_networks_are_certified_and_discharge_the_init_reading():
    """Every matrix of an MLP and of an unrolled untied transformer is used forward, then transposed in the reverse
    pass: all certified (a fixed-fan-in input map in its transposed orientation), the init reading discharged on every
    parameter, the trained one stated."""
    for graph in (M.mlp(), M.transformer()):
        matrices = {name for name, p in graph.params.items() if p.is_matrix}
        assert _certified(graph).keys() == matrices
        assert _carriers(graph) == set()
        assert _carriers(graph, Assumptions(), TRAINED_RANDOM_BACKWARD_INDEPENDENCE)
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
    removes that reverse use: W x precedes W^T y and the reverse W^T g, so W is certified and E's reading discharged;
    the trained reading stays stated either way."""
    assert "W" not in _certified(_reuse())
    assert "E" in _carriers(_reuse())
    assert _certified(_reuse(detach=True))["W"] is False
    assert "E" not in _carriers(_reuse(detach=True))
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
    the cycle both are certified in that orientation and the readings are discharged."""
    certified = _certified(_crossed(cycle=False))
    assert certified["A"] is True and certified["B"] is True
    assert _carriers(_crossed(cycle=False)) == set()
    assert not {"A", "B"} & _certified(_crossed(cycle=True)).keys()
    assert _carriers(_crossed(cycle=True)) == {"A", "B"}


def _block(depth: Mono, tied: bool, transposed: bool = False) -> Graph:
    """tok -> embed -> a residual stream of ``depth`` blocks writing tanh(W h) (``transposed``: then W^T of it) ->
    zero-init readout. ``tied``: one W at every layer (a recurrence)."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("n", width=1)
    h = g.stream(g.linear(g.input("tok", vocab), n, "embed"), "stream", depth=depth)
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
    assert "embed" not in _carriers(_block(half, tied=True))
    assert "W" not in _certified(_block(full, tied=True))
    assert "embed" in _carriers(_block(full, tied=True))
    assert _certified(_block(full, tied=False))["W"] is False
    assert "W" not in _certified(_block(own, tied=False))
    assert "W" not in _certified(_block(half, tied=True, transposed=True))


# ----- (a) source identity, counted access and the init law ----------------------------------------------------------

def test_packed_rows_read_by_one_use_are_one_source():
    """A fused projection to 3 n rows sliced into three parts is one source used once forward and once transposed."""
    g = Graph()
    vocab, n, packed = g.dim("vocab"), g.dim("n", width=1), g.dim("packed", width=1, base_size=3)
    y = g.linear(g.linear(g.input("tok", vocab), n, "E"), packed, "W")
    parts = [g.slice(y, (n,), f"part{i}", {0: (Fraction(i, 3), Fraction(i + 1, 3))}) for i in range(3)]
    g.loss(g.act(g.add(g.add(parts[0], parts[1]), parts[2]), "tanh"))
    assert _certified(g)["W"] is False
    assert "E" not in _carriers(g)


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
    assert _carriers(_columns(ball=False)) == set()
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
    assert _carriers(frozen) == set()


# ----- (c), (d) the caps and the ray condition -------------------------------------------------------------------------

@pytest.mark.parametrize("width_out, certified", [(1, True), (0, True), (2, False)])
def test_a_fan_ratio_growing_with_width_is_not_certified(width_out, certified):
    """rho = fan-out / fan-in must not grow: a fixed or proportional fan-out passes, n^2 rows over n columns does not
    (and the other orientation has W^T g before W x)."""
    assert ("W" in _certified(_chain(width_out))) is certified
    assert ("E" in _carriers(_chain(width_out))) is (not certified and width_out > 0)


@pytest.mark.parametrize("uses, certified", [(Mono.of(width=Fraction(1, 2)), True), (Mono.of(width=1), False)])
def test_a_use_count_growing_as_fast_as_the_fan_in_is_not_certified(uses, certified):
    assert ("W" in _certified(_chain(uses=uses))) is certified
    assert ("E" in _carriers(_chain(uses=uses))) is not certified


@pytest.mark.parametrize("seq, certified", [(Mono.of(width=Fraction(1, 2)), True), (Mono.of(width=1), False)])
def test_a_sequence_as_long_as_the_fan_in_is_not_certified(seq, certified):
    """A use applies its matrix at every position: the sequence bounds its vectors from above where the declared use
    count does not grow."""
    assert ("W" in _certified(_chain(seq=seq))) is certified
    assert ("E" in _carriers(_chain(seq=seq))) is not certified


def test_one_large_count_drops_every_source_it_outgrows():
    """u is a max over the certified sources: a second source with fan-in n^1/2 is dropped once W's count reaches it,
    while W itself, at fan-in n, stays."""
    g = Graph()
    vocab, n, small = g.dim("vocab"), g.dim("n", width=1), g.dim("small", width=Fraction(1, 2))
    x = g.act(g.linear(g.linear(g.input("tok", vocab), small, "E"), small, "S"), "tanh")
    g.loss(g.act(g.linear(g.linear(x, n, "P"), n, "W", uses=Mono.of(width=Fraction(3, 4))), "tanh"))
    certified = _certified(g)
    assert "W" in certified and "S" not in certified


# ----- executed through the shipped ops --------------------------------------------------------------------------------

def _positive_ratio(d: int, m: int, seed: int) -> float:
    """tok -> E (one-hot column) -> W (m x d, N(0, 1/d)) -> cross-entropy (`torch_model.loss_fn`): R / (rho Q) =
    |W^T g|^2 / |g|^2 at W's backward."""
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
    return float(x.grad.pow(2).sum() / logits.grad.pow(2).sum())


def test_a_certified_program_lies_in_the_theorem_band():
    """The executed program of a certified graph (E and W certified, one vector per use) at d = 2^17, m = 256: each
    seed's ratio lies in the band [1 - eps, 1 + rho + eps] the claim's constants give at M = 2 sources, delta 0.05."""
    d, m = 2 ** 17, 256
    g = Graph()
    vocab, n, out = g.dim("vocab", base_size=8), g.dim("n", width=1, base_size=d), g.dim("out", base_size=m)
    g.loss(g.linear(g.linear(g.input("tok", vocab), n, "E"), out, "W"))
    assert _certified(g) == {"E": True, "W": False}
    assert _carriers(g) == set()
    lower, upper = claims.TRANSPOSE_EVENT_PROGRAM.evaluate(rho=m / d, counts=(1, 1), sources=2, delta=DELTA, d=d)
    for seed in range(4):
        assert lower <= _positive_ratio(d, m, seed) <= upper, seed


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
    against 1 is checked, by SIGMAS standard errors of the ratio of seed means). The guard refuses S and the engine
    states the init reading on S's gradient."""
    for n in (256, 512):
        pairs = [_transposed_forward_terms(n, seed) for seed in range(SEEDS)]
        num, den = (sum(v) / SEEDS for v in zip(*pairs))
        ratio = num / den
        residuals = [a - ratio * b for a, b in pairs]
        mean = sum(residuals) / SEEDS
        se = math.sqrt(sum((r - mean) ** 2 for r in residuals) / (SEEDS - 1) / SEEDS) / den
        assert ratio + SIGMAS * se < 1, (n, ratio, se)
    assert "S" not in _certified(_transposed_forward_graph())
    assert "S" in _carriers(_transposed_forward_graph())
