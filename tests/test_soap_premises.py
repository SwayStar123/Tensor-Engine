"""SOAP's flat reading states its premises and its roundoff crossover (`SPECTRUM_SIZED_EPS`, `DAMPING_ABOVE_ROUNDOFF`,
`EIGENBASIS_DIAGONAL_GRADIENT`)."""
from tensor_engine import Graph, Mono, derive_for
from tensor_engine.calculus import DAMPING_ABOVE_ROUNDOFF, EIGENBASIS_DIAGONAL_GRADIENT, Chain, Kronecker, Rotated
from tensor_engine.model_zoo.models import mlp
import pytest

pytestmark = pytest.mark.on_change("tensor_engine/solve.py", "tensor_engine/rules.py", "tensor_engine/onset.py",
                                   "tensor_engine/calculus.py", "tensor_engine/primitives/",
                                   "tensor_engine/gradient_spectrum.py")


def test_the_engine_reports_the_flat_readings_premises_and_roundoff_crossover():
    """Where SOAP's flat reading rests on its premises the derivation states them per parameter, and its change rows
    carry `DAMPING_ABOVE_ROUNDOFF`'s width crossover, undetermined (holds below an unknown ratio) wherever the counted
    rank grows; a fixed counted rank (a fixed fan, rank one) has none. Shampoo states the eigenbasis premise, not the roundoff
    one (its inverse roots normalise no rotated coordinate)."""
    graph = mlp()
    d = derive_for(graph, Chain(Rotated()))
    roundoff = {key: [c for c in found if c.claim == DAMPING_ABOVE_ROUNDOFF.name] for key, found in d.crossovers.items()}
    assert {EIGENBASIS_DIAGONAL_GRADIENT, DAMPING_ABOVE_ROUNDOFF} <= set(d.param_stated["W_h1"])
    (crossing,) = roundoff["delta", "W_h1"]
    assert (crossing.axis, crossing.holds, crossing.crossover, crossing.max_ratio()) == ("width", "below", None, None)
    assert crossing.crossed_by(1.0, 2.0)
    assert not roundoff.get(("delta", "W_in"))      # its fixed input fan fixes the counted rank
    rank_one = derive_for(graph, Chain(Rotated(rank="one")))      # one rotated coordinate: a fixed floor
    assert DAMPING_ABOVE_ROUNDOFF in rank_one.param_stated["W_h1"]
    assert not any(c.claim == DAMPING_ABOVE_ROUNDOFF.name for found in rank_one.crossovers.values() for c in found)
    shampoo = derive_for(graph, Chain(Kronecker()))
    assert EIGENBASIS_DIAGONAL_GRADIENT in shampoo.param_stated["W_h1"]
    assert DAMPING_ABOVE_ROUNDOFF not in shampoo.stated
    assert not any(c.claim == DAMPING_ABOVE_ROUNDOFF.name for found in shampoo.crossovers.values() for c in found)


def test_a_lookups_roundoff_crossover_reads_its_gradients_rank():
    """A lookup use reads one column (fan-in 0), but the gradient SOAP eigendecomposes has the rank of the rows a step
    reads: here min(vocab, uses) = width rows over a width fan-out, so the lookup's change row carries
    `DAMPING_ABOVE_ROUNDOFF`'s width crossover like the dense layer's (master read the use's fan-in: rank exponent 0)."""
    g = Graph(uses=Mono.of(width=1))
    n = g.dim("hidden", width=1)
    x = g.linear(g.input("tokens", g.dim("vocab", width=1)), n, "embed")
    g.loss(g.linear(g.act(g.linear(x, n, "W_h"), "relu", name="h"), g.dim("out"), "W_out"))
    d = derive_for(g, Chain(Rotated()))
    for use in ("embed", "W_h"):
        (crossing,) = [c for c in d.crossovers.get(("delta", use), ())
                       if c.claim == DAMPING_ABOVE_ROUNDOFF.name and c.tensor == use]     # its own, not upstream's
        assert (crossing.axis, crossing.holds, crossing.crossover) == ("width", "below", None), use
