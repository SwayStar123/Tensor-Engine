"""Scalar-map boundary: kernel context, auxiliary reads, exact coefficients and the missing-core fallback."""
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import ADAM, Graph, core, derive_for, entrywise_cones, rule_memo
from tensor_engine.defn import entrywise, mask, scalar, term
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE
from tensor_engine.jets import Jet
from tensor_engine.objectives import MSE
from tensor_engine.primitives import of
from tensor_engine.uniform_value import ZERO_VALUE
from tests.plants.premise_violations import model


def test_without_core_an_unchecked_echo_never_admits_the_stream_rules(monkeypatch):
    graph = model(written=True, residue=False)
    monkeypatch.setattr(core, "_LIB", None)
    with rule_memo.scope(fresh=True), pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
        derive_for(graph, ADAM)


def test_without_core_a_rejoining_path_keeps_the_uncancelled_premise(monkeypatch):
    g = Graph()
    h = g.linear(g.input("x", g.dim("d"), encoding="dense"), g.dim("h", width=1), "W")
    y = g.add(g.act(h, "relu"), g.scale(h, ONE, base_factor=-1))
    g.loss(g.linear(y, g.dim("o"), "head"), MSE)
    monkeypatch.setattr(core, "_LIB", None)
    with rule_memo.scope(fresh=True):
        d = derive_for(g, ADAM)
    assert any(s.name == entrywise_cones.UNCANCELLED_PATHS.name and h.name in s.at for s in d.stated)


@pytest.mark.parametrize("leaf", [term.Const, term.Buf])
def test_an_opaque_context_read_can_use_the_output_factor_again(leaf):
    from tensor_engine.defn.run import interpret
    g = Graph()
    op = g.scale(g.input("x", g.dim("d"), encoding="dense"), ONE).producer
    x = term.Input((term.B,), 0)
    scaled = term.co("mul", x, term.Fac())
    out = term.co("mul", scaled, leaf((), lambda ctx: torch.tensor(ctx.factor(op))))

    def run(f):
        ctx = SimpleNamespace(factor=lambda _: f, dtype=torch.float64)
        return interpret(term.Defn(out), op, [torch.ones(2)], None, ctx)

    assert torch.equal(run(2), 4 * run(1))
    assert not entrywise.program(op, out).output_factor
    assert entrywise.program(op, term.co("mul", scaled, term.Const((), 2.0))).output_factor


def test_series_reads_the_cores_coefficients_and_first_nonzero_pullback(tmp_path, monkeypatch):
    log = tmp_path / "series"
    monkeypatch.setenv("TE_CORE_LOG", str(log))
    core.clear_cache()                  # the series request reaches the library, so the log holds it
    entrywise._reply.cache_clear()
    g = Graph()
    x = g.input("x", g.dim("d"), encoding="dense")
    square = g.mul(x, x).producer
    act = g.act(square.output, "tanh").producer
    y = of(square).jet(square, [Jet.source(), Jet.source()])
    z = of(act).jet(act, [y])
    # tanh(u²) = u² - u⁶/3 + O(u¹⁰).
    assert z.value[2] == 1 and z.value[6] == Fraction(-1, 3)
    assert z.pullback[1] == 2 and z.pullback[5] == -2
    assert any(line.startswith("scalar.series ") and "\tok 1 " in line for line in log.read_text().splitlines())
    assert "TensorEngine.Core.ScalarMap.Series.compute_sound" in core.proved()["scalar.series"]


@pytest.mark.parametrize("place", ["eligibility", "differential"])
def test_auxiliary_draws_are_not_deterministic(place):
    draw = term.Draw((term.B,), mask.Inverted(per="example"))
    if place == "eligibility":
        out = term.red("max", (term.P,), term.Input((term.B, term.P), 0), first=draw)
    else:
        out = term.Param((term.B,), differential=draw)
    with pytest.raises(ValueError, match="draw law"):
        mask.channel(out, None)
    assert mask.channel(out, mask.Inverted) == mask.NOISE_CHANNEL["example"]


def test_uniform_offset_executes_with_the_declared_input_slot():
    g = Graph()
    d = g.dim("d")
    a, b = (g.input(k, d, encoding="dense") for k in ("a", "b"))
    op = g.add(a, b).producer
    out = term.co("add", term.Input((term.B,), 1), term.Const((), 0.25))
    definition = term.Defn(out, lambda xs, w, ctx: xs[1] + 0.25)
    result = scalar.uniform(op, definition, [None, ZERO_VALUE])
    assert result.exact == Fraction(1, 4) and all(x == 0.25 for x in result.executed)
