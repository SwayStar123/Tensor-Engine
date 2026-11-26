"""A floored normaliser (eps > 0, the dtype's machine eps, a clamp) is no scale symmetry: x . dF/dx = rho F(x) with
rho = eps / (m + eps). `Norm.exactly_scale_free` alone decides exactness; each consumer that needs it refuses a floored
norm, each that reads the symmetry approximately states `NORM_EPS_NEGLIGIBLE`, whatever else the norm states."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import ADAM, SGD, derive_for, exchange, parameterize, rescaling
from tensor_engine.assumptions import (BOUNDED_RADIAL_SHARE, DECAY_EQUILIBRIUM, DECAY_EQUILIBRIUM_TANGENT,
                                       LOSS_INVARIANT_PARAMETER, NORM_EPS_NEGLIGIBLE, Assumptions, Decision)
from tensor_engine.errors import LimitRefusal
from tensor_engine.exponents import ONE, Mono
from tensor_engine.graph import Graph
from tensor_engine.liveness import executed, liveness
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.onset import invariances, invariant_reliance
from tensor_engine.primitives import of
from tensor_engine.primitives.base import floor_bound
from tensor_engine.primitives.norm import Norm
from tensor_engine.provenance import gradient_premises
from tensor_engine.rescaling import gauges, scale_invariant
from tensor_engine.solve import rescalings, resolve_assumptions
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.tp import kappa
from tensor_engine.validate import SMALL_SIZES, _ratios_of, conformance, off

FLOORS = {"eps": dict(eps=1e-6), "machine eps": dict(default_eps=True), "tiny eps": dict(eps=1e-300)}
MLP = {"in": 16, "hidden": 32, "out": 8}


def _normed(gate: bool = False, **norm) -> Graph:
    """x -> W_in (-> a scalar gate) -> norm -> W_out: the loss sees W_in (and the gate) through the norm only."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("hidden", width=1), "W_in")
    h = g.gain(h, "gate", ()) if gate else h
    g.loss(g.linear(g.norm(h, "norm", **norm), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def _norm_op(graph):
    return next(op for op in graph.ops if op.output.name == "norm")


def test_a_floored_norm_states_no_premise_that_could_stand_in_for_exactness():
    assert Norm.assumes == (BOUNDED_RADIAL_SHARE,)


def test_only_an_eps_free_divisor_is_exactly_scale_free():
    exact = _norm_op(_normed(eps=0.0))
    assert Norm().exactly_scale_free(exact) and Norm().fixed_radius(exact) and not Norm().rescaling(exact).stated
    floors = {**FLOORS, "clamp": dict(kind="l2", clamp=True, gain=False)}
    for name, norm in floors.items():
        op = _norm_op(_normed(**norm))
        assert not Norm().exactly_scale_free(op) and not Norm().fixed_radius(op), name
        assert Norm().rescaling(op).stated == {0: (NORM_EPS_NEGLIGIBLE,)}, name
    assert Norm().unit_l2_over(_norm_op(_normed(kind="l2", gain=False, eps=0.0)))[1] == ()
    assert Norm().unit_l2_over(_norm_op(_normed(**floors["clamp"])))[1] == (NORM_EPS_NEGLIGIBLE,)


@pytest.mark.parametrize("floor", FLOORS)
def test_no_exact_consumer_reads_a_floored_norm_as_a_symmetry(floor):
    """The exact one-parameter gauge, the decay coherence it proves, the exchange's loss rescaling (`Rescalings.exact`;
    under a floor only `spanned`, resting on the statement) and the exact kinds: all hold at eps 0 and none under a
    floor."""
    for norm, exact in ((dict(eps=0.0), True), (FLOORS[floor], False)):
        graph = _normed(**norm)
        assert scale_invariant(graph, SGD) == ({"W_in"} if exact else set())
        (gauge,) = [g for g in gauges(graph, SGD) if g.params == ("W_in",)]
        assert gauge.stated == (() if exact else (NORM_EPS_NEGLIGIBLE,))
        d = derive_for(graph, SGD)
        rule = parameterize(d, SGD)["W_in"]
        proved = (DECAY_EQUILIBRIUM_TANGENT.name, Decision.DERIVED) in {(o.name, o.outcome) for o in rule.decided}
        assert proved is exact and (DECAY_EQUILIBRIUM in rule.assumes) is not exact
        shift = {"W_in": Mono.of(width=1)}
        laws = rescalings(d.graph)
        assert laws.spanned(shift) and laws.rests_on(shift) == (() if exact else (NORM_EPS_NEGLIGIBLE,))
        assert laws.exact(shift) is exact
        assert ("scale" in invariances(graph, exact=True).kinds["W_in"]) is exact
        assert "scale" in invariances(graph).kinds["W_in"]
        assert invariances(graph).relies["W_in"] == ({} if exact else {NORM_EPS_NEGLIGIBLE: None})


@pytest.mark.parametrize("eps", [0.0, 1e-6])
def test_the_exchange_refuses_a_rescaling_through_a_floored_norm(eps, monkeypatch):
    """`exchange._departure` on a move of W_in alone: refused as conditional under a floor; at eps 0 it passes that
    gate (and fails only the next: the point compared is the midpoint itself)."""
    d = derive_for(_normed(eps=eps), SGD)
    shift = {"W_in": Mono.of(width=1)}
    monkeypatch.setattr(exchange, "_moved_scales", lambda d, other: shift)
    why = exchange._departure(d, parameterize(d, SGD), rescalings(d.graph), d, SGD, SimpleNamespace(params=("W_in",)))
    unconditional = f"its move {shift} is no exact, stream-preserving, unconditional loss rescaling"
    assert why == (unconditional if eps else "W_in's rule is not the midpoint's moved by its rescaling")


@pytest.mark.parametrize("floor", FLOORS)
def test_a_gate_before_a_floored_norm_is_unstepped_by_a_statement_and_live_to_liveness(floor):
    """The gate's gradient is the radial share of the norm input's: zero at eps 0 (dead), rho-sized under a floor: read
    as zero under `NORM_EPS_NEGLIGIBLE` only (unstepped stating it; `liveness` reads exact invariances only, so live),
    and not projected out of the gauge analysis as exactly ignored."""
    for norm, exact in ((dict(eps=0.0), True), (FLOORS[floor], False)):
        graph = _normed(gate=True, **norm)
        rests = () if exact else (NORM_EPS_NEGLIGIBLE,)
        assert invariant_reliance(graph)["gate"] == rests
        assert derive_for(graph, ADAM).unstepped == {"gate": (LOSS_INVARIANT_PARAMETER, *rests)}
        model, inputs = executed(graph, {name: dim.base_size or 8 for name, dim in graph.dims.items()})
        live = liveness(model, inputs=inputs)
        if exact:
            assert not live.params["gate__0"].any()     # dead: an exact invariance
        else:
            assert live.params["gate__0"].all()         # live: `liveness` reads no premised invariance
        names, constraints, _, _ = rescaling._sweep(graph, ADAM)
        assert ("gate" in rescaling._projected(graph, names, constraints, ())[1]) is exact


def _floor_bound_gate() -> Graph:
    """`_normed(gate=True)` at declared base sizes, a fixed multiplier of base value 1e-4 before the gate: the norm's
    moment ~1e-8 sits below its eps 1e-6 at the base build (`primitives.base.floor_bound`)."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in", base_size=MLP["in"])), g.dim("hidden", base_size=MLP["hidden"], width=1),
                 "W_in")
    h = g.gain(g.scale(h, ONE, "scaled", base_factor=1e-4), "gate", ())
    g.loss(g.linear(g.norm(h, "norm", eps=1e-6), g.dim("out", base_size=MLP["out"]), "W_out"), CROSS_ENTROPY)
    return g


def test_a_floor_bound_norm_is_no_scale_symmetry_and_a_gate_before_it_is_stepped():
    """At or below its floor the norm passes the share rho ~ 0.99 of a rescaling (the control below): its rule gives
    no `SCALE` and pins its input, so nothing is read under `NORM_EPS_NEGLIGIBLE`: the gate is live and stepped, its
    exchange with W_in exact, and the measured width slopes of its output's gradient and change are the derived ones
    (its own gradient, one scalar's, has a derived row no six seeds resolve)."""
    graph = _floor_bound_gate()
    op = _norm_op(graph)
    rule = Norm().rescaling(op)
    assert floor_bound(op) and 0 not in rule.degrees and not rule.stated
    assert "scale" not in Norm().invariance(op, frozenset(), [frozenset()])[0]
    assert "gate" not in invariant_reliance(graph) and "scale" not in invariances(graph).kinds["gate"]
    d = derive_for(graph, ADAM)
    assert not d.unstepped and NORM_EPS_NEGLIGIBLE not in d.stated
    assert [(g.params, g.stated) for g in gauges(graph, ADAM) if "gate" in g.params] == [(("W_in", "gate"), ())]
    model, inputs = executed(graph, MLP)
    assert liveness(model, inputs=inputs).params["gate__0"].all()
    checks = {(c.quantity, c.name): c for c in conformance(graph, ADAM, "width", (1, 2, 4, 8), base=MLP, seeds=6)}
    assert ("param", "gate") in checks and not off([checks["grad", "gate"], checks["delta", "gate"]], SMALL_SIZES)


def test_the_executed_radial_derivative_of_a_floored_norm_is_rho_times_its_output():
    """Negative control, executed in float64 on the norm of a GraphModel whose input moment m ~ 1e-8 sits far below
    eps = 1e-6: z . dF/dz = rho F(z) with rho = eps / (m + eps) ~ 0.99 on every row, where a symmetry would give 0;
    the same op at eps 0 gives 0 to rounding."""
    from tests.test_norm_eps_dominance import _scaled_norm
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        d = derive_for(_scaled_norm(1e-4), ADAM)
        torch.manual_seed(0)
        model = GraphModel(d.graph, d, parameterize(d, ADAM), Shape(MLP, {"width": 1.0}, {}))
        model.tape = []
        with torch.no_grad():
            model(torch.randint(0, MLP["in"], (4, 4)))
        tape, model.tape = model.tape, None
    finally:
        torch.set_default_dtype(dtype)
    ((op, layer, (z,), _),) = [entry for entry in tape if entry[0].output.name == "norm"]
    w, ctx = model.used_parameter(op, layer), replace(model.ctx, training=True)

    def radial(op):
        return torch.autograd.functional.jvp(lambda x: of(op).run(op, [x], w, ctx), z, z)

    out, found = radial(op)
    rho = op.attrs["eps"] / (z.pow(2).mean(-1, keepdim=True) + op.attrs["eps"])
    assert z.dtype == torch.float64 and 0.98 < rho.min() and rho.max() < 0.995
    torch.testing.assert_close(found, rho * out, rtol=1e-12, atol=0)
    assert found.abs().max() > 0.9 * out.abs().max() > 0
    out, found = radial(replace(op, attrs={**op.attrs, "eps": 0.0}))
    assert found.abs().max() <= 1e-14 * out.abs().max()


def test_the_scale_cone_stops_only_at_an_exact_norm(monkeypatch):
    """W_out's gradient reads the norm's output scale: computed from nothing before an eps-free norm, and from the
    norm's input under a floor, whose premises (a marker on W_in's op) it then rests on (`gradient_premises`' cone)."""
    marker = replace(NORM_EPS_NEGLIGIBLE, name="marker")
    derivations = {eps: derive_for(_normed(eps=eps), ADAM) for eps in (0.0, 1e-6)}
    linear = type(of(derivations[0.0].graph.ops[0]))
    stated = linear.own_stated
    monkeypatch.setattr(linear, "own_stated", lambda self, op, assumptions=None: stated(self, op, assumptions) + (
        (marker,) if op.output.name == "W_in" else ()))
    found = {eps: gradient_premises(d.graph, d.assumptions, d.scales) for eps, d in derivations.items()}
    assert all(marker in premises["W_in"] for premises in found.values())
    assert marker not in found[0.0]["W_out"] and marker in found[1e-6]["W_out"]


@pytest.mark.parametrize("norm, refused", [(dict(eps=0.0), False), (dict(default_eps=True), True),
                                           (dict(eps=1e-6), True)], ids=["exact", "machine eps", "eps"])
def test_kappa_reads_a_fixed_radius_only_from_an_exact_norm(norm, refused):
    """b_perp reads d^2 ||z||^2 = 0 along W_in's step from the readout input's sphere: exact at eps 0 only; under any
    floor the radius moves with the input, so it is refused, not read as 0."""
    graph = _normed(**norm)
    d = derive_for(graph, ADAM)
    m = GraphModel(graph, d, parameterize(d, ADAM), Shape(MLP, _ratios_of({"width": 1.0}), {}))
    readout = graph.tensors[graph.loss_inputs[0].name].producer
    if refused:
        with pytest.raises(LimitRefusal, match="neither on a fixed sphere"):
            kappa._radial(m, "W_in", readout)
    else:
        assert kappa._radial(m, "W_in", readout) is False


@pytest.mark.parametrize("eps", [0.0, 1e-12])
def test_a_self_read_unit_key_is_exactly_unit_only_without_a_floor(eps):
    """theta = ||k||^2 = m / (m + eps): 1 exactly at eps 0 (the keys' gradient zero), else under the statement."""
    g = Graph(seq=Mono())
    dk, dv = g.dim("dk", width=1), g.dim("dv", width=1)
    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_x"), "h")
    k = g.norm(g.linear(h, (dk,), "W_k"), "k", gain=False, over=(dk,), kind="l2", eps=eps)
    o = g.delta_rule(k, k, g.linear(h, (dv,), "W_v"), None, None, "o")
    g.loss(g.linear(o, g.dim("out"), "W_out"), CROSS_ENTROPY)
    (issue,) = [i for i in of(o.producer).issues(o.producer, resolve_assumptions(g, Assumptions()))
                if "as its query with no write strength" in i]
    assert ("theta = ||k||^2 = 1, so" in issue and "gradient is zero" in issue) is (eps == 0)
    assert (f"under `{NORM_EPS_NEGLIGIBLE.name}`" in issue and "gradient is negligible" in issue) is (eps > 0)


def test_a_read_seen_up_to_its_scale_through_a_floored_norm_states_it():
    """mHC's collapse feeds a norm: its weights' gradient is read through a read the loss sees only up to a rescaling
    (`Mix.copy_backward`), exactly at eps 0, else under the statement the parameters upstream carry."""
    from tests.test_exact_arithmetic import _mhc_streams
    for exact in (False, True):
        graph = _mhc_streams()
        for op in graph.ops:
            if exact and op.kind == "norm":
                op.attrs["eps"] = 0.0
        collapse = graph.tensors["collapse"].producer
        rests = of(collapse).upstream_stated(collapse, SimpleNamespace(graph=graph), ADAM)
        assert "scale" in invariances(graph).kinds["collapse"]
        assert rests == (() if exact else (NORM_EPS_NEGLIGIBLE,))
