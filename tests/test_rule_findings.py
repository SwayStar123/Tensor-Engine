"""Decisions on the open rule findings (todo P2.13-15), as derivation checks: 5 positions sum and batch noise, 6 batch /
token eps, 7 concat part sizes (the numeric checks of sections 1-3 are in docs/findings_log.md, 2026-10-29; section 4's
derivation grid is `test_rule_findings_grid.py`)."""
from fractions import Fraction

import pytest

from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import ADAM, MUON, SGD, Graph, Mono, TrainingScale, derive_for, parameterize
from tensor_engine.assumptions import (CONTRACTED_CONCAT_AXIS, INPUT_PROPORTIONAL_UPDATE, PER_TOKEN_POSITIONS, Assumptions,
                                       GradientScale, NotMaximal)
from tensor_engine import rules as R
from tensor_engine.claims import GAIN_DELTA, LERP_DELTA
from tensor_engine.errors import DerivationError
from tensor_engine.calculus import Elementwise
from tensor_engine.exponents import mono_min
from tensor_engine.graph import Dim, Tensor
from tensor_engine.param_geometry import param_geometry
from tensor_engine.primitives.gain import Gain
from tensor_engine.primitives.lerp import Lerp
from tensor_engine.sde import schedule
from tests.cached import copied

pytestmark = [pytest.mark.usefixtures("one_thread"), pytest.mark.on_change("tensor_engine/solve.py",
                                                                           "tensor_engine/rules.py",
                                                                           "tensor_engine/onset.py",
                                                                           "tensor_engine/calculus.py",
                                                                           "tensor_engine/primitives/")]


@copied
def _derived(make, optimizer, args: tuple = (), training: TrainingScale | None = None,
             assumptions: Assumptions = Assumptions(), init_independent_of: tuple[str, ...] = ()):
    """(graph, derivation, rules) of ``make(*args)``, a fresh copy per call. Under a monkeypatched rule call
    ``_derived.__wrapped__`` (the cache would return the unpatched derivation)."""
    graph = make(*args)
    d = derive_for(graph, optimizer, assumptions, init_independent_of)
    return graph, d, parameterize(d, optimizer, training=training)


def _first_order(monkeypatch):
    """Gain and lerp deltas without their grown (second-order) terms: GAIN_DELTA / LERP_DELTA read without ``grown``."""
    monkeypatch.setattr(Gain, "delta", lambda self, op, xs, dxs, p, ctx: R._present(
        GAIN_DELTA, sigma=p.sigma, dx=dxs[0], mu=p.mu, x=xs[0]))
    monkeypatch.setattr(Lerp, "delta", lambda self, op, xs, dxs, p, ctx: R._present(
        LERP_DELTA, da=dxs[0], db=dxs[1], sigma=p.sigma, mu=p.mu, a=xs[0], b=xs[1]))


# ----- 5. positions sum and batch noise -------------------------------------------------------------------------------

WEAK = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
_DOMINANCE = WEAK.moments()[2]   # sde's two-moment dominance, the noise-count condition


def _positions_graph(positions: Mono = Mono.of(positions=1)) -> Graph:
    graph = Graph(positions=positions)
    n = graph.dim("hidden", width=1)
    h = graph.input("x", graph.dim("in"))
    h = graph.act(graph.linear(h, n, "W_in"), "relu", name="h0")
    h = graph.act(graph.linear(h, n, "W_h1"), "relu", name="h1")
    graph.loss(graph.linear(h, graph.dim("out"), "W_out"), CROSS_ENTROPY)
    return graph


def test_engine_eps_is_one_use_gradient_times_batch_noise():
    """eps = one use's gradient (rules.param_activation, the use-mean step's) at its smaller gradient scale (eps damps
    no step) x B^-1/2: the positions axis adds no sum factor (the readout's eps has none; the hidden weights' trained
    sqrt(positions), the readout's sign-diluted trained size, is above their init reading, the readout's init)."""
    _, derivation, rules = _derived(_positions_graph, ADAM, training=WEAK)
    init = _derived(_positions_graph, ADAM, training=WEAK, assumptions=Assumptions(gradient_scale=GradientScale.INIT))[1]
    readout = derivation.params["W_out"]
    assert readout.grad == init.params["W_out"].grad == Mono()
    assert rules["W_out"].eps == Mono.of(batch="-1/2")
    assert readout.mu.value({"width": 64, "positions": 4}) == 2 * readout.mu.value({"width": 64, "positions": 1})
    for name in ("W_in", "W_h1"):
        assert derivation.params[name].grad == readout.mu, name
        assert init.params[name].grad == readout.sigma, name
        assert rules[name].eps == mono_min([readout.mu, readout.sigma]) + Mono.of(batch="-1/2"), name
        assert rules[name].eps.get("positions") == 0, name


def test_parameterize_composes_sign_coherence_and_sde_factors():
    """Documents the composition `PER_TOKEN_POSITIONS` forbids: parameterize's lr is the sign-coherence lr
    (positions) times the SDE factor, so on a ray with positions grown with B both carry B^1/2. Held positions
    (ratio 1) leave every coefficient of every group equal to the graph without the axis: the SDE's sqrt(B) / n
    alone."""
    width = _derived(_positions_graph, ADAM)[2]
    pos_rules = _derived(_positions_graph, ADAM, training=WEAK)[2]
    sde_lr = schedule(Elementwise(), WEAK).lr
    assert sde_lr == Mono.of(batch="1/2", tokens="-1/2")
    for name, rule in pos_rules.items():
        assert rule.lr == width[name].lr + sde_lr, name
    held_ray = {"batch": 1, "width": 2}
    assert pos_rules["W_out"].lr.at(held_ray) == (sde_lr + Mono.of(width=-1)).at(held_ray)
    assert all(_DOMINANCE in r.assumes and PER_TOKEN_POSITIONS in r.assumes for r in pos_rules.values())
    plain = _derived(_positions_graph, ADAM, (Mono(),), training=WEAK)[2]
    assert all(_DOMINANCE in r.assumes and PER_TOKEN_POSITIONS not in r.assumes for r in plain.values())
    assert all(PER_TOKEN_POSITIONS not in r.assumes for r in width.values())
    coefficients = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")
    for p in (1 / 16, 4):
        for name, rule in pos_rules.items():
            for c in coefficients:
                held = getattr(rule, c).value({"width": 1, "positions": 1, "batch": p, "tokens": 1})
                assert held == getattr(plain[name], c).value({"width": 1, "batch": p, "tokens": 1}), (name, c)


@pytest.mark.parametrize("axis", ["batch", "tokens"])
def test_positions_grown_by_the_training_scale_are_refused(axis):
    """Only literal axis sharing is caught (positions naming batch / tokens); positions = seq with seq growing B is
    not visible in the IR and stays a stated assumption (`PER_TOKEN_POSITIONS`)."""
    d = derive_for(_positions_graph(Mono.of(**{axis: 1})), ADAM)
    with pytest.raises(ValueError, match="per token"):
        parameterize(d, ADAM, training=WEAK)
    parameterize(d, ADAM)


# ----- 6. batch/token eps vs Complete(d)P -----------------------------------------------------------------------------

def test_engine_eps_is_root_v_in_both_regimes():
    """eps follows the root second moment b: sigma B^-1/2 noise-dominated, |A| signal-dominated (on the iso-horizon
    family A ~ D^-1/2 at A / sigma = 100). The paper's difference: tests/test_batch_duration.py."""
    ranges = (("batch", 16, 64), ("tokens", 4096, 16384))
    noisy = schedule(Elementwise(), WEAK)
    signal_scale = TrainingScale(WEAK.mean_gradient, axis_ranges=ranges, mean_noise_ratio=100)
    signal = schedule(Elementwise(), signal_scale)
    assert noisy.eps == Mono.of(batch="-1/2")
    assert signal.eps == signal_scale.mean_gradient


# ----- 7. concat part sizes -------------------------------------------------------------------------------------------

def _concat_graph(c_axes: dict, frozen: str | None) -> Graph:
    """loss(W_out cat(relu(W_h x), W_c t)): a width part h next to a part c of size ``c_axes``."""
    g = Graph()
    d_in, d_out = g.dim("in"), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in, encoding="dense"), g.dim("h", width=1), "W_h"), "relu", name="hh")
    c = g.linear(g.input("t", d_in, encoding="dense"), g.dim("c", **c_axes), "W_c")
    g.loss(g.linear(g.concat([h, c], (g.dim("cat", width=1),), "y"), d_out, "W_out"), CROSS_ENTROPY)
    if frozen is not None:
        g.freeze(frozen)
    return g


def _consumer_response(optimizer):
    """The column response (`Optimizer.column_response`) of the concat graph's consumer W_out under ``optimizer``."""
    graph = _concat_graph({}, None)
    return optimizer.column_response(graph.params["W_out"], param_geometry(graph)["W_out"])


def test_concat_training_backward_states_the_input_proportional_update_only_where_undecided():
    """The training backward's term reads an input-proportional consumer update: a consumer with a declared column
    response (`Optimizer.column_response`: SGD 1, attained; Adam 0, below it) decides it, and nothing is stated; one
    with none (Muon, whose whitening depends on its rank) leaves `INPUT_PROPORTIONAL_UPDATE` stated. The init reading
    and a positions concat (no column normalisation over the parts) state nothing."""
    graph = _concat_graph({}, None)
    g = Graph(positions=Mono.of(positions=1))
    x = g.input("x", g.dim("in"), encoding="dense")
    n = g.dim("h", width=1)
    parts = [g.act(g.linear(x, n, f"W_{i}"), "relu", name=f"h{i}") for i in range(2)]
    g.loss(g.linear(g.concat(parts, (n,), "y", along="positions"), g.dim("out"), "W_out"))
    for optimizer in (SGD, ADAM, MUON):
        d = derive_for(graph, optimizer)
        assert (INPUT_PROPORTIONAL_UPDATE in d.stated) == (_consumer_response(optimizer) is None)
        init = derive_for(graph, optimizer, Assumptions(gradient_scale=GradientScale.INIT))
        assert INPUT_PROPORTIONAL_UPDATE not in init.stated
        assert INPUT_PROPORTIONAL_UPDATE not in derive_for(g, optimizer).stated


def test_a_consumer_without_a_declared_response_keeps_the_statement():
    """Muon's whitening depends on the update's rank: its consumer declares no column response, so the concat's reading
    stays `INPUT_PROPORTIONAL_UPDATE`, stated, and no gap is reported for it."""
    assert _consumer_response(MUON) is None
    d = derive_for(_concat_graph({}, "W_h"), MUON, init_independent_of=("depth",))
    assert INPUT_PROPORTIONAL_UPDATE in d.stated
    assert not [i for i in d.issues if isinstance(i, NotMaximal) and "feature concat" in i]


def _diluted_concat() -> tuple[Graph, Tensor, Dim]:
    """cat(n^-1/2 x, W_c t): a width part held at RMS n^-1/2 (whatever its readers) next to a fixed trained part c,
    and the out dim, with no reader yet."""
    g = Graph()
    d_in, d_out = g.dim("in"), g.dim("out")
    h = g.scale(g.input("x", g.dim("h", width=1), encoding="dense"), Mono.of(width=Fraction(-1, 2)), name="hh")
    c = g.linear(g.input("t", d_in, encoding="dense"), g.dim("c"), "W_c")
    return g, g.concat([h, c], (g.dim("cat", width=1),), "y"), d_out


def test_a_loss_on_the_concat_keeps_the_statement():
    """A path from the concat to the loss through no matrix: no consumer builds those slices (the loss sets them), so
    the reading is not decided and stays stated, with no gap reported."""
    g, y, _ = _diluted_concat()
    g.loss(y, CROSS_ENTROPY)
    for optimizer in (SGD, ADAM):
        d = derive_for(g, optimizer)
        assert INPUT_PROPORTIONAL_UPDATE in d.stated
        assert not [i for i in d.issues if isinstance(i, NotMaximal) and "feature concat" in i]


def test_a_shared_input_proportional_consumer_keeps_the_statement():
    """W reads two concats (cat(x1, t1 + theta), cat(n^-1/2 h2, t2)): under SGD its columns sum both uses' inputs, so
    they are not proportional to either concat's (one SGD step leaves theta's next gradient n^-1/2, above the n^-1 the
    reading gives): undecided, stated. Under Adam each entry is normalised on its own, alike for any uses: decided."""
    g = Graph()
    n, k, out, cat = g.dim("h", width=1), g.dim("c"), g.dim("out"), g.dim("cat", width=1)
    half = Mono.of(width=Fraction(-1, 2))
    a = g.concat([g.input("x1", n, encoding="dense"), g.bias(g.input("t1", k, encoding="dense"), "theta")],
                 (cat,), "a")
    h2 = g.linear(g.input("x2", n, encoding="dense"), n, "W_2", scale=half)
    b = g.concat([h2, g.input("t2", k, encoding="dense")], (cat,), "b")
    g.loss(g.add(g.linear(a, out, "W", scale=half), g.linear(b, out, "head", shared="W")))
    g.freeze("W_2")
    for optimizer in (SGD, ADAM):
        assert (INPUT_PROPORTIONAL_UPDATE in derive_for(g, optimizer).stated) == (optimizer is SGD)


def test_a_positions_concat_states_no_joined_axis_premise():
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    a, b = g.linear(x, d, "W_a"), g.linear(x, d, "W_b")
    g.loss(g.linear(g.concat([a, b], (d,), "cat", along="positions"), g.dim("one", base_size=1), "head"))
    derived = derive_for(g, SGD, init_independent_of=("depth",))
    assert CONTRACTED_CONCAT_AXIS not in derived.stated


def test_concat_dim_must_carry_the_parts_leading_order():
    """The joined dim's size must be the leading order of the parts' sum: a mismatch (the downstream fan-in would
    read another size than the rule's total) and parts on incomparable axes (no single power law) are refused."""
    g = Graph()
    x = g.input("x", g.dim("in"), encoding="dense")
    h, c, k = (g.linear(x, g.dim(name, **axes), f"W_{name}")
               for name, axes in (("h", {"width": 1}), ("c", {"heads": 1}), ("k", {})))
    with pytest.raises(ValueError, match=r"cat scales as 1, but the sum of the parts' extents \(n, 1\) as n"):
        g.concat([h, k], (g.dim("cat"),), "y")
    with pytest.raises(DerivationError, match=r"no part dominates the size \(n, heads\)"):
        g.concat([h, c], (g.dim("cat2", width=1),), "z")
    assert g.concat([h, k], (g.dim("cat3", width=1),), "w").producer.attrs["axis"].name == "cat3"
