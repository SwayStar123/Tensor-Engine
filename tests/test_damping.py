"""`damping`: the per-step damped regime from the derivation's gradient series (retained init-scale term, built term)."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import replace
from fractions import Fraction
from importlib import import_module
from pkgutil import walk_packages
from types import SimpleNamespace

import pytest
import torch

import tensor_engine
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import (ADAFACTOR, ADAM, ADAM_MINI, LION, MUON, SGD, SHAMPOO, SHAMPOO2, SOAP, Chain, Elementwise, Graph,
                           Grafted, Kronecker, Rotated, Sphere, derive, derive_for, exponents, fixpoint, provenance, solve,
                           step_damping)
from tensor_engine.solve import evaluate_resolved
from tensor_engine.assumptions import (BUILT_DERIVATIVE_ORDER, BUILT_SHARE_BOUNDED, MOMENTUM_NONCANCELLATION,
                                      NESTED_BUILT_SHARE, Propagation, nested_share)
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.exponents import ONE, Mono
from tensor_engine.model_zoo.models import deep_transformer, gpt, hourglass, two_heads
from tensor_engine.onset import Overstep, orders, untrained
from tensor_engine.provenance import (BOUND_READ, CLIP_READ, PRE_FIXED_READ, RATIO_READ, UPPER_BOUND_READS,
                                      WHOLE_CHANGE_READ, capped_share)
from tensor_engine.param_geometry import param_geometry
from tensor_engine.step_damping import Estimate, _built_deficit, _gradient, _peak, damping
from tensor_engine.update_norms import Balanced, UnitRMS

from .step_order import step_order
from .tp_models import SHAMPOO2_EVERY_STEP, attention_graph, mlp_zero_readout

HALF = Mono.of(width=Fraction(1, 2))


def _report(graph, optimizer, steps=3):
    return damping(derive_for(graph, optimizer), optimizer, steps)


def test_damping_sizes_eps_for_its_optimizer_and_refuses_another_derivation():
    """A derivation made without an optimizer reads as the one derived for it (eps sized as `parameterize` does, not at
    the sizing gradient); one sized for another optimizer's steps or eps is refused."""
    bare, sized = damping(derive(deep_transformer()), ADAM), _report(deep_transformer(), ADAM)
    assert (bare.steps, bare.change) == (sized.steps, sized.change)
    with pytest.raises(ValueError, match="derive it again with derive_for"):
        damping(derive_for(deep_transformer(), SGD), ADAM)


def test_damping_reuses_exact_stream_solves_without_changing_the_report(monkeypatch):
    """A linear stream reaches the same fixed point in all three steps, with the exact solve forced after one sweep (the
    pass from no change not taken as confirmed, `solve._repeats`)."""
    graph = Graph()
    x = graph.input("x", graph.dim("in", width=1), encoding="dense")
    graph.loss(graph.stream(graph.linear(x, graph.dim("out", base_size=2), "W"), "stream", depth=ONE))
    d = derive_for(graph, ADAM)
    evaluate = step_damping.evaluate_with_shares

    def solve_early(*args):
        with monkeypatch.context() as patch:
            patch.setattr(solve, "SOLVE_AFTER", 1)
            patch.setattr(solve, "_repeats", lambda updated, stream_ops: False)
            return evaluate(*args)

    monkeypatch.setattr(step_damping, "evaluate_with_shares", solve_early)

    scope, observed = fixpoint.memoized, []

    @contextmanager
    def counted():
        with scope() as memo:
            yield
        observed.append(memo.hits)

    with monkeypatch.context() as patch:
        patch.setattr(fixpoint, "memoized", nullcontext)
        plain = damping(replace(d), ADAM)
    monkeypatch.setattr(fixpoint, "memoized", counted)
    cached = damping(replace(d), ADAM)

    assert cached == plain
    assert vars(cached.derivation) == vars(plain.derivation)
    assert cached.change[-1]["stream"] == Estimate(d.delta["stream"])
    assert observed and observed[0] > 0


def _exact_stream(writes):
    """Solve one certified channel from the same iterate with the given write rule."""
    def sweep(state, checking):
        x = state["stream"]["prop"]
        return SimpleNamespace(certified_map=True), None, None, {"stream": {"prop": x.max(writes(x))}}

    return solve._least_fixed_point(sweep, {"stream": {"prop": ONE}}, {("stream", "prop")})["stream"]["prop"]


def test_stream_memo_distinguishes_equations_at_the_same_floor(monkeypatch):
    """Dropping equation coefficients aliases two different fixed points at the same path and floor."""
    def solutions():
        return tuple(_exact_stream(lambda _: target) for target in (Mono.of(width=1), Mono.of(width=2)))

    with fixpoint.memoized():
        assert solutions() == (Mono.of(width=1), Mono.of(width=2))
    exact = fixpoint._memo_key
    monkeypatch.setattr(fixpoint, "_memo_key", lambda system, floor: exact(dict.fromkeys(system, ONE), floor))
    with fixpoint.memoized():
        assert solutions() == (Mono.of(width=1), Mono.of(width=1))


def test_stream_memo_replays_bound_notes_and_the_strict_jump():
    """Replay a two-ray jump or its named bound according to the active mode."""
    width, depth = Mono.of(width=1), Mono.of(depth=1)

    def writes(x):
        return (x + width - depth).min(width)

    def bound():
        with fixpoint.bounded() as raised, exponents.search_budget(10_000):
            return _exact_stream(writes), tuple(raised)

    def jump():
        with exponents.search_budget(10_000), pytest.raises(fixpoint.Jumps) as found:
            _exact_stream(writes)
        error = found.value
        return type(error), str(error), error.rays, error.values

    plain_bound, plain_jump = bound(), jump()
    value, notes = plain_bound
    assert value == width and len(notes) == 1
    assert notes[0].startswith("s[stream prop]: its group") and ":free" not in notes[0]
    with fixpoint.memoized() as memo:
        assert bound() == bound() == plain_bound
        assert jump() == jump() == plain_jump
        assert memo.hits == 2


@pytest.mark.parametrize("kind,witnesses", [
    (fixpoint.Diverges, {"ray": {"width": Fraction(1)}}),
    (fixpoint.Unsolved, {}),
    (exponents.NotUniform, {}),
    (exponents.ScaleTooComplex, {}),
])
def test_stream_memo_replays_refusal_type_message_and_witnesses(kind, witnesses, monkeypatch):
    """The stream memo reconstructs each refusal with its original message and any witness."""
    def refuse(system):
        raise kind("the system was refused", **witnesses)

    def solve_refusal():
        with pytest.raises(kind) as found:
            fixpoint._stream_solve({"x": ONE}, {"x": ONE})
        error = found.value
        return type(error), str(error), vars(error)

    monkeypatch.setattr(fixpoint, "least_fixed_point", refuse)
    fresh = solve_refusal()
    with fixpoint.memoized() as memo:
        assert solve_refusal() == solve_refusal() == fresh
    assert memo.hits == 1


@exponents.unmetered()
def test_stream_memo_replays_only_when_its_search_steps_fit(monkeypatch):
    """At the exact allowance a hit charges the recorded steps. A repeat with no allowance solves fresh."""
    system = {"x": Mono.of(width=1).max(Mono.of(depth=1))}
    floor = {("stream", "prop"): ONE}
    real, solved = fixpoint.least_fixed_point, []
    with exponents.search_budget(10_000):
        start = exponents._steps()
        expected = real(system)
        steps = exponents._steps() - start
    assert expected == system and steps > 0

    limit = 2 * steps
    with exponents.search_budget(limit):
        exponents._spend(limit)
        with pytest.raises(exponents.SearchExhausted) as fresh:
            real(system)

    def tracked(system):
        solved.append(system)
        return real(system)

    monkeypatch.setattr(fixpoint, "least_fixed_point", tracked)
    with fixpoint.memoized() as memo, exponents.search_budget(limit):
        start = exponents._steps()
        first = fixpoint._stream_solve(system, floor)
        assert exponents._steps() - start == steps
        second = fixpoint._stream_solve(system, floor)
        assert exponents._steps() - start == limit
        assert solved == [system]
        with pytest.raises(exponents.SearchExhausted) as exhausted:
            fixpoint._stream_solve(system, floor)
    assert first == second == expected
    assert type(exhausted.value) is type(fresh.value) and str(exhausted.value) == str(fresh.value)
    assert solved == [system, system]
    assert (memo.calls, memo.hits) == (3, 1)


@exponents.unmetered()
def test_a_claim_reading_charges_its_search_steps_whether_cached_or_not():
    """A `search_budget` reads a shared claim reading (`claims.core._reading`) as its computation, so what an earlier
    caller in the process cached changes no budget's outcome."""
    from tensor_engine.claims import CLAIMS
    from tensor_engine.claims.core import _evaluate
    n, depth = Mono.of(width=1), Mono.of(depth=1)
    inputs = {"update": ONE, "fan_in": n + depth, "rank": n.min(depth), "x": ONE, "cap": n}
    claim = CLAIMS["flat_update_action"]

    def charged(read) -> int:
        start = exponents._steps()
        read()
        return exponents._steps() - start
    computed = charged(lambda: _evaluate(claim, inputs))
    assert computed > 0 and [charged(lambda: claim.exponent(**inputs)) for _ in range(2)] == [computed] * 2


def test_stream_memo_accounts_for_solver_context():
    """Classify every module-level ContextVar in Tensor Engine for exact stream replay."""
    # The fixed-point solver receives the formed equations and uses scale arithmetic and cell feasibility.
    audited = {
        "_parametric_affine._feasibility_cache": "`mutable_lp_state_active` bypasses an enclosing feasibility cache.",
        "_parametric_affine._work_budget": "`mutable_lp_state_active` bypasses an active LP work budget.",
        "claims.core._ATTRIBUTION": "`rule_memo.must_run` bypasses an active claim attribution recorder.",
        "claims.core._COMPUTED": "The solver evaluates no claims. `Logs` forwards recorded claim computations.",
        "claims.core._GRADIENT_OF": "The solver calls no backward rules or `read_under`.",
        "claims.core._READS": "The solver reads no claims. `Logs.replayable` checks the claim-read scope.",
        "claims.core._REGIMES": "`rule_memo.must_run` bypasses backward regimes. `Logs` handles change regimes.",
        "claims.core._REQUIRING": "The solver reads no claims, so no requirement's (`claims.core.requiring`).",
        "claims.core._SHIFT": "`rule_memo.must_run` bypasses active claim shifts.",
        "claims.core._USED": "The solver reads no claims. `Logs` forwards recorded claim uses.",
        "defn.memo._current": "The solver reads no primitive's term definition or its structural facts.",
        "damped._SINK": "The solver executes no optimizer step: nothing records a damped quantity.",
        "exchange.exchange_orders": "Alias of `solve.exchange_orders`, used for exchange re-derivations.",
        "exponents._BUDGET": "`scale_context_key` keys the monomial budget.",
        "exponents._EXACT": "`scale_context_key` keys exact arithmetic mode.",
        "exponents._FREE": "`scale_context_key` keys the free axes.",
        "exponents._FREE_BUDGET": "`scale_context_key` keys the free-axis budget mode.",
        "exponents._MAX_HOOK": "`rule_memo.must_run` bypasses an active max hook.",
        "exponents._MESSAGE": "`scale_context_key` keys message mode.",
        "exponents._STEPS": "`scale_context_key` keys the budget message. Replay checks and charges the allowance.",
        "exponents._SWEPT": "`scale_context_key` keys the swept axes.",
        "fixpoint._BOUNDED": "`_memo_key` keys bounded mode. `_stream_solve` replays the appended notes.",
        "fixpoint._SOLVES": "`_stream_solve` selects the memo or bypasses it when the scope is absent.",
        "parametric_explore._work_budget": "Alias of the LP work budget checked by `mutable_lp_state_active`.",
        "primitives.base._FACT_READS": "The solver never enters `fact_producers`, so the recorder stays unset.",
        "primitives.base._PAIR_LAYOUT": "The solver walks no producer graph to lay out pair sources.",
        "primitives.base._PAIRWISE": "The solver walks no producer graph to read a pairwise layout.",
        "primitives.base._VISIBLE": "The solver walks no producer graph to compute visible keys.",
        "provenance._CEILINGS": "The solver reads no built shares or their ratio ceilings.",
        "provenance._memo": "The solver reads no graph provenance or initialization zero set.",
        "rule_memo._MEMO": "The solver calls no forward or delta rules.",
        "rule_memo._ONCE": "`_stream_solve` calls its own `OnceMemo` directly. The solver never calls `once`.",
        "rule_memo._POOL": "The solver does no interning of rule terms or logs through `_pooled`.",
        "rule_memo._TOKENS": "The solver never calls `token` to intern derivation assumptions.",
        "solve._PROBE": "The solver opens no crossover probe scopes for rule evaluation.",
        "solve._branch_requests": "The solver never runs the axis desiderata search that records branch requests.",
        "solve._deriving": "Only gates the missing-core warning to the outermost derivation; the solver derives none.",
        "solve._formal_axes": "The solver calls no formal build guards or `_proof`.",
        "solve._gradient_evaluators": "The solver neither evaluates graph gradients nor verifies their certificates.",
        "solve._SWEPT": "Only records the contexts `_sweep` returns. The solver runs no sweeps.",
        "solve._row_log": "The solver builds no graph-derived rows or rule logs.",
        "solve._solve_certificates": "Cell feasibility is `fixpoint._Margin`'s, outside the derivation certificates.",
        "solve._solve_log": "The solver never calls the logged lexicographic axis solver.",
        "solve._solve_memo": "The solver never calls the memoized derivation build or axis solver.",
        "solve.exchange_orders": "The solver does no averaging or selection of exchange orders in `_order_choices`.",
        "solve.probing": "The solver neither runs `_order_choices` probes nor logs their axis solves.",
        "torch_ops._chooser": "The solver executes no Torch top-k routing or selection.",
        "tp.series._WINDOW": "The solver uses scales and exact LPs without computing truncated series.",
    }
    prefix = f"{tensor_engine.__name__}."
    modules = [tensor_engine.__name__, *(info.name for info in walk_packages(tensor_engine.__path__, prefix))]
    observed = {
        f"{module}.{name}".removeprefix(prefix)
        for module in modules
        for name, value in vars(import_module(module)).items()
        if isinstance(value, ContextVar)
    }
    assert observed == set(audited)


def test_retained_attention_gradient_damps_the_first_step_only():
    """The first retained attention gradient falls short of the training one SGD's lr is sized by."""
    r = _report(attention_graph(scale_heads=False), SGD)
    assert r.damped == {"W_q": [1], "W_k": [1]}
    for p in ("W_q", "W_k"):
        first, second = r.steps[p][:2]
        assert (first.grad, first.built, first.deficit) == (Mono.of(width=Fraction(-3, 2)), False, HALF)
        assert (second.grad, second.built, second.deficit) == (Mono.of(width=-1), True, ONE)
        assert r.update(p, 1).value == r.derivation.params[p].mu - HALF
        assert r.update(p, 1).status == "exact"


@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
def test_an_eps_sized_at_the_retained_gradient_takes_the_full_first_step(optimizer):
    """A damped step's eps sits at its run's smallest gradient (`solve.size_eps`), here the retained one: no step is
    damped."""
    r = _report(attention_graph(scale_heads=False), optimizer)
    assert r.damped == {}
    for p in ("W_q", "W_k"):
        assert r.steps[p][0].grad == r.retained[p] == r.derivation.params[p].eps_gradient
        assert r.retained[p].strictly_below(r.training[p])


def test_damping_measures_from_the_gradient_the_lr_is_sized_by():
    """The reference is `Optimizer.step_gradient`: behind a zero-init readout W_r has no step-1 gradient (nothing
    retained); a normaliser makes its step-2 gradient (n^1/2) exceed its training one (1); SGD's lr is sized by that
    peak, so W_r's and embed's delayed steps fall n^1/2 short; Shampoo's falling step (degree -1) is sized by the
    training gradient, so with matched memory (its root refreshed every step) they are full. Reusing a root for 10
    steps (Shampoo2's default) its step is read at its window's largest gradient (the max |G| / eps bound): that upper
    reading over-steps at step 2's n^1/2, and the derivation is unsettled."""
    g = Graph()
    vocab, d, k = g.dim("vocab"), g.dim("d_model", width=1), g.dim("k")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    y = g.norm(g.linear(g.norm(h, "ln"), k, "W_r"), "ln_r")
    g.loss(g.linear(y, vocab, "unembed", zero_init=True))
    with pytest.raises(Overstep, match="W_r exceeds its steady bound"):
        orders(derive_for(g, SHAMPOO2), SHAMPOO2)
    (why,) = derive_for(g, SHAMPOO2).unsettled
    assert "a step over-steps in the damped recurrence" in why and "W_r" in why
    for optimizer, deficit in ((SGD, HALF), (SHAMPOO2_EVERY_STEP, ONE)):
        r = _report(g, optimizer)
        assert (r.retained["W_r"], r.training["W_r"]) == (None, ONE)
        assert optimizer.step_gradient(r.derivation.params["W_r"]) == (HALF if optimizer is SGD else ONE)
        for p in ("embed", "W_r"):
            assert [s.deficit for s in r.steps[p]] == [None, deficit, deficit], (optimizer.name, p)


def test_a_falling_step_at_an_init_gradient_below_the_training_one_is_damped_not_enlarged():
    """Shampoo2's matrices (degree -1) state `FALLING_STEP`, its Adam vectors and SGD / Adam do not. W_q's init gradient
    (n^-3/2) is below its training one (n^-1): the damping set at the training scale makes its first step n^1/2 smaller,
    not larger (degree +1 below the damping); W_v's equal gradients give the full step."""
    from tensor_engine.calculus import FALLING_STEP
    graph = attention_graph(scale_heads=False)
    r = _report(graph, SHAMPOO2, steps=1)
    matrices = {name for name, p in graph.params.items() if p.is_matrix}
    assert matrices and set(graph.params) - matrices
    assert {name for name, s in r.derivation.param_stated.items() if FALLING_STEP in s} == matrices
    for optimizer in (ADAM, SGD):
        d = derive_for(graph, optimizer)
        assert FALLING_STEP not in d.stated and not any(FALLING_STEP in s for s in d.param_stated.values())
    assert r.training["W_q"] - r.retained["W_q"] == HALF
    assert r.steps["W_q"][0].deficit == HALF and r.update("W_q", 1).value == r.derivation.params["W_q"].mu - HALF
    assert r.retained["W_v"] == r.training["W_v"] and r.steps["W_v"][0].deficit == ONE


def test_an_undamped_normaliser_takes_the_full_step():
    r = _report(attention_graph(scale_heads=False), LION)
    assert r.damped == {}
    assert r.steps["W_q"][0].grad == Mono.of(width=Fraction(-3, 2))


@pytest.mark.parametrize("optimizer, degree", [
    (SGD, 1), (ADAM, 1), (MUON, 1), (SHAMPOO, 1), (SOAP, 1),
    (Chain(UnitRMS()), 1), (Sphere(ADAM, step="raw"), 1),
    (LION, 0), (Chain(Balanced()), 0), (Chain(UnitRMS(by="actual")), 0), (Sphere(ADAM), 0),
    ])
def test_below_damping_homogeneity_composes(optimizer, degree):
    graph = attention_graph(scale_heads=False)
    w_q = graph.params["W_q"]
    derived = optimizer.below_damping_degree(w_q, param_geometry(graph)["W_q"])
    transform = optimizer.transform_for(w_q, param_geometry(graph)["W_q"])
    manifold = optimizer.manifold_for(w_q, param_geometry(graph)["W_q"])
    has_damping_rule = transform.eps(Mono.of(gradient=1), ONE, ONE) is not None
    assert derived == (degree if has_damping_rule and (manifold is None or manifold.step == "raw") else None)
    # an eps sits at its run's smallest gradient (`solve.size_eps`): only an undamped step growing with it falls short
    assert ("W_q" in _report(graph, optimizer).damped) is (derived is None and bool(degree))


def test_a_growing_damped_step_is_continuous_at_its_eps():
    """A step growing with the gradient (Kronecker powers 1/8: degree 1/2) whose eps sits below its sizing gradient
    (`onset._time_step`): at the eps its damped and undamped orders meet; below it the step falls at the below-damping
    degree from there, not from the sizing gradient."""
    optimizer = Chain(Kronecker("1/8", "1/8"))
    graph = attention_graph(scale_heads=False)
    p, geometry = graph.params["W_q"], param_geometry(graph)["W_q"]
    degree, damped = optimizer.noise_powers(p, geometry)[0], optimizer.below_damping_degree(p, geometry)
    assert 0 < degree != damped
    mu, training, eps_at = Mono.of(width=-1), Mono.of(width=-1), Mono.of(width=Fraction(-3, 2))

    def step(g, at):
        return step_order(optimizer, p, geometry, mu, g, training, at)
    assert step(eps_at, eps_at) == step(eps_at, None)
    g = Mono.of(width=-2)
    assert step(g, eps_at) == step(eps_at, None) + (g - eps_at) * damped


@pytest.mark.parametrize("optimizer", [ADAM, SGD, LION, ADAFACTOR, ADAM_MINI, MUON, SHAMPOO, SOAP, Chain(UnitRMS()),
                                        Chain(Balanced()), Chain(UnitRMS(by="actual")),
                                        Chain(Kronecker()), Chain(Rotated()), Sphere(ADAM),
                                        Sphere(ADAM, step="raw")])
def test_executed_transform_has_its_declared_below_damping_degree(optimizer):
    graph = attention_graph(scale_heads=False)
    parameter = graph.params["W_q"]
    geometry = param_geometry(graph)["W_q"]
    transform = optimizer.transform_for(parameter, geometry)
    degree = optimizer.below_damping_degree(parameter, geometry)
    if degree is None:
        degree = transform.entry(Mono.of(gradient=1), ONE, ONE).get("gradient")
    manifold = optimizer.manifold_for(parameter, geometry)
    if manifold is not None and manifold.step == "normalized":
        degree = 0
    gradient = torch.arange(1, 21, dtype=torch.float64).reshape(4, 5) * 1e-12

    def later_step(scale):
        state = {}
        transform.execute(scale * gradient, state, 1, (0.9, 0.99), 1e-3)
        update = transform.execute(scale * gradient.flip(0), state, 2, (0.9, 0.99), 1e-3)
        if manifold is not None and manifold.step == "normalized":
            update = update / update.norm()
        return update.norm()

    base = later_step(1)
    for scale in (0.125, 0.5):
        assert later_step(scale) / base == pytest.approx(scale ** degree, rel=2e-3, abs=2e-3)


def test_unexecuted_transform_is_rejected():
    transform = Grafted(Elementwise(), Kronecker(block=(ONE, ONE)))
    assert not transform.executable
    with pytest.raises(UnsupportedMeasurementError, match="no torch execution for transform"):
        transform.execute(torch.ones(4, 5), {}, 1, (0.9, 0.99), 1e-3)


def test_damping_reports_its_assumptions_on_the_derivation():
    result = _report(attention_graph(scale_heads=False), ADAM)
    assert BUILT_DERIVATIVE_ORDER in result.derivation.stated
    assert MOMENTUM_NONCANCELLATION in result.derivation.stated


def _one_slot_pool(graph, x, d, name):
    """A pool of one slot a block: its weights are 1, so no first-order change reaches it through its logits
    (`Pool.gradient_order`: undetermined)."""
    logits = graph.linear(x, d, f"{name}_z")
    return graph.pool(graph.linear(x, d, f"{name}_v"), logits, graph.dim(f"{name}_block", base_size=1), name)


def test_an_undetermined_derivative_order_leaves_the_step_undetermined():
    graph = Graph()
    d = graph.dim("d", width=1)
    h = graph.linear(graph.input("x", graph.dim("feats")), d, "W")
    graph.loss(graph.linear(_one_slot_pool(graph, h, d, "pooled"), graph.dim("classes"), "W_out"), CROSS_ENTROPY)
    step = _report(graph, ADAM, steps=2).steps["W"][1]
    assert step.grad is None and step.deficit is None
    assert step.status == "undetermined: pool derivative order"


def test_unused_unsupported_branch_does_not_taint_gradient_order():
    graph = Graph()
    input_dim, hidden = graph.dim("input"), graph.dim("hidden", width=1)
    value = graph.linear(graph.input("x", input_dim), hidden, "W")
    graph.loss(value, CROSS_ENTROPY)
    _one_slot_pool(graph, graph.linear(value, hidden, "unused_W"), hidden, "unused_pool")

    result = _report(graph, ADAM, steps=2)

    assert result.steps["W"][1].status == "exact"


def test_alternating_gradient_exhibits_the_excluded_momentum_cancellation():
    beta = 0.9
    g1 = 1.0
    g2 = -beta * g1
    numerator = beta * g1 + g2
    second_moment = 0.99 * g1 ** 2 + g2 ** 2
    assert numerator == pytest.approx(0.0)
    assert second_moment > 0


@pytest.mark.parametrize("beta2", [0.5, 0.9, 0.99])
@pytest.mark.parametrize("history", [(4.0, 1.0, 1.0), (1.0, 1.0, 4.0)])
def test_bias_corrected_second_moment_bounds_and_exact_recurrence(beta2, history):
    state = 0.0
    for value in history:
        state = beta2 * state + (1 - beta2) * value ** 2
    exact = state / (1 - beta2 ** len(history))
    weights = [(1 - beta2) * beta2 ** (len(history) - i - 1) / (1 - beta2 ** len(history))
               for i in range(len(history))]
    weighted = sum(w * value ** 2 for w, value in zip(weights, history))
    assert exact == pytest.approx(weighted)
    assert min(value ** 2 for value in history) <= exact <= max(value ** 2 for value in history)
    assert sum(weights) == pytest.approx(1.0)


def test_structural_zeros_stay_the_onsets():
    """Zero readout: the hidden layers' first gradient is exactly zero; from step 2 it is built, at its full size."""
    r = _report(mlp_zero_readout(), ADAM)
    assert r.damped == {}
    assert [s.deficit for s in r.steps["W_h1"]] == [None, ONE, ONE]
    assert r.steps["W_h1"][1].built
    assert r.steps["W_h1"][1].status == "exact"
    assert r.change[0]["h1"] is None and r.change[1]["h1"] is not None


def test_built_term_status_follows_its_inputs():
    exact = Estimate(HALF)
    uncertain = Estimate(ONE, "upper_bound")

    assert _built_deficit([exact]).status == "exact"
    assert _built_deficit([exact, uncertain]).status == "upper_bound"


def test_a_pretrained_zero_init_weight_is_not_a_structural_zero():
    graph = mlp_zero_readout()
    graph.freeze("W_out", pretrained=True)
    r = _report(graph, ADAM)
    assert [s.deficit for s in r.steps["W_h1"]] == [ONE, ONE, ONE]


@pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
def test_qk_norm_gains_take_the_full_first_step(tied):
    """Their init gradient sums independent heads (measured r^-0.49 untied; tied, a Stein term through ln_f gives r^0
    that the INIT reading misses, open): eps sized at it (`solve.size_eps`) damps
    neither."""
    r = _report(deep_transformer(tied=tied), ADAM)
    assert r.damped == {}
    for gain in ("q_norm", "k_norm"):
        assert r.retained[gain] == r.derivation.params[gain].eps_gradient
        assert r.retained[gain].le(r.training[gain]) and r.retained[gain] != r.training[gain]


def test_a_gradient_built_only_by_damped_changes_stays_damped():
    """Self-built gradients remain damped (SGD: its lr is sized by the training gradient)."""
    graph = attention_graph(scale_heads=False)
    for name, p in graph.params.items():
        p.trainable = name in ("W_q", "W_k")
    r = _report(graph, SGD)
    assert r.damped == {"W_q": [1, 2, 3], "W_k": [1, 2, 3]}
    assert r.update("W_q", 2).status == "exact"
    assert {change.status for change in r.change[1].values() if change is not None} == {"exact"}


def test_uncertain_updates_do_not_taint_an_independent_branch():
    graph = attention_graph(scale_heads=False)
    independent = graph.linear(graph.input("independent_x", graph.dim("independent_in")),
                               graph.dim("independent_out"), "independent_W")
    graph.loss(independent)
    for name, parameter in graph.params.items():
        parameter.trainable = name in ("W_q", "W_k", "independent_W")

    result = _report(graph, ADAM, steps=2)

    assert result.steps["W_q"][1].status == "exact"
    assert result.change[1]["scores"].status == "exact"
    assert result.change[1]["independent_W"].status == "exact"


@pytest.mark.parametrize("init", [None, {"W_o": "zero"}])
def test_damping_reads_the_init_provenance_once_at_its_derivation_s_zero_set(init, monkeypatch):
    """Damping evaluates under its derivation's zero set (`provenance.memoized`): the init provenance the stream updates'
    write means read is computed once, for that zero set."""
    graph = deep_transformer()
    d = derive_for(graph, ADAM, init=init)
    calls, real = [], provenance._init_provenance
    monkeypatch.setattr(provenance, "_init_provenance", lambda g, zero: calls.append(zero) or real(g, zero))
    damping(d, ADAM)
    assert calls == [provenance.zero_params(graph, init or {})]


def test_an_evaluation_outside_a_derivation_reads_the_init_provenance_once(monkeypatch):
    """`solve.evaluate_resolved` outside any `provenance.memoized` scope opens one at no zero set: one computation."""
    graph = deep_transformer()
    d = derive_for(graph, ADAM)
    calls, real = [], provenance._init_provenance
    monkeypatch.setattr(provenance, "_init_provenance", lambda g, zero: calls.append(zero) or real(g, zero))
    evaluate_resolved(graph, d.scales, d.assumptions, d.evaluated_factors)
    assert calls == [provenance.zero_params(graph, {})]


def test_a_reader_of_a_derivation_evaluates_at_its_zero_set(monkeypatch):
    """`onset.orders` at another reading, outside any scope, evaluates at the derivation's zero set
    (`provenance.zero_set`), not at none."""
    graph, init = deep_transformer(), {"W_o": "zero"}
    d = derive_for(graph, ADAM, init=init)
    calls, real = [], provenance._init_provenance
    monkeypatch.setattr(provenance, "_init_provenance", lambda g, zero: calls.append(zero) or real(g, zero))
    assert provenance.zero_params(graph, init) != provenance.zero_params(graph, {})
    orders(d, ADAM, reading=d.assumptions)
    assert calls == [provenance.zero_params(graph, init)]


def _never_settling(monkeypatch):
    """Shares that fall by n^-1/7 at every step: no fixed point, each iterate above the shares it implies, so read at
    the last one (`PRE_FIXED_READ`)."""
    steps = [0]

    def implied(d):
        steps[0] += 1
        return Propagation((("W_side", Mono.of(width=Fraction(-steps[0], 7))),))
    monkeypatch.setattr(solve, "derive_propagation", implied)


def _parts(change):
    """A patch of `provenance.built_parts` applying ``change`` to every part with a change."""
    def patch(monkeypatch):
        real = provenance.built_parts
        monkeypatch.setattr(provenance, "built_parts",
                            lambda d: [p if p.change is None else change(p) for p in real(d)])
    return patch


# each way a built share is read at an upper bound (`provenance.UPPER_BOUND_READS`), forced
BOUNDED_READS = {
    "unsettled: whole change": (_parts(lambda p: replace(p, settled=False)), WHOLE_CHANGE_READ),
    "a jumping fixed point: bounded": (_parts(lambda p: replace(p, bounded=("s: a jump",))), BOUND_READ),
    "a ratio past the cap": (_parts(lambda p: replace(p, truncated=("a ratio within 1 monomials",))), RATIO_READ),
    "a built part above its change": (_parts(lambda p: replace(p, built=p.change + HALF)), CLIP_READ),
    "shares that never settle": (_never_settling, PRE_FIXED_READ),
}


def test_the_bounded_reads_are_every_upper_bound_read():
    assert {note for _, note in BOUNDED_READS.values()} == set(UPPER_BOUND_READS)


@pytest.mark.parametrize("case", sorted(BOUNDED_READS))
def test_a_step_read_at_bounded_built_shares_keeps_its_reason_and_status(case, monkeypatch):
    """Damping's evaluations whose built shares are read at an upper bound (`Checked.BOUNDED`, one case per read): the
    step's changes are then bounds, and the reason is an issue."""
    force, note = BOUNDED_READS[case]
    d = derive_for(two_heads(), ADAM)
    force(monkeypatch)
    r = damping(d, ADAM)
    reasons = [i for i in r.derivation.issues if i.startswith("step damping")]
    assert reasons and all(i.endswith(note) for i in reasons)
    assert {c.status for change in r.change for c in change.values() if c is not None} == {"upper_bound"}


def test_orders_read_at_a_bounded_share_state_it_as_bounded_not_unsettled(monkeypatch):
    """`onset.orders` under a reading whose shares settle at an upper bound (a ratio past the cap, forced) states each
    under `BUILT_SHARE_BOUNDED`, not as unsettled."""
    d = derive_for(two_heads(), ADAM)
    BOUNDED_READS["a ratio past the cap"][0](monkeypatch)
    stated = orders(d, ADAM, reading=d.assumptions).stated
    bounded = [s for s in stated if s.name == BUILT_SHARE_BOUNDED.name]
    assert bounded and all(RATIO_READ in s.line for s in bounded)
    assert "unsettled built shares" not in {s.name for s in stated}


def test_orders_and_damping_read_at_shares_below_one_state_the_nested_premise():
    """`hourglass` under Adam reads merge and split below 1: `onset.orders` under a reading, and the damped steps'
    evaluations (step 1 reads merge alone below 1), carry their nested-share premises."""
    d = derive_for(hourglass(), ADAM)
    nested = [s for s in d.stated if s.name == NESTED_BUILT_SHARE]
    assert nested == [nested_share(["merge", "split"], False)]
    assert [s for s in orders(d, ADAM, reading=d.assumptions).stated if s.name == NESTED_BUILT_SHARE] == nested
    damped = [s for s in damping(d, ADAM).derivation.stated if s.name == NESTED_BUILT_SHARE]
    assert nested_share(["merge"], False) in damped and nested[0] in damped


def test_a_built_term_leading_on_some_ray_carries_its_bound():
    """Retained n^-1 exact, built bounded above by L^-1: their max is neither (the built term sets it where n > L), so
    the gradient is a bound; a built bound below or equal to the retained term leaves it exact."""
    retained, bounded = Mono.of(width=-1), Estimate(Mono.of(depth=-1), "upper_bound")
    g, leads = _gradient(retained, bounded)
    assert g == Estimate(retained.max(bounded.value), "upper_bound") and leads
    assert g.value not in (retained, bounded.value)
    assert _gradient(retained, Estimate(Mono.of(width=-2), "upper_bound")) == (Estimate(retained, "exact"), False)
    assert _gradient(retained, Estimate(retained, "upper_bound")) == (Estimate(retained, "exact"), False)
    assert _gradient(None, bounded) == (bounded, True)


def test_a_deficit_off_an_earlier_bounded_peak_is_a_bound():
    """A later exact gradient below a peak an upper-bound step set takes the peak's status; one above it, its own."""
    bounded = Estimate(Mono.of(width=Fraction(1, 2)), "upper_bound")
    assert _peak(bounded, Estimate(ONE, "exact")) == bounded
    assert _peak(bounded, Estimate(Mono.of(width=1), "exact")) == Estimate(Mono.of(width=1), "exact")
    assert _peak(None, Estimate(ONE, "exact")) == Estimate(ONE, "exact")


def test_undamped_steps_reproduce_the_derivation():
    """gpt's key biases are untrained (`onset.untrained`): unstepped, they take no damped steps."""
    d = derive_for(gpt(), ADAM)
    r = damping(d, ADAM, 2)
    assert r.damped == {}
    assert set(r.steps) == {name for name, p in d.params.items() if p.mu is not None}
    assert "b_q0" in r.steps and "b_k0" in untrained(d.source) and "b_k0" not in r.steps
    assert {t: None if v is None else v.value for t, v in r.change[1].items()} == {t: v for t, v in d.delta.items()}


WHY = "a reduced scale of 33 monomials (more than 32)"


def test_a_step_read_at_capped_shares_keeps_its_reason_and_reads_its_changes_as_bounds(monkeypatch):
    """Step 2's damped evaluation succeeds only through a capped share: its reason is an issue of the report and every
    change read off it is an upper bound, never exact. Step 3's built gradient, bounded by those, does not lead W_q's
    retained one (it is at most that), so its update stays exact (SGD: damped by its gradient, not by an eps)."""
    real, calls = step_damping.evaluate_with_shares, []

    def capped(*args):
        result = real(*args)
        calls.append(result)
        if len(calls) != 2:
            return result
        # `solve._derived_propagation`'s pin
        pin = capped_share(result.graph, "W_k", WHY)
        return replace(result, joint_optimality_unchecked=[*result.joint_optimality_unchecked, pin],
                       capped_shares={"W_k": WHY})

    monkeypatch.setattr(step_damping, "evaluate_with_shares", capped)
    graph = attention_graph(scale_heads=False)
    for name, p in graph.params.items():
        p.trainable = name in ("W_q", "W_k")
    r = _report(graph, SGD)
    assert [i for i in r.derivation.issues if i.startswith("step damping")] == [
        f"step damping at step 2: built share of W_k: its evaluation is past a tractability bound ({WHY}): "
        f"{WHOLE_CHANGE_READ}"]
    assert {c.status for c in r.change[0].values() if c is not None} == {"exact"}
    assert {c.status for c in r.change[1].values() if c is not None} == {"upper_bound"}
    step = r.steps["W_q"][2]
    assert not step.built and step.grad == r.retained["W_q"] and r.update("W_q", 3).status == "exact"


def test_an_input_the_value_does_not_read_is_no_damping_edge():
    """A stream map's output is its mapped value (its stream input reaches it only through that value) and a zero reads
    its input only for the shape: neither edge is read (order inf), and no parameter is reported unsupported."""
    from tensor_engine.primitives import of
    from tensor_engine.primitives.stream_map import conformance_graph as mapped_stack
    from tensor_engine.primitives.zero import conformance_graph as zero_branch
    from tensor_engine.step_damping import _gradient_reads
    for graph, kind in ((mapped_stack(weights=True), "stream_map"), (zero_branch(), "zero")):
        op = next(op for op in graph.ops if op.kind == kind)
        assert of(op).gradient_order(op, 0) == float("inf")
        assert set(_gradient_reads(graph)[1].values()) == {None}
