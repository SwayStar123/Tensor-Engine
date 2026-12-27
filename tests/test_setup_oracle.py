"""The setup path's four-way equivalence oracle: GraphModel ≡ (Traced + EngineOptimizer) ≡ (Traced + its stock
torch.optim class) ≡ (codegen + that class), on both steps' outputs and gradients and the weights after them (one step
hides momentum and coupled decay), for models with free modules, multiplier markers, a parent / child tie and numeric
constants (held at their traced value, written by setup; computed by the forward), under both gauges and every
optimizer a stock class executes; every order of the three setup steps; and the rendered coefficients against the
rules' exponents evaluated directly, which a rendering error shared by every leg would not survive."""
import functools

import pytest
import torch

from tensor_engine import ADAM, EngineOptimizer, Mono, derive_for, parameterize
from tensor_engine.calculus import SGD
from tensor_engine.codegen import generate
from tensor_engine.errors import DerivationError, FrontendError, UnsupportedMeasurementError
from tensor_engine.exponents import is_mono
from tensor_engine.frontend import _engine_outputs, _isolated, _load_check_parameters, _record, _stack_layer, \
    _symbolic_trace
from tensor_engine.parameterization import MultiplierFree, UnitInit, coefficient_premises, factor_branches
from tensor_engine.setup_runtime import parameters, unique
from tensor_engine.model_zoo.models import mlp
from tensor_engine.torch_bridge import param_groups as bridge_groups
from tensor_engine.torch_model import param_groups as engine_groups
from tests.test_batch_duration import ranged
from tests.setup_cases import CASES, MHC, SEQ, HeldBlock, derived_case, traced_case

# the legs are compared with each other, so the constants' values are free: over 2 positions (a nontrivial softmax) the
# tied GPTs' certified unit constants take 2 core requests each instead of ~25 at their 8
SEQ = {**SEQ, "free": 2, "marker": 2}

pytestmark = pytest.mark.usefixtures("isolated_markers")
BETAS, LR, EPS = (0.9, 0.99), 1e-2, 1e-8
GAUGES = {"mup": MultiplierFree(), "unit": UnitInit()}
# (case, gauge) every setup consumer refuses alike: unit scaling's op constants have no rule for the mHC streams'
# correlated mix operands (`unit_factors` reads the derivation's init moments)
REFUSED = {(name, "unit"): (DerivationError, "its init moment has no rule for correlated operands")
           for name in ("numeric", "held", "computed")}


def _setup(name, optimizer, gauge, edit=None):
    """``edit(rules, derivation)``: the rules and derivation the consumers take in their place (`test_consumers`)."""
    d = derived_case(name, optimizer)
    rules = parameterize(d, optimizer, gauge=GAUGES[gauge])
    if edit is not None:
        rules, d = edit(rules, d)
    return traced_case(name), d, rules, ({"derivation": d, "seq_len": SEQ[name]} if gauge == "unit" else {})


def _model(name):
    torch.manual_seed(1)
    model = CASES[name][0](CASES[name][3]).double()
    torch.manual_seed(2)
    inputs = CASES[name][1](model)
    return model, tuple(x.double() if x.is_floating_point() else x for x in inputs)


def _run(named, optimizer, forward):
    """Two steps of loss = mean square of the first output: (each step's output, each step's gradients by name, the
    weights after them)."""
    outputs, grads = [], []
    for _ in range(2):
        optimizer.zero_grad()
        out = forward()
        out.square().mean().backward()
        outputs.append(out.detach().clone())
        grads.append({k: p.grad.clone() for k, p in named().items()})
        optimizer.step()
    return outputs, grads, {k: p.detach().clone() for k, p in named().items()}


def _traced_leg(name, optimizer, gauge, decay, stock, order=("apply", "init", "groups"), stock_class=None, edit=None,
                base_steps=None, descriptor=True):
    """``stock_class``: a torch.optim class run in place of the groups' (a planted update); ``edit``: `_setup`'s;
    ``base_steps``: the groups'; ``descriptor``: False builds stock groups given no descriptor (the rules' contract
    checks them). Returns (model, inputs, its two steps, its groups)."""
    traced, d, rules, unit = _setup(name, optimizer, gauge, edit)
    scale = CASES[name][3]
    model, inputs = _model(name)
    steps = {"init": lambda: traced.init_(model, rules, scale),
             "apply": lambda: traced.apply_multipliers(model, rules, scale, d.factors, branches=factor_branches(d),
                                                       **unit),
             "groups": lambda: traced.param_groups(model, rules, scale, LR, EPS, optimizer if descriptor else None,
                                                   decay, base_betas=BETAS, reference=traced.bases, stock=stock,
                                                   base_steps=base_steps)}
    traced.set_multipliers(d.factors, scale, factor_branches(d))
    torch.manual_seed(0)
    done = {step: steps[step]() for step in order}
    with pytest.raises(ValueError, match="apply multipliers only once"):
        steps["apply"]()
    groups = done["groups"]
    run = (stock_class or getattr(torch.optim, groups[0]["stock"]))(groups) if stock else EngineOptimizer(groups)
    return model, inputs, _run(lambda: unique(parameters(model)), run, lambda: model(*inputs)), groups


def _generated_leg(name, optimizer, gauge, decay, order=("apply", "init", "groups"), plant=lambda runtime: None,
                   edit=None, base_steps=None, descriptor=True):
    """``plant``: a change made to the generated module before it runs (a planted coefficient); ``edit``,
    ``base_steps``, ``descriptor``: as `_traced_leg`'s. Returns its two steps and its source."""
    traced, d, rules, unit = _setup(name, optimizer, gauge, edit)
    scale = CASES[name][3]
    model, inputs = _model(name)
    code = generate(traced, model, rules, scale, LR, EPS, d.factors, decay, branches=factor_branches(d),
                    optimizer=optimizer if descriptor else None, premises=coefficient_premises(d), base_betas=BETAS,
                    reference=traced.bases, base_steps=base_steps, **unit)
    runtime = code.load()
    plant(runtime)
    steps = {"init": lambda: runtime["init_"](model), "apply": lambda: runtime["apply_multipliers"](model),
             "groups": lambda: runtime["param_groups"](model)}
    runtime["set_multipliers"]()
    torch.manual_seed(0)
    done = {step: steps[step]() for step in order}
    with pytest.raises(ValueError, match="apply multipliers only once"):
        steps["apply"]()
    run = getattr(torch.optim, runtime["STOCK_OPTIMIZER"])(done["groups"])
    return _run(lambda: unique(parameters(model)), run, lambda: model(*inputs)), code.source()


def _graph_model_leg(name, optimizer, gauge, decay, model, inputs, edit=None, base_steps=None):
    """The engine model at the target, holding ``model``'s stored weights, run and stepped on the same loss; ``edit``,
    ``base_steps``: as `_traced_leg`'s. Returns its two steps and its groups."""
    traced, d, rules, unit = _setup(name, optimizer, gauge, edit)
    engine = traced.engine_model(CASES[name][3], rules, d, seq_len=unit.get("seq_len"))
    members = traced.checked[model][1]      # the target's blocks, in the order setup's check verified
    _load_check_parameters(traced, model, engine, members)
    gm = _symbolic_trace(_isolated(model), inputs)
    recorded = _record(gm, inputs)
    groups = engine_groups(engine, LR, EPS, optimizer, decay, base_betas=BETAS, base_steps=base_steps)
    run = EngineOptimizer(groups)
    names = {}
    for key in engine.params:
        engine_name, layer = key.rsplit("__", 1)
        names[key] = next(n for n in unique(parameters(model))
                          if traced.engine_name(n) == engine_name and _stack_layer(traced, n, members) == int(layer))
    return _run(lambda: {names[k]: p for k, p in engine.params.items()}, run,
                lambda: _engine_outputs(traced, engine, inputs, gm, recorded)[0]), groups


def _same(got, expected, exact=False):
    """Every tensor of ``got`` equals ``expected``'s (bit for bit with ``exact``), structure included."""
    if isinstance(got, torch.Tensor):
        if exact:
            assert torch.equal(got, expected), (got - expected).abs().max()
        else:
            torch.testing.assert_close(got, expected)
        return
    assert type(got) is type(expected) and len(got) == len(expected)
    if isinstance(got, dict):
        assert got.keys() == expected.keys()
        got, expected = list(got.values()), [expected[k] for k in got]
    for a, b in zip(got, expected):
        _same(a, b, exact)


# the legs the tests below share (their models are only read): `_traced_leg` and `_generated_leg` of a default edit
_traced = functools.cache(_traced_leg)
_generated = functools.cache(_generated_leg)


# the mHC cases (numeric constants, written before any optimizer exists; the unit refusal reads the derivation alone)
# run under AdamW only: SGD's rendering does not read the graph and runs on every other case
STREAM_CASES = ("numeric", "held", "computed")
FOUR_WAY = [pytest.param(name, optimizer, decay, gauge, id=f"{name}-{label}-{gauge}")
            for name in CASES for optimizer, decay, label in ((ADAM, 0.1, "adamw"), (SGD, None, "sgd"))
            for gauge in GAUGES if not (optimizer is SGD and name in STREAM_CASES)]


@pytest.mark.parametrize("name, optimizer, decay, gauge", FOUR_WAY)
def test_graph_model_traced_stock_and_codegen_take_the_same_two_steps(name, optimizer, decay, gauge):
    if (name, gauge) in REFUSED:
        _refused_alike(name, optimizer, gauge, decay)
        return
    _, _, engine, _ = _traced(name, optimizer, gauge, decay, stock=False)
    _, _, stock, _ = _traced(name, optimizer, gauge, decay, stock=True)
    generated, _ = _generated(name, optimizer, gauge, decay)
    _same(stock, generated, exact=True)         # one runtime, one plan, one torch class
    _same(engine, stock)                        # EngineOptimizer's step is the stock class's
    _same(_graph_model_leg(name, optimizer, gauge, decay, *_initialised(name, optimizer, gauge))[0], engine)


def test_the_oracle_fails_on_a_planted_coefficient_and_a_planted_update():
    """Not vacuous: a group's lr off by 0.1% in the generated module, or torch.optim.Adam (decay coupled into the
    gradient) run in place of AdamW, each fails the comparison it would hide in."""
    _, _, stock, _ = _traced("mlp", ADAM, "mup", 0.1, stock=True)
    off, _ = _generated_leg("mlp", ADAM, "mup", 0.1, plant=lambda runtime: runtime["GROUPS"][0].update(
        lr=runtime["GROUPS"][0]["lr"] * 1.001))
    with pytest.raises(AssertionError):
        _same(stock, off, exact=True)
    _, _, engine, _ = _traced("mlp", ADAM, "mup", 0.1, stock=False)
    _, _, coupled, _ = _traced_leg("mlp", ADAM, "mup", 0.1, stock=True, stock_class=torch.optim.Adam)
    with pytest.raises(AssertionError):
        _same(engine, coupled)


def _refused_alike(name, optimizer, gauge, decay):
    error, match = REFUSED[name, gauge]
    for leg in (lambda: _traced_leg(name, optimizer, gauge, decay, stock=False),
                lambda: _traced_leg(name, optimizer, gauge, decay, stock=True),
                lambda: _generated_leg(name, optimizer, gauge, decay)):
        with pytest.raises(error, match=match):
            leg()


def _initialised(name, optimizer, gauge):
    """The Traced leg's model after setup, before any step, and its inputs."""
    traced, d, rules, unit = _setup(name, optimizer, gauge)
    scale = CASES[name][3]
    model, inputs = _model(name)
    torch.manual_seed(0)
    traced.set_multipliers(d.factors, scale, factor_branches(d))
    traced.apply_multipliers(model, rules, scale, d.factors, branches=factor_branches(d), **unit)
    traced.init_(model, rules, scale)
    return model, inputs


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=lambda o: o.name)
@pytest.mark.parametrize("name", ["mlp", "free", "tied", "held"])
def test_the_rendered_coefficients_are_the_rules_exponents_at_the_target(name, optimizer):
    """Each group's lr, eps and betas and each drawn parameter's init std are the base value times its rule's monomial
    at the target over the reference (the trace's bases), evaluated here (`Mono.value`), not by the setup path."""
    traced, d, rules, _ = _setup(name, optimizer, "mup")
    scale = CASES[name][3]
    ratios = {axis: scale[axis] / traced.bases[axis] for axis in scale}
    model = CASES[name][0](scale)
    decay = 0.1 if optimizer is ADAM else None      # SGD's decoupled decay has no torch class
    traced.apply_multipliers(model, rules, scale, d.factors, branches=factor_branches(d))
    groups = traced.param_groups(model, rules, scale, LR, EPS, optimizer, decay, base_betas=BETAS,
                                 reference=traced.bases, stock=True)
    assert groups
    for group in groups:
        rule = rules[traced.engine_name(group["name"])]
        assert is_mono(rule.lr) and group["lr"] == pytest.approx(rule.lr.value(ratios, LR), rel=1e-12)
        momentum = (group["momentum"],) if group["stock"] == "SGD" else group["betas"]
        assert momentum[0] == pytest.approx(1 - rule.one_minus_beta1.value(ratios, 1 - BETAS[0]), rel=1e-12)
        assert group["verification"] == {c: v.level.value for c, v in rule.verification.items()
                                         if c not in ("multiplier", "init_std")}
        if group["stock"] == "AdamW":
            assert group["eps"] == pytest.approx(rule.eps.value(ratios, EPS), rel=1e-12)
            assert group["weight_decay"] == pytest.approx(rule.weight_decay.value(ratios, decay), rel=1e-12)
            assert group["betas"][1] == pytest.approx(1 - rule.one_minus_beta2.value(ratios, 1 - BETAS[1]), rel=1e-12)
    drawn = [(n, value) for n, kind, value in traced.init_plan(model, rules, scale) if kind == "normal"]
    assert drawn
    for n, std in drawn:
        engine = traced.engine_name(n)
        assert std == pytest.approx(rules[engine].init_std.value(ratios, traced.base_init[engine][1]), rel=1e-12)


def test_stock_sgd_refuses_decoupled_decay_that_the_engine_legs_take():
    """Under SGD with weight decay, Traced + EngineOptimizer and GraphModel agree, and no stock group is emitted."""
    _, _, engine, _ = _traced("mlp", SGD, "mup", 0.1, stock=False)
    _same(_graph_model_leg("mlp", SGD, "mup", 0.1, *_initialised("mlp", SGD, "mup"))[0], engine)
    with pytest.raises(UnsupportedMeasurementError, match="before its momentum"):
        _traced_leg("mlp", SGD, "mup", 0.1, stock=True)


def test_moved_numeric_constants_are_written_verified_or_refused_alike_by_every_consumer():
    """At depth 3 the derivation moves Sinkhorn's eps to 1e-6 / 3 (GraphModel's value). Held in a block setting
    (``held``), Traced and the generated file write it into every block; computed by the forward (``computed``),
    nothing is written; inlined (``numeric``), Traced and codegen refuse alike."""
    deep = {"width": 32, "depth": 3}
    traced, d, rules, _ = _setup("held", ADAM, "mup")
    sinkhorn = next(op for op in traced.graph.ops if op.kind == "sinkhorn")
    value = traced.engine_model(deep, rules, d).numeric_constant(sinkhorn, "eps")
    scale, _ = d.numeric_scales[(sinkhorn.output.name, "eps")]
    assert value == pytest.approx(sinkhorn.attrs["eps"] * scale.value(traced.ratios(deep)), rel=1e-12) != 1e-6
    code = generate(traced, CASES["held"][0](deep), rules, deep, LR, EPS, d.factors, branches=factor_branches(d),
                    premises=coefficient_premises(d), base_betas=BETAS, reference=traced.bases)
    assert [(path, name, written) for path, name, _, written in code.writes] == [
        (f"blocks.{k}", "eps", value) for k in range(3)]
    model = CASES["held"][0](deep)
    traced.apply_multipliers(model, rules, deep, d.factors, branches=factor_branches(d))
    assert [block.eps for block in model.blocks] == [value] * 3
    traced, d, rules, _ = _setup("computed", ADAM, "mup")
    model = CASES["computed"][0](deep)
    traced.apply_multipliers(model, rules, deep, d.factors, branches=factor_branches(d))
    assert [block.eps for block in model.blocks] == [value] * 3
    traced, d, rules, _ = _setup("numeric", ADAM, "mup")
    for consumer in (lambda: traced.init_(CASES["numeric"][0](deep), rules, deep),
                     lambda: generate(traced, CASES["numeric"][0](deep), rules, deep, LR, EPS, d.factors,
                                      branches=factor_branches(d), premises=coefficient_premises(d),
                                      base_betas=BETAS, reference=traced.bases)):
        with pytest.raises(FrontendError, match="finds no one module setting the call reads it from"):
            consumer()


@pytest.mark.parametrize("name", ["numeric", "held", "computed"])
def test_setup_reads_the_numeric_scales_the_derivation_records(name):
    """Setup reads each op's numeric scales from its primitive on the traced graph (`setup_plan`), GraphModel from the
    derivation (`Derivation.numeric_scales`): one rule, the same scales."""
    from tensor_engine.setup_plan import setup_plan
    traced, d, rules, _ = _setup(name, ADAM, "mup")
    plan = setup_plan(traced, CASES[name][0](CASES[name][3]), rules, CASES[name][3])
    assert plan.numeric_constants and {key: constant["scale"] for key, constant in plan.numeric_constants.items()} == {
        f"{op}.{attribute}": str(scale) for (op, attribute), (scale, _) in d.numeric_scales.items()}


def test_a_moved_numeric_constant_is_its_exact_value_rounded_once_by_every_consumer():
    """At depth 9 the derived eps is 1e-6 * 9^-1 rounded once (= 1e-6 / 9), not 1e-6 * (1/9) (two roundings, one ulp
    off): GraphModel executes it and setup writes it bitwise. A forward computing eps itself is read through its law
    (to the trace's reading tolerance, its exponent compared exactly), so its own rounding stands: 1e-6 / depth is the
    derived value, 1e-6 * (1/depth) is accepted as it computes it."""
    from tests.plants.setup import LAWS, _forward_law
    deep = {"width": 32, "depth": 9}
    assert 1e-6 / 9 != 1e-6 * (1 / 9)
    traced, d, rules, _ = _setup("held", ADAM, "mup")
    sinkhorn = next(op for op in traced.graph.ops if op.kind == "sinkhorn")
    assert traced.engine_model(deep, rules, d).numeric_constant(sinkhorn, "eps") == 1e-6 / 9
    code = generate(traced, CASES["held"][0](deep), rules, deep, LR, EPS, d.factors, branches=factor_branches(d),
                    premises=coefficient_premises(d), base_betas=BETAS, reference=traced.bases)
    assert {written for *_, written in code.writes} == {1e-6 / 9}
    model = CASES["held"][0](deep)
    traced.apply_multipliers(model, rules, deep, d.factors, branches=factor_branches(d))
    assert {block.eps for block in model.blocks} == {1e-6 / 9}
    traced, rules = _forward_law("rounded")
    model = MHC(32, 9, block=HeldBlock, eps=LAWS["rounded"])
    traced.apply_multipliers(model, rules, deep)
    traced.init_(model, rules, deep)
    assert [block.eps for block in model.blocks] == [1e-6 * (1 / 9)] * 9


@pytest.mark.parametrize("name, gauge", [(name, gauge) for name in CASES for gauge in GAUGES
                                         if (name, gauge) not in REFUSED])   # refused: the four-way test's own call
def test_every_order_of_the_setup_steps_gives_the_same_outputs_gradients_and_weights(name, gauge):
    # apply must come first (the other orders are refused: `test_setup_path`), so one order besides the default,
    # against the default order's stock run (which the four-way test above holds equal to the generated one)
    default = _traced(name, ADAM, gauge, 0.1, stock=True)[2]
    order = ("apply", "groups", "init")
    _same(_traced(name, ADAM, gauge, 0.1, stock=True, order=order)[2], default, exact=True)
    _same(_generated(name, ADAM, gauge, 0.1, order=order)[0], default, exact=True)


@pytest.mark.parametrize("optimizer, decay", [(ADAM, 0.1), (SGD, None)], ids=["adamw", "sgd"])
def test_training_scaled_betas_step_alike_in_engine_optimizer_and_the_stock_class(optimizer, decay):
    """Betas moved by a batch / duration rule (`TrainingScale`) render into the stock class's own settings: three
    steps on the same gradients agree with EngineOptimizer's."""
    graph = mlp(biases=False)
    rules = parameterize(derive_for(graph, optimizer), optimizer, training=ranged(Mono.of(tokens="-1/2")))
    ratios = {"width": 2, "batch": 2, "tokens": 4}
    torch.manual_seed(0)
    start = {name: torch.randn(4, 4, dtype=torch.float64) for name in graph.params}
    grads = [{name: torch.randn(4, 4, dtype=torch.float64) for name in graph.params} for _ in range(3)]
    runs = []
    for engine in (True, False):
        params = {name: torch.nn.Parameter(value.clone()) for name, value in start.items()}
        groups = bridge_groups(params, rules, ratios, LR, EPS, base_betas=BETAS, base_weight_decay=decay,
                               optimizer=optimizer, graph=graph, stock=not engine)
        moved = [g["betas"] if "betas" in g else (g["momentum"],) for g in groups]
        assert all(beta[0] != BETAS[0] for beta in moved), moved
        run = EngineOptimizer(groups) if engine else getattr(torch.optim, groups[0]["stock"])(groups)
        for grad in grads:
            for name, p in params.items():
                p.grad = grad[name].clone()
            run.step()
        runs.append({name: p.detach() for name, p in params.items()})
    _same(runs[1], runs[0])
