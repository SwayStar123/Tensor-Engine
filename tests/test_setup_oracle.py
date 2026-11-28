"""The setup path's four-way equivalence oracle: GraphModel ≡ (Traced + EngineOptimizer) ≡ (Traced + its stock
torch.optim class) ≡ (codegen + that class), on outputs, gradients and weights over two steps (one step hides momentum
and coupled decay), for models with free modules, multiplier markers, a parent / child tie and a numeric constant,
under both gauges and every optimizer a stock class executes; and every order of the three setup steps."""
import itertools

import pytest
import torch

from tensor_engine import ADAM, EngineOptimizer, Mono, derive_for, parameterize
from tensor_engine.calculus import SGD
from tensor_engine.codegen import generate
from tensor_engine.errors import DerivationError, FrontendError, UnsupportedMeasurementError
from tensor_engine.frontend import _engine_outputs, _isolated, _load_check_parameters, _record, _stack_layer, \
    _symbolic_trace
from tensor_engine.parameterization import MultiplierFree, UnitInit, coefficient_premises, factor_branches
from tensor_engine.setup_runtime import parameters, unique
from tensor_engine.model_zoo.models import mlp
from tensor_engine.torch_bridge import param_groups as bridge_groups
from tensor_engine.torch_model import param_groups as engine_groups
from tests.test_batch_duration import ranged
from tests.setup_cases import CASES, SEQ, derived_case, traced_case

BETAS, LR, EPS = (0.9, 0.99), 1e-2, 1e-8
GAUGES = {"mup": MultiplierFree(), "unit": UnitInit()}
# (case, gauge) every setup consumer refuses alike: unit scaling's op constants have no rule for the mHC streams'
# correlated mix operands (`unit_factors` reads the derivation's init moments)
REFUSED = {("numeric", "unit"): (DerivationError, "its init moment has no rule for correlated operands")}


def _setup(name, optimizer, gauge):
    d = derived_case(name, optimizer)
    rules = parameterize(d, optimizer, gauge=GAUGES[gauge])
    return traced_case(name), d, rules, ({"derivation": d, "seq_len": SEQ[name]} if gauge == "unit" else {})


def _model(name):
    torch.manual_seed(1)
    model = CASES[name][0](CASES[name][3]).double()
    torch.manual_seed(2)
    inputs = CASES[name][1](model)
    return model, tuple(x.double() if x.is_floating_point() else x for x in inputs)


def _steps(model, optimizer, forward):
    """Two steps of loss = mean square of the first output: (first outputs, first gradients, weights after)."""
    outputs = grads = None
    for step in range(2):
        optimizer.zero_grad()
        out = forward()
        out.square().mean().backward()
        if step == 0:
            outputs, grads = out.detach().clone(), {k: p.grad.clone() for k, p in unique(parameters(model)).items()}
        optimizer.step()
    return outputs, grads, {k: p.detach().clone() for k, p in unique(parameters(model)).items()}


def _traced_leg(name, optimizer, gauge, decay, stock, order=("init", "apply", "groups")):
    traced, d, rules, unit = _setup(name, optimizer, gauge)
    scale = CASES[name][3]
    model, inputs = _model(name)
    steps = {"init": lambda: traced.init_(model, rules, scale),
             "apply": lambda: traced.apply_multipliers(model, rules, scale, d.factors, branches=factor_branches(d),
                                                       **unit),
             "groups": lambda: traced.param_groups(model, rules, scale, LR, EPS, None if stock else optimizer, decay,
                                                   base_betas=BETAS, reference=traced.bases)}
    torch.manual_seed(0)
    done = {step: steps[step]() for step in order}
    with pytest.raises(ValueError, match="apply multipliers only once"):
        steps["apply"]()
    traced.set_multipliers(d.factors, scale, factor_branches(d))
    groups = done["groups"]
    run = getattr(torch.optim, groups[0]["stock"])(groups) if stock else EngineOptimizer(groups)
    return model, inputs, _steps(model, run, lambda: model(*inputs))


def _generated_leg(name, optimizer, gauge, decay, order=("init", "apply", "groups")):
    traced, d, rules, unit = _setup(name, optimizer, gauge)
    scale = CASES[name][3]
    model, inputs = _model(name)
    runtime = generate(traced, model, rules, scale, LR, EPS, d.factors, decay, branches=factor_branches(d),
                       premises=coefficient_premises(d), base_betas=BETAS, reference=traced.bases, **unit).load()
    steps = {"init": lambda: runtime["init_"](model), "apply": lambda: runtime["apply_multipliers"](model),
             "groups": lambda: runtime["param_groups"](model)}
    torch.manual_seed(0)
    done = {step: steps[step]() for step in order}
    with pytest.raises(ValueError, match="apply multipliers only once"):
        steps["apply"]()
    runtime["set_multipliers"]()
    run = getattr(torch.optim, runtime["STOCK_OPTIMIZER"])(done["groups"])
    return _steps(model, run, lambda: model(*inputs))


def _graph_model_leg(name, optimizer, gauge, decay, model, inputs):
    """The engine model at the target, holding ``model``'s stored weights, run and stepped on the same loss."""
    traced, d, rules, unit = _setup(name, optimizer, gauge)
    engine = traced.engine_model(CASES[name][3], rules, d, seq_len=unit.get("seq_len"))
    _load_check_parameters(traced, model, engine)
    gm = _symbolic_trace(_isolated(model), inputs)
    recorded = _record(gm, inputs)
    run = EngineOptimizer(engine_groups(engine, LR, EPS, optimizer, decay, base_betas=BETAS))
    names = {}
    for key in engine.params:
        engine_name, layer = key.rsplit("__", 1)
        names[key] = next(n for n in unique(parameters(model))
                          if traced.engine_name(n) == engine_name and _stack_layer(traced, n) == int(layer))
    outputs = grads = None
    for step in range(2):
        run.zero_grad()
        out = _engine_outputs(traced, engine, inputs, gm, recorded)[0]
        out.square().mean().backward()
        if step == 0:
            outputs, grads = out.detach().clone(), {names[k]: p.grad.clone() for k, p in engine.params.items()}
        run.step()
    return outputs, grads, {names[k]: p.detach().clone() for k, p in engine.params.items()}


def _same(a, b, exact=False):
    for got, expected in zip(a, b):
        if isinstance(got, dict):
            assert got.keys() == expected.keys()
            for key in got:
                (torch.equal if exact else torch.testing.assert_close)(got[key], expected[key])
        else:
            assert torch.equal(got, expected) if exact else torch.testing.assert_close(got, expected) is None


@pytest.mark.parametrize("gauge", GAUGES)
@pytest.mark.parametrize("optimizer, decay", [(ADAM, 0.1), (SGD, None)], ids=["adamw", "sgd"])
@pytest.mark.parametrize("name", CASES)
def test_graph_model_traced_stock_and_codegen_take_the_same_two_steps(name, optimizer, decay, gauge):
    if (name, gauge) in REFUSED:
        _refused_alike(name, optimizer, gauge, decay)
        return
    _, _, engine = _traced_leg(name, optimizer, gauge, decay, stock=False)
    _, _, stock = _traced_leg(name, optimizer, gauge, decay, stock=True)
    generated = _generated_leg(name, optimizer, gauge, decay)
    _same(stock, generated, exact=True)         # one runtime, one plan, one torch class
    _same(engine, stock)                        # EngineOptimizer's step is the stock class's
    _same(_graph_model_leg(name, optimizer, gauge, decay, *_initialised(name, optimizer, gauge)), engine)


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
    traced.init_(model, rules, scale)
    traced.apply_multipliers(model, rules, scale, d.factors, branches=factor_branches(d), **unit)
    return model, inputs


def test_stock_sgd_refuses_decoupled_decay_that_the_engine_legs_take():
    """Under SGD with weight decay, Traced + EngineOptimizer and GraphModel agree, and no stock group is emitted."""
    _, _, engine = _traced_leg("mlp", SGD, "mup", 0.1, stock=False)
    _same(_graph_model_leg("mlp", SGD, "mup", 0.1, *_initialised("mlp", SGD, "mup")), engine)
    with pytest.raises(UnsupportedMeasurementError, match="before its momentum"):
        _traced_leg("mlp", SGD, "mup", 0.1, stock=True)


def test_a_moved_numeric_constant_is_graph_model_s_and_codegen_s_value_and_refused_by_traced():
    traced, d, rules, _ = _setup("numeric", ADAM, "mup")
    deep = {"width": 32, "depth": 3}
    engine = traced.engine_model(deep, rules, d)
    sinkhorn = next(op for op in traced.graph.ops if op.kind == "sinkhorn")
    code = generate(traced, CASES["numeric"][0](deep), rules, deep, LR, EPS, d.factors, branches=factor_branches(d),
                    premises=coefficient_premises(d), base_betas=BETAS, reference=traced.bases)
    assert code.numeric_constants["sinkhorn.eps"]["value"] == engine.numeric_constant(sinkhorn, "eps") != 1e-6
    with pytest.raises(FrontendError, match="numeric op constants"):
        traced.init_(CASES["numeric"][0](deep), rules, deep)


@pytest.mark.parametrize("gauge", GAUGES)
@pytest.mark.parametrize("name", CASES)
def test_every_order_of_the_setup_steps_gives_the_same_outputs_gradients_and_weights(name, gauge):
    if (name, gauge) in REFUSED:
        _refused_alike(name, ADAM, gauge, 0.1)
        return
    orders = list(itertools.permutations(("init", "apply", "groups")))
    traced_runs = [_traced_leg(name, ADAM, gauge, 0.1, stock=True, order=order)[2] for order in orders]
    generated_runs = [_generated_leg(name, ADAM, gauge, 0.1, order=order) for order in orders]
    for run in traced_runs[1:] + generated_runs:
        _same(run, traced_runs[0], exact=True)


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
                               optimizer=optimizer if engine else None, graph=graph)
        moved = [g["betas"] if "betas" in g else (g["momentum"],) for g in groups]
        assert all(beta[0] != BETAS[0] for beta in moved), moved
        run = EngineOptimizer(groups) if engine else getattr(torch.optim, groups[0]["stock"])(groups)
        for grad in grads:
            for name, p in params.items():
                p.grad = grad[name].clone()
            run.step()
        runs.append({name: p.detach() for name, p in params.items()})
    _same([runs[1]], [runs[0]])
