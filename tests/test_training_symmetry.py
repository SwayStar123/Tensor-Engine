"""The training map commutes exactly with a loss symmetry (task 122), and no loss symmetry covers a routed member.

The bit-for-bit test verifies the premise only: the executed training map commutes with loss symmetries, as the init
parity facts of `measurable` need when carried to trained weights. No engine rule reads it."""
import pytest
import torch
from scipy.stats import t as student

from tensor_engine.calculus import ADAM, Chain, executed_transforms
from tensor_engine.model_zoo import models as M
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives.route import UNCORRELATED_MEMBERS, UNCORRELATED_OWN_CHANGES, moe_block
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import _mean_loss      # no public mean loss: the one validate's measurements train with

BETAS, LR, EPS = (0.9, 0.99), 1e-2, 1e-8
SIZES = {"in": 8, "hidden": 16, "out": 4}


@pytest.fixture(autouse=True)
def float64():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def _models(graph, optimizer, sizes):
    """``seed -> GraphModel``: the engine's derivation and rules, computed once."""
    derivation = derive_for(graph, optimizer)
    rules = parameterize(derivation, optimizer)

    def build(seed):
        torch.manual_seed(seed)
        return GraphModel(graph, derivation, rules, Shape(sizes, AxisRatios(), {}))

    return build, derivation


def _train(model, optimizer, batch, steps):
    opt = EngineOptimizer(param_groups(model, LR, EPS, optimizer=optimizer, base_betas=BETAS))
    inputs, targets = batch
    for _ in range(steps):
        logits, _ = model(None, inputs=inputs)
        loss = _mean_loss(model.graph, logits, targets, targets.shape[0])
        opt.zero_grad()
        loss.backward()
        opt.step()


def _flip(model, unit):
    """g: negate hidden unit ``unit`` of the first layer: its writing row, bias entry and reading column."""
    with torch.no_grad():
        model.params["W_in__0"][unit] *= -1
        model.params["b_in__0"][unit] *= -1
        model.params["W_h1__0"][:, unit] *= -1


def _mlp_runs(act, optimizer, steps=3):
    graph = M.mlp(2, act, zero_bias=False)
    gen = torch.Generator().manual_seed(7)
    batch = ({"x": torch.randn(6, 1, SIZES["in"], generator=gen)}, torch.randint(0, SIZES["out"], (6, 1), generator=gen))
    build, _ = _models(graph, optimizer, SIZES)
    plain, flipped = build(0), build(0)
    _flip(flipped, unit=3)
    start = {k: v.detach().clone() for k, v in plain.params.items()}
    _train(plain, optimizer, batch, steps)
    assert all(not torch.equal(start[k], plain.params[k]) for k in start), "training must move every parameter"
    _train(flipped, optimizer, batch, steps)
    _flip(plain, unit=3)
    return plain.params, flipped.params


@pytest.mark.parametrize("transform", executed_transforms(), ids=lambda t: t.name)
def test_an_odd_activation_hidden_flip_commutes_with_every_executed_transform_bit_for_bit(transform):
    """tanh is odd, so negating a hidden unit (row, bias, column) leaves the loss unchanged: training from g theta_0
    equals g applied to training from theta_0 exactly, as the sign flip is exact in floating point."""
    plain, flipped = _mlp_runs("tanh", Chain(transform))
    assert [k for k in plain if not torch.equal(plain[k], flipped[k])] == []


def test_a_non_odd_activation_flip_is_no_symmetry_so_trained_runs_differ():
    """gelu is not odd: g changes the loss, so the trained parameters are not related by g."""
    plain, flipped = _mlp_runs("gelu", ADAM)
    assert not torch.equal(plain["W_out__0"], flipped["W_out__0"])


def _member_cosine(model, tokens):
    """Mean cosine between the two selected members' value outputs at each position (k = 2), the values and scores
    recorded at the route's inputs."""
    route = next(op for op in model.graph.ops if op.kind == "route")
    _, recorded = model(tokens, record=True)
    values, scores = recorded[route.inputs[1].name][0], recorded[route.inputs[0].name][0]
    values = values.reshape(-1, *values.shape[-2:])
    top = scores.reshape(-1, scores.shape[-1]).topk(route.attrs["top_dim"].base_size, dim=-1).indices
    top = top.unsqueeze(-1).expand(-1, -1, values.shape[-1])
    a, b = torch.nn.functional.normalize(values.gather(1, top), dim=-1).unbind(1)
    return (a * b).sum(-1).mean().item()


SEEDS, LEVEL = 6, 1e-3


def _moe_cosines(build, graph, tokens, steps, seeds=SEEDS):
    """Seed mean and standard error of `_member_cosine` after ``steps`` Adam steps toward one shared target."""
    target = torch.zeros_like(tokens)
    cosines = []
    for seed in range(seeds):
        model = build(seed)
        opt = EngineOptimizer(param_groups(model, LR, EPS, optimizer=ADAM, base_betas=BETAS))
        for _ in range(steps):
            logits, _ = model(tokens)
            loss = _mean_loss(graph, logits, target, tokens.shape[0])
            opt.zero_grad()
            loss.backward()
            opt.step()
        cosines.append(_member_cosine(model, tokens))
    c = torch.tensor(cosines)
    return c.mean().item(), (c.std() / seeds ** 0.5).item()


@pytest.mark.slow
def test_trained_selected_members_correlate_while_the_engine_still_states_them_uncorrelated():
    """No loss symmetry negates one routed member's output alone (the route sums w_e v_e), so nothing carries the init
    parity to the trained members: at init the cosine is 0 in expectation exactly (negating one independent member's
    weights negates it and keeps the init law), so its seed mean over the SEEDS independent seeds, over its standard
    error, is (approximately) Student t with SEEDS - 1 degrees of freedom and lies within that law's two-sided
    1 - LEVEL quantile of 0 (a false failure with probability LEVEL); after 10 Adam steps
    toward one shared target it is positive at over 10 standard errors, while the route still states the readings."""
    graph = moe_block()
    sizes = {"vocab": 64, "d_model": 32, "ff": 32, "experts": 4, "topk": 2, "shared_ff": 32}
    build, derivation = _models(graph, ADAM, sizes)
    tokens = torch.randint(0, sizes["vocab"], (2, 8), generator=torch.Generator().manual_seed(1))
    init, init_se = _moe_cosines(build, graph, tokens, steps=0)
    trained, trained_se = _moe_cosines(build, graph, tokens, steps=10)
    assert abs(init) < student.ppf(1 - LEVEL / 2, SEEDS - 1) * init_se
    assert trained > 10 * trained_se
    stated = {s.name for s in derivation.stated}
    assert {UNCORRELATED_MEMBERS.name, UNCORRELATED_OWN_CHANGES.name} <= stated
