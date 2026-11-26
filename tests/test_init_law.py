"""Init laws (`init_law`): the uniform and orthogonal draws on every stored layout, what each law states, and the
library path. The exponents under every law: `tests/test_conformance.py`; the unit-scaling constants:
`tests/test_constants.py`; the first-step constants: `tests/step_constants_cases.py`; the generated file:
`tests/test_codegen.py`."""

import math
from dataclasses import replace

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Graph, Mono, derive, derive_for, parameterize, trace, validate
from tensor_engine.objectives import CROSS_ENTROPY
from tests import bands
from tensor_engine.init_law import InitLaw, orthogonal_, plan_stated, stated, uniform_, vector_like
from tensor_engine.assumptions import RANDOM_BACKWARD_INDEPENDENCE, TRAINED_RANDOM_BACKWARD_INDEPENDENCE
from tensor_engine.model_zoo.models import mlp
from tensor_engine.step_constants import haar_inv_width, step_constants
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.model_zoo.torch_models import GPT
from tensor_engine.primitives.base import base_value
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import expected_quantities, measured, fired, off


@pytest.mark.parametrize("members, rows, cols", [(1, 64, 16), (1, 16, 64), (1, 32, 32), (3, 24, 8)])
def test_orthogonal_draw_has_the_entry_scale_and_an_exact_gram_matrix(members, rows, cols):
    std = 0.3
    w = orthogonal_(torch.empty(members, rows, cols, dtype=torch.float64), std, members, rows)
    assert w.pow(2).mean().sqrt().item() == pytest.approx(std, rel=1e-12)
    for member in w:
        gram = member.T @ member if rows >= cols else member @ member.T
        identity = torch.eye(min(rows, cols), dtype=torch.float64)
        assert torch.allclose(gram, std ** 2 * max(rows, cols) * identity, atol=1e-12)
    with pytest.raises(ValueError, match="is not 2 matrices of 5 rows"):
        orthogonal_(torch.empty(3, 4), std, 2, 5)


def _assert_orthogonal(w, members, rows, std=None, tol=1e-5):
    """Each of ``members`` stacked matrices of ``rows`` rows in ``w`` has every singular value equal to its entry RMS
    times sqrt(max(rows, cols)) (``tol``: the storage precision's; a Gaussian draw is off by O(1))."""
    for member in w.detach().double().reshape(members, rows, -1):
        rms = member.pow(2).mean().sqrt()
        values = torch.linalg.svdvals(member) / (rms * max(member.shape) ** 0.5)
        assert torch.allclose(values, torch.ones_like(values), atol=tol), values
        if std is not None:
            assert rms.item() == pytest.approx(std, rel=tol)


class Convolutions(nn.Module):
    def __init__(self, width, dtype=torch.float32):
        super().__init__()
        self.c1 = nn.Conv2d(3, width, 3, padding=1, dtype=dtype)
        self.c2 = nn.Conv2d(width, width, 3, padding=1, groups=4, dtype=dtype)
        self.c3 = nn.Conv2d(width, width, 3, padding=1, dtype=dtype)
        self.head = nn.Linear(width, 10, dtype=dtype)

    def forward(self, x):
        h = torch.relu(self.c3(torch.relu(self.c2(torch.relu(self.c1(x))))))
        return self.head(h.mean((2, 3)))


@pytest.fixture(scope="module")
def convolutions():
    traced = trace(Convolutions, lambda m: (torch.randn(2, 3, 8, 8),), (8, 16), {"x": "BCHW"})
    return traced, parameterize(derive(traced.graph), ADAM)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_traced_init_draws_each_stored_layout_orthogonal(dtype, convolutions):
    """Conv weights (out x in x kh x kw: one out x (in kh kw) matrix), a grouped conv (one matrix per group), a linear
    head and the biases (one column each), at any storage precision."""
    traced, rules = convolutions
    model = Convolutions(32, dtype)
    traced.init_(model, rules, {"width": 32}, init_law="orthogonal")
    plan = {name: value for name, kind, value in traced.init_plan(model, rules, {"width": 32}, "orthogonal")}
    for name, p in model.named_parameters():
        std, members, rows = plan[name]
        assert (members, rows) == ((4, 8) if name == "c2.weight" else (1, p.shape[0])), name
        _assert_orthogonal(p, members, rows, std, 1e-5 if dtype == torch.float32 else 5e-3)


def test_traced_init_refuses_a_model_built_at_another_scale(convolutions):
    """Stds and the matrix view are read at ``scale``; a model of another width is refused under either law."""
    traced, rules = convolutions
    for law in ("gaussian", "orthogonal"):
        with pytest.raises(ValueError, match="is not its shape at scale"):
            traced.init_(Convolutions(32), rules, {"width": 64}, init_law=law)


def test_traced_init_draws_a_transposed_embedding_orthogonal():
    """nn.Embedding stores the engine's (d, vocab) matrix as (vocab, d); a tied head reads the same matrix."""
    traced = trace(lambda w: GPT(w, tied=True), lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64), {"idx": "BT"})
    rules = parameterize(derive(traced.graph), ADAM)
    model = GPT(64, tied=True)
    traced.init_(model, rules, {"width": 64}, init_law="orthogonal")
    plan = {name: value for name, kind, value in traced.init_plan(model, rules, {"width": 64}, "orthogonal")}
    for name, p in model.named_parameters():
        if p.dim() == 2:
            _assert_orthogonal(p, 1, p.shape[0], plan[name][0])


def test_graph_model_draws_a_raw_stored_table_orthogonal():
    """A traced graph's GraphModel stores nn.Embedding's table raw, (vocab, d), and reads it through a transposing
    parameter map: the draw is orthogonal in that layout."""
    traced = trace(lambda w: GPT(w, tied=True), lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64), {"idx": "BT"})
    d = derive(traced.graph)
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    model = GraphModel(traced.graph, d, parameterize(d, ADAM), Shape(base, traced.ratios({"width": 32}), {}),
                       init_law="orthogonal")
    table = model.params["wte.weight__0"]
    assert table.shape == (64, 32)
    _assert_orthogonal(table, 1, 64)


def test_graph_model_draws_group_members_orthogonal_and_keeps_its_gaussian_draw():
    g = Graph()
    d, experts = g.dim("d", width=1), g.dim("experts", width=1)
    h = g.grouped(g.linear(g.input("tokens", g.dim("vocab")), d, "embed"), experts, d, "W_e")
    g.loss(g.linear(g.reshape(h, (g.dim("flat", width=2),), "flat"), g.dim("out"), "head"))
    d_ = derive(g)
    rules = parameterize(d_, ADAM)
    shape = Shape({"vocab": 16, "d": 32, "experts": 4, "flat": 128, "out": 8}, {"width": 1.0}, {})
    model = GraphModel(g, d_, rules, shape, init_law="orthogonal")
    _assert_orthogonal(model.params["W_e__0"], 4, 32)
    _assert_orthogonal(model.params["head__0"], 1, 8)
    torch.manual_seed(0)
    gaussian = GraphModel(g, d_, rules, shape)
    ops = {op.output.name: op for op in g.ops}
    torch.manual_seed(0)
    for name in ("embed", "W_e", "head"):          # parameter creation order
        op = ops[name]
        expected = torch.randn([shape.size(g, dim.name) for dim in op.param.shape]) * base_value(op, gaussian.ctx) \
            * gaussian.ctx.init_scale(op)
        assert torch.equal(gaussian.params[f"{name}__0"].detach(), expected), name


@pytest.mark.parametrize("classes, rows, cols, draws", [(16, 48, 12, 4000), (16, 12, 48, 4), (10, 30, 30, 4)])
def test_haar_inv_width_is_the_ratio_of_expectations(classes, rows, cols, draws):
    """`step_constants.haar_inv_width`: an orthogonal W (rows x cols, fan-in cols) after a fixed anisotropic Jacobian J
    to V logits takes V tr(H^2) / tr(H)^2, H = J W W^T J^T, to 1 + (V + 1) w' (exactly unchanged when fan-in >=
    fan-out, so a few draws suffice there)."""
    torch.manual_seed(0)
    jacobian = torch.randn(classes, rows, dtype=torch.float64) * torch.linspace(0.2, 2.0, rows, dtype=torch.float64)
    gram = jacobian @ jacobian.T
    w = ((classes * torch.trace(gram @ gram) / torch.trace(gram) ** 2).item() - 1) / (classes + 1)
    maps = orthogonal_(torch.empty(draws, rows, cols, dtype=torch.float64), 1.0, draws, rows)
    h = jacobian @ maps @ maps.transpose(1, 2) @ jacobian.T
    tr_h, tr_h2 = torch.diagonal(h, dim1=1, dim2=2).sum(-1), (h * h).sum((1, 2))
    measured = classes * tr_h2.mean().item() / tr_h.mean().item() ** 2
    predicted = 1 + (classes + 1) * haar_inv_width(w, cols, rows)
    assert measured == pytest.approx(predicted, rel=5 * (tr_h2.std() / tr_h2.mean()).item() / draws ** 0.5 + 1e-9)


@pytest.mark.parametrize("hidden", [32, 256])
def test_first_step_constants_read_the_orthogonal_readout_anisotropy(hidden):
    """A parameter just below a readout of fan-in d to V logits: logit moment 1 + (V + 1) / d under Gaussian init
    (`readout_coherence`), 1 + (V + 1) haar_inv_width(0, d, V) under orthogonal init, exactly 1 when d >= V."""
    graph = mlp(depth=2)
    d = derive_for(graph, ADAM)
    shape = Shape({"in": 32, "hidden": hidden, "out": 64}, {"width": 1.0}, {})
    moments = {}
    for law in ("gaussian", "orthogonal"):
        model = GraphModel(graph, d, parameterize(d, ADAM), shape, init_law=law)
        out = step_constants(model, ADAM, batch=4, betas=DEFAULT_BETAS)
        moments[law] = {key[0]: p.logit_moment for key, p in out.params.items()}["b_h1"]
    assert moments["gaussian"] == pytest.approx(1 + 65 / hidden)
    assert moments["orthogonal"] == pytest.approx(1 + 65 * haar_inv_width(0.0, hidden, 64))
    assert (moments["orthogonal"] == 1.0) == (hidden >= 64)


def test_orthogonal_init_changes_the_executed_readout_anisotropy_as_predicted():
    """On the executed model (gelu MLP, 512 logits behind width 64), the realised V tr(H^2) / tr(H)^2 of b_h1's Jacobian
    to the logits differs between the laws by what `step_constants` predicts (`haar_inv_width` against
    `readout_coherence`: 9.02 - 8.00). Each law's own moment is about twice the prediction (the activation's derivative
    spread, not counted by either); the difference cancels it, and the Gaussian recursion would predict none."""
    graph = mlp(depth=2, act="gelu", biases=True)
    d = derive_for(graph, ADAM)
    rules = parameterize(d, ADAM)
    shape = Shape({"in": 32, "hidden": 64, "out": 512}, {"width": 1.0}, {})
    predicted, realised, half = {}, {}, {}
    for law in ("gaussian", "orthogonal"):
        out = step_constants(GraphModel(graph, d, rules, shape, init_law=law), ADAM, betas=DEFAULT_BETAS)
        predicted[law] = {key[0]: p.logit_moment for key, p in out.params.items()}["b_h1"]
        num, den = [], []
        for seed in range(200):
            torch.manual_seed(seed)
            model = GraphModel(graph, d, rules, shape, init_law=law).double()
            pre = model(None, record=True, inputs={"x": torch.randn(1, 1, 32, dtype=torch.float64)})[1]["b_h1"][0]
            pre = pre.reshape(-1).requires_grad_()
            (slope,) = torch.autograd.grad(torch.nn.functional.gelu(pre).sum(), pre)
            jacobian = model.params["W_out__0"].detach() * slope
            gram = jacobian.T @ jacobian                  # J.T @ J and J @ J.T have the same nonzero spectrum
            num.append(512 * gram.square().sum().item())
            den.append(gram.trace().item() ** 2)
        realised[law] = sum(num) / sum(den)
        half[law] = bands.ratio(num, den, realised[law])       # the gap of two estimated ratios: each one's delta method
    assert predicted["gaussian"] - predicted["orthogonal"] == pytest.approx(1.0156, abs=1e-3)
    gap = realised["gaussian"] - realised["orthogonal"]
    assert abs(gap - (predicted["gaussian"] - predicted["orthogonal"])) < math.hypot(*half.values())


class MLP(nn.Module):
    """The README's library-workflow model."""
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))


# Finite-size allowance (`validate.off`): widths 64-256 around two tanh layers, the layers' subleading terms; and the
# seeds giving every check k se within it (`validate.off`'s power rule)
MODULE_SIZES, MODULE_SEEDS = 0.4, 40


def _module_checks(init_law, seeds, edit=lambda rules: rules):
    def example(model):
        return (torch.randn(2, 8),)

    traced = trace(MLP, example, widths=(4, 8), layouts={"x": "BF"})
    d = derive(traced.graph)
    checks = validate.module_conformance(MLP, example, traced, d, edit(parameterize(d, ADAM)), ADAM, ratios=(4, 8, 16),
                                         seeds=seeds, init_law=init_law)
    stepped = {(q, name) for q in ("step", "own", "update", "eps", "decay", "signal", "init") for name in d.params
               if name in traced.graph.params}
    assert measured(checks["width"]) - expected_quantities(traced.graph) == {("forward", "x")} | stepped  # and input
    return checks["width"]


@pytest.mark.parametrize("init_law", ["uniform", "orthogonal"])
def test_traced_module_exponents_hold_under_non_gaussian_init(init_law):
    """The library path: `Traced.init_(init_law=...)` on the user's own module, checked by `module_conformance` as the
    README checks the Gaussian init."""
    assert off(_module_checks(init_law, MODULE_SEEDS), MODULE_SIZES) == []


def test_the_module_gate_fires_on_a_mutated_init():
    """The middle layer's lr raised by n^1: its own per-step change at its use leaves the engine's exponent."""
    def mutate(rules):
        rule = rules["fc2.weight"]
        rules["fc2.weight"] = replace(rule, lr=rule.lr + Mono.of(width=1))
        return rules

    assert any(f.startswith("own     fc2.weight ") for f in fired(_module_checks("uniform", 8, mutate), MODULE_SIZES))


def test_uniform_draw_is_bounded_with_the_moments_of_the_uniform_law():
    """U(-b, b), b = sqrt(3) std: the bound is exact; the mean, mean square and kurtosis m4 / m2^2 (9/5; a Gaussian's is
    3) sit within the band of their null standard deviations (three banded checks), from the moments mu_k = b^k / (k + 1) of the law (delta method for the
    kurtosis, whose estimator depends on the sample's m2 and m4)."""
    std, n = 0.3, 400 * 500
    torch.manual_seed(0)
    w = uniform_(torch.empty(400, 500, dtype=torch.float64), std)
    assert w.abs().max().item() <= 3 ** 0.5 * std
    assert w.abs().max().item() > 0.999 * 3 ** 0.5 * std            # the bound is attained, not a smaller support
    mu = {k: (3 ** 0.5 * std) ** k / (k + 1) for k in (2, 4, 6, 8)}
    assert mu[2] == pytest.approx(std ** 2)
    assert abs(w.mean().item()) < bands.gaussian_mean(n, std, tests=3)
    low, high = bands.uniform_mean_square(n, tests=3)
    assert low <= w.pow(2).mean().item() / mu[2] <= high
    var_kurtosis = ((mu[8] - mu[4] ** 2) / mu[2] ** 4 + 4 * mu[4] ** 2 * (mu[4] - mu[2] ** 2) / mu[2] ** 6
                    - 4 * mu[4] * (mu[6] - mu[4] * mu[2]) / mu[2] ** 5) / n
    kurtosis = (w.pow(4).mean() / w.pow(2).mean() ** 2).item()
    assert abs(kurtosis - 9 / 5) < bands.z(3) * var_kurtosis ** 0.5
    assert abs(kurtosis - 3) > 100 * var_kurtosis ** 0.5            # and it separates the law from a Gaussian draw


def test_traced_init_draws_uniform_on_every_random_parameter(convolutions):
    """Plan kind "uniform" with the rule's std; every entry within sqrt(3) std (a Gaussian would exceed it), the sample
    RMS near std; the plan differs from the Gaussian one only in the kind."""
    traced, rules = convolutions
    model = Convolutions(32)
    scale = {"width": 32}
    torch.manual_seed(0)
    traced.init_(model, rules, scale, init_law="uniform")
    plan = {name: (kind, value) for name, kind, value in traced.init_plan(model, rules, scale, "uniform")}
    gaussian = {name: (kind, value) for name, kind, value in traced.init_plan(model, rules, scale, "gaussian")}
    assert {name for name, (kind, _) in plan.items() if kind == "uniform"} == {
        name for name, (kind, _) in gaussian.items() if kind == "normal"} != set()
    tests = sum(kind != "zero" for kind, _ in plan.values())
    for name, p in model.named_parameters():
        kind, std = plan[name]
        if kind == "zero":
            assert not p.any(), name
            continue
        assert p.abs().max().item() <= 3 ** 0.5 * std * (1 + 1e-6), name
        low, high = bands.uniform_mean_square(p.numel(), tests)       # the mean square of iid entries: its exact law
        assert low <= p.pow(2).mean().item() / std ** 2 <= high, name
        assert (kind, std) == ("uniform", gaussian[name][1]), name


@pytest.mark.parametrize("law", [law.value for law in InitLaw])
def test_traced_init_returns_the_stated_assumptions(law, convolutions):
    traced, rules = convolutions
    model = Convolutions(32)
    plan = traced.init_plan(model, rules, {"width": 32}, law)
    got = traced.init_(model, rules, {"width": 32}, init_law=law)
    assert got == stated(law, traced.graph) + plan_stated(plan)
    assert (stated(law, traced.graph) != ()) == (law != "gaussian")
    assert [s.name for s in plan_stated(plan)] == ["module init redrawn"]


def test_graph_model_draws_uniform_with_the_gaussian_draws_std():
    graph = mlp(depth=2, zero_bias=False)
    d = derive(graph)
    rules = parameterize(d, ADAM)
    shape = Shape({"in": 32, "hidden": 128, "out": 16}, {"width": 1.0}, {})
    torch.manual_seed(0)
    model = GraphModel(graph, d, rules, shape, init_law="uniform")
    assert any(p.numel() >= 200 for p in model.params.values())
    for op in graph.ops:
        if op.param is not None:
            bound = 3 ** 0.5 * base_value(op, model.ctx) * model.ctx.init_scale(op)
            w = model.params[f"{op.param.name}__0"].detach()
            assert w.abs().max().item() <= bound * (1 + 1e-6), op.param.name
            if w.numel() >= 200:
                assert w.abs().max().item() > 0.9 * bound, op.param.name


def _hidden_only():
    g = Graph()
    d = g.dim("d", width=1)
    h = g.norm(g.linear(g.input("x", d), d, "W1"), "ln")
    g.loss(g.linear(g.act(h, "relu"), d, "W2"), CROSS_ENTROPY)
    return g


def test_vector_like_parameters_are_those_whose_fan_does_not_grow():
    """Derived from the scaling axes of the fans: the fixed-fan input map and readout and the random biases are
    vector-like, the hidden matrix is not, a norm's gain and zero-initialised biases are not drawn at all. A graph with
    only hidden matrices has none."""
    assert vector_like(mlp(depth=2, zero_bias=False)) == ["W_in", "W_out", "b_h1", "b_in", "b_out"]
    assert vector_like(mlp(depth=2)) == ["W_in", "W_out"]
    assert vector_like(_hidden_only()) == []


def test_stated_names_what_each_law_covers_and_the_vector_like_set():
    graph = mlp(depth=2, zero_bias=False)
    assert stated(InitLaw.GAUSSIAN, graph) == ()
    uniform, *regimes = stated("uniform", graph)
    orthogonal, *again = stated(InitLaw.ORTHOGONAL, graph)
    # `backward_scale` certifies Gaussian draws only: the backward regimes it replaces are stated again
    assert regimes == again == [RANDOM_BACKWARD_INDEPENDENCE, TRAINED_RANDOM_BACKWARD_INDEPENDENCE]
    assert "netsor_general_master_univ" in uniform.statement and "netsor_layered_haar" in orthogonal.statement
    for claim in ("square hidden matrices", "not covered: rectangular", "formalised for tanh only",
                  "netsor_layered_univ", "`uniform_` draws them uniform: not covered"):
        assert claim in uniform.statement
    for claim in ("square matrices, any pseudo-Lipschitz nonlinearity", "not covered: rectangular members",
                  "can differ"):
        assert claim in orthogonal.statement
    for statement in (uniform.statement, orthogonal.statement):
        assert "vector-like parameters (W_in, W_out, b_h1, b_in, b_out)" in statement
        assert "W_h1" not in statement
    assert "vector-like" not in stated("uniform", _hidden_only())[0].statement


class _Scaled(nn.Module):
    """A linear layer, a LayerScale-style constant gain 0.1 and a bias -4, then a readout."""
    def __init__(self, width):
        super().__init__()
        self.inp, self.out = nn.Linear(8, width), nn.Linear(width, 4)
        self.scale = nn.Parameter(torch.full((width,), 0.1))
        self.shift = nn.Parameter(torch.full((width,), -4.0))

    def forward(self, x):
        return self.out(torch.tanh(self.inp(x) * self.scale + self.shift))


def test_traced_constants_start_where_the_module_does_and_predict_reads_them():
    """`Traced.engine_model` keeps the module's constant gain 0.1 and bias -4 (`Traced.base_values`), its draws at the
    trace's std, and `predict`'s gain value (`init_value`) is the executed one."""
    from tensor_engine.primitives.base import init_value
    traced = trace(_Scaled, lambda m: (torch.randn(4, 8),), widths=(16, 32), layouts={"x": "BF"},
                   objective=CROSS_ENTROPY)
    derivation = derive(traced.graph)
    rules = parameterize(derivation, ADAM)
    model = traced.engine_model(dict(traced.bases), rules, derivation)
    stored = {key.rsplit("__", 1)[0]: p.detach() for key, p in model.params.items()}
    gain = next(op for op in traced.graph.ops if op.param is not None and op.param.name == "scale")
    assert torch.all(stored["shift"] == -4.0)
    assert torch.allclose(stored["scale"], torch.tensor(0.1, dtype=torch.float64))
    assert init_value(gain, model.ctx) == pytest.approx(0.1 * model.ctx.multiplier(gain), rel=1e-6)
    assert traced.base_values()["inp.weight"] == pytest.approx(float(traced.base_init["inp.weight"][1]))


class _Shifted(nn.Module):
    """A constant bias (-4) on a zero-mean pre-activation and on a sigmoid's (positive-mean) output."""
    def __init__(self, width, after_sigmoid: bool, value: float = -4.0):
        super().__init__()
        self.inp, self.out, self.after_sigmoid = nn.Linear(8, width, bias=False), nn.Linear(width, 4), after_sigmoid
        self.shift = nn.Parameter(torch.full((width,), value))

    def forward(self, x):
        h = self.inp(x)
        return self.out(torch.tanh((torch.sigmoid(h) if self.after_sigmoid else h) + self.shift))


@pytest.mark.parametrize("after_sigmoid", [False, True])
def test_a_traced_constant_bias_is_predicted_on_a_zero_mean_input_and_refused_otherwise(after_sigmoid):
    """x - 4 on a zero-mean x at two positions: predict reads RMS sqrt(E x^2 + 16) and cross-position correlation
    16 / (E x^2 + 16) (x's positions independent, the constant shared), each the executed one over 64 seeds' draws
    (band 4 se), and the first-step rule, which reads a bias as an independent zero-mean draw, refuses the constant; on
    sigmoid(x) (mean 1/2) E (x - 4)^2 reads E x, which the moments do not carry: predict refuses it."""
    from tensor_engine.errors import DerivationError, FirstStepRefused
    from tensor_engine.step_constants import step_constants
    traced = trace(lambda w: _Shifted(w, after_sigmoid), lambda m: (torch.randn(4, 8),), widths=(16, 32),
                   layouts={"x": "BF"}, objective=CROSS_ENTROPY)
    derivation = derive(traced.graph)
    rules = parameterize(derivation, ADAM)
    model = traced.engine_model(dict(traced.bases), rules, derivation)
    (bias,) = [op for op in traced.graph.ops if op.param is not None and op.param.name == "shift"]
    if after_sigmoid:
        with pytest.raises(DerivationError, match="not certified zero-mean"):
            model.predicted_rms(2)
        return
    with pytest.raises(FirstStepRefused, match="read as an independent zero-mean draw"):
        step_constants(model, ADAM, betas=DEFAULT_BETAS, batch=4, seq_len=2)
    ((predicted, rho),) = model.predicted_rms(2, with_rho=True)[bias.output.name]
    rms, corr = [], []
    for seed in range(64):
        torch.manual_seed(seed)
        net = traced.engine_model(dict(traced.bases), rules, derivation)
        _, recorded = net(None, record=True, inputs={"x": torch.randn(256, 2, 8, dtype=torch.float64)})
        y = recorded[bias.output.name][0]
        rms.append(float(y.pow(2).mean().sqrt()))
        corr.append(float((y[:, 0] * y[:, 1]).mean() / y.pow(2).mean()))
    rms, corr = torch.tensor(rms, dtype=torch.float64), torch.tensor(corr, dtype=torch.float64)
    assert abs(corr.mean() - rho) <= bands.mean(corr.numpy(), 2), (rho, corr.mean())
    assert abs(rms.mean() - predicted) <= bands.mean(rms.numpy(), 2), (predicted, rms.mean())
