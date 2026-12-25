"""A traced parameter's base init law (`init_law.base_law`, two seeded builds): zero-mean draws are redrawn from the init
law, deterministic tables and nonzero means are kept and rescaled to the rule's RMS (`Traced.init_`, codegen)."""
import itertools

import pytest
import torch
from scipy.stats import f, t
from torch import nn

from tensor_engine.parameterization import coefficient_premises
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.codegen import generate
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import trace
from tensor_engine.init_law import MEAN_RESOLUTION, ZERO_MEAN_ALPHA, base_law, mean_resolution, rms

KEPT = ("log_bias", "slopes", "shift")


class Tables(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.lin = nn.Linear(width, width)
        self.log_bias = nn.Parameter(torch.log(torch.arange(1, width + 1, dtype=torch.float32)))
        self.slopes = nn.Parameter(2.0 ** (-8.0 * torch.arange(1, width + 1) / width))     # ALiBi-style
        self.shift = nn.Parameter(0.5 + 0.1 * torch.randn(width))                         # random, nonzero mean

    def forward(self, x):
        return (self.lin(x) + self.log_bias) * self.slopes + self.shift


def example(model):
    return (torch.randn(4, model.lin.in_features),)


@pytest.fixture(scope="module")
def setup():
    traced = trace(Tables, example, (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
    derivation = derive_for(traced.graph, ADAM)
    return traced, derivation, parameterize(derivation, ADAM)


def base_model():
    torch.manual_seed(0)          # the trace's base build is its first seed-0 draw
    return Tables(16)


def test_tables_and_nonzero_means_are_kept_draws_redrawn(setup):
    traced, _, _ = setup
    assert {name: kind for name, (kind, _) in traced.base_init.items()} == {
        "lin.weight": "normal", "lin.bias": "normal", "log_bias": "rescaled", "slopes": "rescaled", "shift": "rescaled"}
    base = base_model()
    for name in KEPT:
        assert traced.base_init[name][1] == rms(getattr(base, name))


def test_init_keeps_the_module_tensor_at_base_scale(setup):
    traced, derivation, rules = setup
    model, base = base_model(), base_model()
    stated = traced.init_(model, rules, {"width": 16})
    for name in KEPT:
        assert torch.equal(getattr(model, name), getattr(base, name)), name
    assert float(model.shift.mean()) == pytest.approx(0.5, abs=0.1)
    assert not torch.equal(model.lin.weight, base.lin.weight)       # redrawn
    kept = next(s for s in stated if s.name == "module init kept")
    redrawn = next(s for s in stated if s.name == "module init redrawn")
    assert kept.at == ("log_bias", "shift", "slopes")
    assert redrawn.at == ("lin.bias", "lin.weight")


def test_init_rescales_the_module_tensor_to_the_rules_rms(setup):
    traced, derivation, rules = setup
    model = Tables(64)
    built = {name: getattr(model, name).detach().clone() for name in KEPT}
    traced.init_(model, rules, {"width": 64})
    ratios = traced.ratios({"width": 64})
    for name in KEPT:
        p = getattr(model, name)
        target = traced.base_init[name][1] * rules[name].init_std.value(ratios)
        assert rms(p) == pytest.approx(target, rel=1e-6), name
        assert torch.equal(p, built[name] * (target / rms(built[name]))), name


def test_codegen_runtime_matches_init(setup):
    traced, derivation, rules = setup
    model = Tables(64)
    code = generate(traced, model, rules, {"width": 64}, 1e-3, 1e-8, premises=coefficient_premises(derivation),
                    base_betas=(0.9, 0.99), reference=traced.bases)
    assert {name for name, kind, _ in code.init if kind == "rescaled"} == set(KEPT)
    assert code.stated == traced.init_(Tables(64), rules, {"width": 64})
    engine, generated = Tables(64), Tables(64)
    generated.load_state_dict(engine.state_dict())
    torch.manual_seed(1)
    traced.init_(engine, rules, {"width": 64})
    torch.manual_seed(1)
    code.load()["init_"](generated)
    for key, value in engine.state_dict().items():
        assert torch.equal(value, generated.state_dict()[key]), key


def test_kept_init_of_a_zero_tensor_is_refused(setup):
    traced, derivation, rules = setup
    model = Tables(32)
    with torch.no_grad():
        model.slopes.zero_()
    before = {key: value.clone() for key, value in model.state_dict().items()}
    code = generate(traced, Tables(32), rules, {"width": 32}, 1e-3, 1e-8, premises=coefficient_premises(derivation),
                    base_betas=(0.9, 0.99), reference=traced.bases)
    for init in (lambda: traced.init_(model, rules, {"width": 32}), lambda: code.load()["init_"](model)):
        with pytest.raises(ValueError, match="slopes"):
            init()
        assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())


class Shifted(nn.Module):
    """A hidden matrix (fan-in growing with width) drawn with a nonzero mean."""

    def __init__(self, width):
        super().__init__()
        self.lin = nn.Linear(width, width)
        nn.init.uniform_(self.lin.weight, 0, 2 / width)

    def forward(self, x):
        return self.lin(x)


def test_kept_init_of_a_growing_fan_in_is_refused():
    traced = trace(Shifted, example, (16, 32), {"x": "BF"}, objective=CROSS_ENTROPY)
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    assert traced.base_init["lin.weight"][0] == "rescaled"
    with pytest.raises(FrontendError, match="lin.weight: a use sums over a growing fan-in"):
        traced.init_(Shifted(32), rules, {"width": 32})
    with pytest.raises(FrontendError, match="lin.weight: a use sums over a growing fan-in"):
        generate(traced, Shifted(32), rules, {"width": 32}, 1e-3, 1e-8, premises=coefficient_premises(derivation),
                 base_betas=(0.9, 0.99), reference=traced.bases)


def test_a_build_that_names_parameters_differently_per_call_is_refused():
    calls = itertools.count()

    class Renamed(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.lin = nn.Linear(width, width)
            # the three traced builds name it "a", the base redrawn under another seed "b"
            setattr(self, "a" if next(calls) < 3 else "b", nn.Parameter(torch.arange(1.0, width + 1)))

        def forward(self, x):
            return self.lin(x) * (self.a if hasattr(self, "a") else self.b)

    with pytest.raises(FrontendError, match="not reproducible"):
        trace(Renamed, example, (16, 32), {"x": "BF"})


DRAWS = {
    "gaussian": lambda shape: torch.randn(shape),
    "kaiming uniform": lambda shape: nn.init.kaiming_uniform_(torch.empty(shape)),
    "orthogonal": lambda shape: nn.init.orthogonal_(torch.empty(shape)),
}


@pytest.mark.parametrize("law", DRAWS)
@pytest.mark.parametrize("shape", [(2, 4), (8, 8), (32, 16)])
def test_zero_mean_draws_are_read_as_draws(law, shape):
    torch.manual_seed(0)
    kinds = [base_law(DRAWS[law](shape), DRAWS[law](shape))[0] for _ in range(300)]
    assert set(kinds) == {"normal"}


def test_too_few_entries_are_kept_and_the_bound_is_the_tests_resolution():
    """A draw is read from the first numel whose pooled t test resolves a mean of `MEAN_RESOLUTION` stds."""
    torch.manual_seed(0)
    first = next(n for n in range(1, 100) if mean_resolution(2 * n) <= MEAN_RESOLUTION)
    assert mean_resolution(2 * first) == pytest.approx(t.isf(ZERO_MEAN_ALPHA / 2, 2 * first - 1) / (2 * first) ** 0.5)
    for numel, kind in ((first - 1, "rescaled"), (first, "normal")):
        assert {base_law(torch.randn(numel), torch.randn(numel))[0] for _ in range(300)} == {kind}


@pytest.mark.parametrize("numel", [64, 1024, 16384])
def test_a_nonzero_mean_is_detected(numel):
    """Power: a mean whose expected ratio 1 + 2 mu^2 exceeds the F threshold's excess four times is always detected,
    as is torch.rand's mean 1/2."""
    excess = f.isf(ZERO_MEAN_ALPHA, numel, numel) - 1
    mu = (2 * excess) ** 0.5
    torch.manual_seed(0)
    for _ in range(100):
        assert base_law(mu + torch.randn(numel), mu + torch.randn(numel))[0] == "rescaled"
        assert base_law(torch.rand(numel), torch.rand(numel))[0] == "rescaled"


def test_a_vector_repeated_in_every_row_is_kept():
    """One random vector repeated in every row (d x d) is outside the i.i.d. null: its columns' scales differ as
    single entries', not as d of them."""
    d = 32
    torch.manual_seed(0)
    laws = [base_law(torch.randn(d).expand(d, d).clone(), torch.randn(d).expand(d, d).clone()) for _ in range(300)]
    assert {law[0] for law in laws} == {"rescaled"}
    assert all("unequal scales along dim 1" in law.reason or "a mean" in law.reason for law in laws)


class Gated(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.lin = nn.Linear(width, width)
        nn.init.constant_(self.lin.bias, 0.5)
        self.out = nn.Linear(width, width, bias=False)
        nn.init.constant_(self.out.weight, -0.3)
        self.alpha = nn.Parameter(torch.full((1,), 0.01))

    def forward(self, x):
        return self.out(torch.sigmoid(self.lin(x) * self.alpha))


CONSTANTS = {"alpha": 0.01, "lin.bias": 0.5, "out.weight": -0.3}


@pytest.mark.parametrize("width", [16, 64])
def test_constant_inits_execute_and_are_read_as_the_module_keeps_them(width):
    """A gain's 0.01, a bias's 0.5 and a weight's -0.3 (ops that otherwise draw) start in the engine's executor as
    `Traced.init_` keeps them in the user's module, at the base and a scaled build, whether or not the build passes the
    trace's base stds; the predictions read their RMS (`stored_std`) and the first-step reading the gain's value
    (`init_gain`); the infinite-width limit refuses the growing constant matrix it does not model."""
    from tensor_engine.errors import LimitRefusal
    from tensor_engine.primitives.base import init_gain, stored_std
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.tp.program import LimitModel
    traced = trace(Gated, lambda m: (torch.randn(4, m.lin.in_features),), (16, 32), {"x": "BF"},
                   objective=CROSS_ENTROPY)
    assert {name: traced.base_init[name] for name in CONSTANTS} == {
        name: ("const", pytest.approx(value)) for name, value in CONSTANTS.items()}
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    module = Gated(width)
    traced.init_(module, rules, {"width": width})
    kept = dict(module.named_parameters())
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    plain = GraphModel(traced.graph, derivation, rules, Shape(base, traced.ratios({"width": width}), {}))
    for engine in (traced.engine_model({"width": width}, rules, derivation), plain):
        for name in CONSTANTS:
            executed = engine.params[f"{name}__0"].detach().to(kept[name].dtype)
            assert torch.equal(executed, kept[name].detach()), (name, executed, kept[name])
        for op in (op for op in traced.graph.ops if op.param is not None and op.param.name in CONSTANTS):
            assert stored_std(op, engine.ctx) == pytest.approx(float(kept[op.param.name].abs().max()))
            if op.param.name == "alpha":
                assert init_gain(op, engine.ctx) == pytest.approx(float(kept["alpha"]))
    with pytest.raises(LimitRefusal, match="out.weight: a growing matrix of a traced constant init"):
        LimitModel(traced.graph, derivation, rules, ADAM, base, None, {"width": 4.0})


class Mixed(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        self.w = nn.Parameter(torch.full((1,), 0.0))

    def forward(self, x):
        return torch.lerp(self.a(x), self.b(x), self.w)


@pytest.mark.parametrize("gauge", ["mup", "unit"])
def test_a_zero_constant_mix_weight_executes_at_zero_in_either_gauge(gauge):
    """A lerp weight's constant 0 (not a `zero_init` op) starts at 0 in the engine's executor as in the module that
    `Traced.init_` sets up, unit scaling included, and its predicted RMS reads 0."""
    from tensor_engine.parameterization import UnitInit, factor_branches
    from tensor_engine.primitives.base import stored_std
    traced = trace(Mixed, lambda m: (torch.randn(4, m.a.in_features),), (16, 32), {"x": "BF"},
                   objective=CROSS_ENTROPY)
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM, *([UnitInit()] if gauge == "unit" else []))
    module = Mixed(64)
    seq_len = 4 if gauge == "unit" else None
    if gauge == "unit":
        traced.apply_multipliers(module, rules, {"width": 64}, derivation.factors, branches=factor_branches(derivation),
                                 derivation=derivation, seq_len=seq_len)
    traced.init_(module, rules, {"width": 64})
    engine = traced.engine_model({"width": 64}, rules, derivation, seq_len=seq_len)
    assert float(module.w) == 0.0
    assert float(engine.params["w__0"]) == 0.0
    op = next(op for op in traced.graph.ops if op.param is not None and op.param.name == "w")
    assert stored_std(op, engine.ctx) == 0.0


# The init reader decides from the tensor's law or refuses; it never silently redraws what the module set.

X = torch.randn(32, 8, generator=torch.Generator().manual_seed(0))


class Net(nn.Module):
    """fc1 (fixed fan-in), fc2 (growing fan-in), a two-entry gate; ``init`` edits the fresh module."""

    def __init__(self, width, init=None, gate=None):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)
        self.gate = nn.Parameter(torch.ones(2) if gate is None else gate())
        if init:
            init(self)

    def forward(self, x):
        return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x))))) * self.gate


def net(widths=(4, 8), **kw):
    build = lambda width: Net(width, **kw)
    traced = trace(build, lambda m: (X,), widths, {"x": "BF"})
    derivation = derive_for(traced.graph, ADAM)
    return traced, derivation, parameterize(derivation, ADAM), build


def groups(traced, rules, model, width):
    return traced.param_groups(model, rules, {"width": width}, 3e-3, 1e-8, ADAM, reference={"width": 8},
                               base_betas=(0.9, 0.99))


def test_a_small_parameter_with_a_mean_is_kept():
    """Two entries cannot show a zero mean: U[0.5, 1.5) is kept (rescaled), not redrawn."""
    traced, _, rules, build = net(gate=lambda: torch.rand(2) + 0.5)
    assert traced.base_init["gate"][0] == "rescaled"
    assert "too few entries" in traced.base_init["gate"].reason
    model = build(16)
    own = model.gate.detach().clone()
    stated = traced.init_(model, rules, {"width": 16})
    assert torch.allclose(model.gate / model.gate.norm(), own / own.norm())
    kept = next(s for s in stated if s.name == "module init kept")
    assert any(reason.startswith("gate: too few entries") for reason in kept.reasons)


@pytest.mark.parametrize("entries", [1, 2, 64])
def test_a_random_constant_fill_is_kept_not_read_as_the_traces_constant(entries):
    """One random value is no constant: the build's own value is kept, at the base draw's size."""
    fill = lambda: (torch.rand(1) + 1.0).expand(entries).clone()
    torch.manual_seed(0)
    law = base_law(fill(), fill())
    assert law[0] == "rescaled" and "one random value" in law.reason
    assert base_law(torch.full((entries,), 1.5), torch.full((entries,), 1.5)) == ("const", 1.5)
    traced, _, rules, build = net(gate=lambda: (torch.rand(1) - 0.5).expand(2).clone())
    assert traced.base_init["gate"][0] == "rescaled"
    for seed in (10, 11, 12):
        torch.manual_seed(seed)
        model = build(16)
        sign = model.gate.detach().sign()
        traced.init_(model, rules, {"width": 16})
        assert torch.equal(model.gate.detach().sign(), sign)
        assert model.gate.detach().abs().tolist() == pytest.approx([traced.base_init["gate"][1]] * 2)


@pytest.mark.parametrize("init", [lambda m: nn.init.uniform_(m.fc2.weight, 0, 1),
                                  lambda m: nn.init.normal_(m.fc2.weight, 0.5, 1.0)], ids=["uniform01", "mean_half"])
@pytest.mark.parametrize("widths", [(4, 8), (16, 32)])
def test_a_mean_is_never_redrawn_whatever_the_base_width(init, widths):
    """One verdict for one init: where the base build is too small to show the mean, the target's own tensor does."""
    traced, _, rules, build = net(widths, init=init)
    with pytest.raises(FrontendError, match="fc2.weight"):
        traced.init_(build(64), rules, {"width": 64})


def test_a_padding_row_is_kept():
    class Tokens(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embed = nn.Embedding(32, width, padding_idx=0)
            self.head = nn.Linear(width, 32, bias=False)

        def forward(self, ids):
            return self.head(torch.tanh(self.embed(ids)))

    ids = torch.randint(0, 32, (8, 16), generator=torch.Generator().manual_seed(0))
    traced = trace(Tokens, lambda m: (ids,), (16, 32), {"ids": "BT"}, objective=CROSS_ENTROPY)
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    assert traced.base_init["embed.weight"][0] == "rescaled"
    assert "exactly zero" in traced.base_init["embed.weight"].reason
    model = Tokens(64)
    traced.init_(model, rules, {"width": 64})
    assert not model.embed.weight[0].any()
    assert model.embed.weight[1:].ne(0).all()


def _zero_rows(m):
    with torch.no_grad():
        m.fc2.weight[: m.fc2.weight.shape[0] // 2].zero_()


def _scale_rows(m):
    with torch.no_grad():
        m.fc1.weight[: m.fc1.weight.shape[0] // 2] *= 100


def test_zero_rows_of_a_growing_matrix_are_refused():
    traced, _, rules, build = net(init=_zero_rows)
    assert "exactly zero" in traced.base_init["fc2.weight"].reason
    with pytest.raises(FrontendError, match="fc2.weight: a use sums over a growing fan-in"):
        traced.init_(build(64), rules, {"width": 64})


def test_row_blocks_of_unequal_scale_are_kept():
    traced, _, rules, build = net(init=_scale_rows)
    assert traced.base_init["fc1.weight"][0] == "rescaled"
    assert "unequal scales along dim 0" in traced.base_init["fc1.weight"].reason
    model = build(16)
    traced.init_(model, rules, {"width": 16})
    assert model.fc1.weight[:8].std() / model.fc1.weight[8:].std() > 50


@pytest.mark.parametrize("edit, found", [
    (lambda m: nn.init.uniform_(m.fc2.weight, 0, 1), "a mean of"),
    (_zero_rows, "exactly zero"),
    (_scale_rows, "unequal scales along dim 0"),
    (lambda m: nn.init.normal_(m.gate), "entries that differ"),
], ids=["mean", "zeros", "scales", "constant"])
def test_init_refuses_to_overwrite_structure_set_after_the_trace(edit, found):
    """`init_` reads the build's own tensor before it redraws or fills it."""
    traced, _, rules, build = net()
    model = build(64)
    edit(model)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    with pytest.raises(FrontendError, match=found):
        traced.init_(model, rules, {"width": 64})
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())


@pytest.mark.parametrize("edit, name", [
    (None, "head.weight"),
    (lambda m: nn.init.zeros_(m.head.weight), "head.weight"),
    (lambda m: nn.init.normal_(m.fc2.weight, std=5.0), "fc2.weight"),
    (lambda m: nn.init.constant_(m.gate, 2.0), "gate"),
], ids=["no_init", "zeroed", "rescaled", "constant"])
def test_param_groups_refuses_a_model_off_the_rules_init(edit, name):
    """The groups' lr and eps are derived at the rules' init: a build `init_` never set, or edited after it."""
    traced, _, rules, build = net()
    model = build(64)
    if edit:
        traced.init_(model, rules, {"width": 64})
        edit(model)
    with pytest.raises(ValueError, match=f"{name}.*call init_"):
        groups(traced, rules, model, 64)


def test_param_groups_accepts_the_rules_init():
    traced, _, rules, build = net()
    model = build(64)
    traced.init_(model, rules, {"width": 64})
    assert len(groups(traced, rules, model, 64)) == 4
