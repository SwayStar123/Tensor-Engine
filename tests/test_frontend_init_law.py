"""A traced parameter's base init law (`init_law.base_law`), read from the build's init calls: zero-mean draws are redrawn
from the init law, tables and nonzero means are kept and rescaled to the rule's RMS (`Traced.init_`, codegen)."""
import contextlib
import itertools
import math

import pytest
import torch
from scipy.integrate import quad
from scipy.stats import norm, truncnorm
from torch import nn

from tensor_engine.parameterization import coefficient_premises
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import ADAM, derive_for, parameterize, setup_runtime
from tensor_engine.codegen import generate
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import trace
from tensor_engine.assumptions import UNCHECKED_INIT
from tensor_engine.init_law import Recorder, base_law, rms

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
    assert {name: law.kind for name, law in traced.base_init.items()} == {
        "lin.weight": "normal", "lin.bias": "normal", "log_bias": "rescaled", "slopes": "rescaled", "shift": "rescaled"}
    base = base_model()
    for name in ("log_bias", "slopes"):
        assert traced.base_init[name][1] == rms(getattr(base, name))
    assert traced.base_init["shift"][1] == pytest.approx(0.26 ** 0.5, rel=1e-15)      # N(0.5, 0.1^2), exactly


def test_init_keeps_the_module_tensor_at_base_scale(setup):
    traced, derivation, rules = setup
    model, base = base_model(), base_model()
    stated = traced.init_(model, rules, {"width": 16})
    for name in ("log_bias", "slopes"):
        assert torch.equal(getattr(model, name), getattr(base, name)), name
    assert torch.equal(model.shift, base.shift * (0.26 ** 0.5 / rms(base.shift)))      # at its law's RMS, not the draw's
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
    assert code.stated == traced.init_(Tables(64), rules, {"width": 64}) + (UNCHECKED_INIT,)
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


RANDN = torch.randn      # a reference taken before any recording


def _laws(build):
    """{name: its law} of the tensors ``build`` returns, recorded as it runs twice (the two seeds)."""
    recorder = Recorder()
    with recorder.recording():
        first, second = build(), build()
    return {name: base_law(p, second[name], recorder.read(p), recorder.read(second[name]),
                           recorder.zeroed(p) if recorder.zeroed(p) == recorder.zeroed(second[name]) else None)
            for name, p in first.items()}


def test_each_init_call_is_read_with_its_exact_law():
    """torch's own layers and init functions, a tensor's in-place draws (through ``.data`` too), the random factories
    and scalar arithmetic on them: family, mean and std are the call's, not a sample's."""
    def build():
        hugging = nn.Linear(8, 8)
        hugging.weight.data.normal_(mean=0.0, std=0.02)
        copied, assigned = torch.empty(4, 2), torch.empty(4)
        copied.copy_(torch.randn(4, 2) * 3)
        assigned[:] = torch.randn(4)
        return {"copied": copied, "assigned": assigned, "linear": nn.Linear(8, 4).weight, "bias": nn.Linear(8, 4).bias, "hugging": hugging.double().weight,
                "truncated": nn.init.trunc_normal_(torch.empty(8, 8), std=0.5, a=-1.0, b=1.0),
                "orthogonal": nn.init.orthogonal_(torch.empty(8, 2), gain=3.0),
                "scaled": RANDN(1, 4, 8) * 0.02, "centred": (torch.rand(3) - 0.5) / 4,
                "norm": nn.LayerNorm(8).weight, "ones": torch.ones(2) * 0.5}

    laws = _laws(build)
    assert {name: (law.kind, law.value) for name, law in laws.items()} == {
        "linear": ("normal", pytest.approx(1 / 24 ** 0.5, rel=1e-15)),      # U(-1/sqrt(8), 1/sqrt(8))
        "bias": ("normal", pytest.approx(1 / 24 ** 0.5, rel=1e-15)),
        "hugging": ("normal", 0.02), "scaled": ("normal", 0.02), "copied": ("normal", 3.0), "assigned": ("normal", 1.0),
        "truncated": ("normal", pytest.approx(0.5 * truncnorm(-2, 2).std(), rel=1e-12)),
        "orthogonal": ("normal", pytest.approx(3.0 / 8 ** 0.5, rel=1e-15)),
        "centred": ("normal", pytest.approx(1 / (4 * 12 ** 0.5), rel=1e-15)),
        "norm": ("const", 1.0), "ones": ("const", 0.5)}
    assert "uniform(mean 0, std" in laws["bias"].reason and "trunc_normal" in laws["truncated"].reason


def test_a_mean_several_writes_and_a_table_are_kept_at_their_exact_rms():
    def build():
        blocks = nn.Linear(8, 4).weight
        with torch.no_grad():
            blocks[:2] *= 100
        return {"gate": torch.rand(2) + 0.5, "shift": 0.5 + 0.1 * torch.randn(8), "blocks": blocks,
                "table": torch.log(torch.arange(1.0, 9.0))}

    laws = _laws(build)
    std = 1 / 24 ** 0.5
    assert {name: (law.kind, law.value) for name, law in laws.items()} == {
        "gate": ("rescaled", pytest.approx((1 + 1 / 12) ** 0.5, rel=1e-15)),
        "shift": ("rescaled", pytest.approx(0.26 ** 0.5, rel=1e-15)),
        "blocks": ("rescaled", pytest.approx(std * ((1 + 100 ** 2) / 2) ** 0.5, rel=1e-12)),
        "table": ("rescaled", rms(torch.log(torch.arange(1.0, 9.0))))}
    assert "uniform(mean 1, std" in laws["gate"].reason
    assert "same table under both seeds" in laws["table"].reason


def test_a_draw_with_entries_the_build_zeroes_is_a_masked_draw_at_the_draws_std():
    def build():
        rows = torch.empty(4, 8).normal_(0, 0.5)
        rows[1:3] = 0
        return {"padded": nn.Embedding(4, 8, padding_idx=0).weight, "rows": rows}

    laws = _laws(build)
    assert laws["padded"] == ("normal", 1.0, "24 of 32 entries normal(mean 0, std 1), 8 of 32 entries filled with 0",
                              (0, (0,)), "float32")
    assert laws["rows"][::3] == ("normal", (0, (1, 2))) and laws["rows"].value == 0.5


def test_zeroed_entries_that_are_not_whole_slices_are_kept_not_masked():
    def build():
        corner = torch.empty(4, 8).normal_()
        corner[:2, :4] = 0
        return {"corner": corner}

    assert _laws(build)["corner"][::3] == ("rescaled", None)


@pytest.mark.parametrize("draw", [
    lambda: torch.randn(4).mul_(0), lambda: torch.randn(4) * 0, lambda: torch.empty(4).normal_(std=0.0),
    lambda: nn.init.orthogonal_(torch.empty(4, 4), gain=0)], ids=["mul_", "mul", "normal_", "orthogonal_"])
def test_a_draw_of_std_zero_is_the_constant_it_is(draw):
    assert _laws(lambda: {"w": draw()})["w"][:2] == ("const", 0.0)


@pytest.mark.parametrize("op", [
    lambda t: t.relu_(), lambda t: t.abs_(), lambda t: t.clamp_(min=4.99), lambda t: t.mul_(torch.ones(8)),
    lambda t: torch.abs(t, out=t), lambda t: t.__imod__(100.0), lambda t: t.copy_(torch.from_numpy(t.numpy().copy()))],
    ids=["relu_", "abs_", "clamp_", "tensor mul_", "out=", "imod", "copy_"])
def test_an_in_place_op_with_no_law_leaves_the_tensor_unread_though_the_sample_is_unchanged(op):
    """N(5, 0.001^2) is positive and above 4.99 in every sample: the op changes the law, not these values."""
    recorder = Recorder()
    with recorder.recording():
        t = torch.empty(8).normal_(5.0, 0.001)
        assert recorder.read(t) is not None
        before = t.clone()
        op(t)
    assert torch.equal(t, before)
    assert recorder.read(t) is None


def test_an_in_place_truncated_normal_by_inverse_cdf_is_read():
    """uniform_ -> erfinv_ -> scale -> clamp_ (the clamp idle on the law): N(0, 0.02^2) cut at two stds."""
    def build():
        w = torch.empty(64)
        w.uniform_(2 * norm.cdf(-2) - 1, 2 * norm.cdf(2) - 1).erfinv_().mul_(0.02 * 2 ** 0.5).add_(0.0).clamp_(
            min=-0.04, max=0.04)
        return {"w": w, "cut": torch.empty(8).uniform_(-1, 1).clamp_(min=0.0)}

    recorder = Recorder()
    with recorder.recording():
        built = build()
    [(law, count)] = recorder.read(built["w"])
    assert count == 64 and law.mean == pytest.approx(0.0, abs=1e-12)
    assert law.std == pytest.approx(0.02 * truncnorm(-2, 2).std(), rel=1e-4)
    assert recorder.read(built["cut"]) is None        # a clamp that moves the law is not read


def test_a_smooth_map_of_a_draw_is_kept_at_its_laws_rms_by_quadrature():
    """log U(1, 16) (a decay rate's init) and exp of a scaled normal, against their closed forms."""
    laws = _laws(lambda: {"log": torch.empty(8).uniform_(1, 16).log(), "exp": torch.exp(torch.randn(8) * 0.5)})
    log16 = math.log(16)
    assert laws["log"][:2] == ("rescaled", pytest.approx(((16 * log16 ** 2 - 32 * log16 + 30) / 15) ** 0.5, rel=1e-12))
    assert laws["exp"][:2] == ("rescaled", pytest.approx(math.exp(0.25), rel=1e-12))       # E exp(2 x) = exp(2 s^2)
    assert laws["log"].reason == "8 of 8 entries log of uniform by quadrature(mean 1.95743, std 0.673314)"
    soft = _laws(lambda: {"w": torch.nn.functional.softplus(torch.randn(8))})["w"]
    square = quad(lambda x: math.log1p(math.exp(x)) ** 2 * norm.pdf(x), -12, 12)[0]
    assert soft[:2] == ("rescaled", pytest.approx(square ** 0.5, rel=1e-9))


@pytest.mark.parametrize("draw", [lambda: torch.randn(8).cumsum(0), lambda: torch.randn(8) + torch.randn(8),
                                  lambda: torch.empty(8).exponential_(), lambda: torch.randn(8).mul_(torch.arange(8.0)),
                                  lambda: torch.from_numpy(torch.randn(8).numpy().copy()),
                                  lambda: torch.randn(8).reciprocal(), lambda: torch.randn(8).pow(-2),
                                  lambda: torch.empty(8).uniform_(-1, 1).reciprocal_(), lambda: torch.randn(8).abs()],
                         ids=["cumsum", "sum", "exponential", "tensor_scale", "loaded", "reciprocal", "pow", "reciprocal_",
                              "abs"])
def test_a_random_init_no_recorded_call_set_is_refused(draw):
    """Its law is not estimated from the sample."""
    with pytest.raises(FrontendError, match="a random init of shape \\(8,\\) that no recorded call set"):
        _laws(lambda: {"w": draw()})


@pytest.mark.parametrize("draw", [lambda: torch.empty(2).fill_(float(torch.rand(()))),
                                  lambda: torch.randn(8) * float(torch.rand(())),
                                  lambda: torch.empty(8).normal_(float(torch.rand(())), 1.0)],
                         ids=["fill", "std", "mean"])
def test_an_init_call_with_random_parameters_is_refused(draw):
    """One random value filling a tensor is not the trace's constant."""
    with pytest.raises(FrontendError, match="its init calls differ between two seeded builds"):
        _laws(lambda: {"w": draw()})


def test_recording_leaves_torch_as_it_was():
    before = {name: vars(torch.Tensor).get(name) for name in ("normal_", "fill_", "__mul__", "clone")}
    functions = (nn.init.orthogonal_, nn.init._no_grad_trunc_normal_)
    with pytest.raises(RuntimeError), Recorder().recording():
        assert nn.init.orthogonal_ is not functions[0] and torch.overrides._get_current_function_mode() is not None
        raise RuntimeError
    assert {name: vars(torch.Tensor).get(name) for name in before} == before
    assert (nn.init.orthogonal_, nn.init._no_grad_trunc_normal_) == functions
    assert torch.overrides._get_current_function_mode() is None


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
    assert {name: traced.base_init[name][:2] for name in CONSTANTS} == {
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


# Through a trace: one verdict for one init at every base width, per block, and fills that check what they overwrite.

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


def test_the_base_constant_is_the_init_calls_std_not_a_samples():
    traced, _, _, _ = net()
    assert traced.base_init["fc1.weight"] == ("normal", pytest.approx(1 / 24 ** 0.5, rel=1e-15),
                                              "32 of 32 entries uniform(mean 0, std 0.204124)", None, "float32")
    assert traced.base_init["head.weight"][:2] == ("normal", pytest.approx(1 / 12 ** 0.5, rel=1e-15))


def test_a_small_parameter_with_a_mean_is_kept():
    """U[0.5, 1.5) on two entries is kept (rescaled), not redrawn zero-mean."""
    traced, _, rules, build = net(gate=lambda: torch.rand(2) + 0.5)
    assert traced.base_init["gate"][:2] == ("rescaled", pytest.approx((1 + 1 / 12) ** 0.5))
    model = build(16)
    own = model.gate.detach().clone()
    stated = traced.init_(model, rules, {"width": 16})
    assert torch.allclose(model.gate / model.gate.norm(), own / own.norm())
    kept = next(s for s in stated if s.name == "module init kept")
    assert kept.reasons == ("gate: 2 of 2 entries uniform(mean 1, std 0.288675)",)


def test_a_random_scalar_is_read_as_its_draw_not_as_the_traces_constant():
    traced, _, _, _ = net(gate=lambda: torch.rand(1) + 1.0)
    assert traced.base_init["gate"][:2] == ("rescaled", pytest.approx((1.5 ** 2 + 1 / 12) ** 0.5))


def test_a_random_fill_value_is_refused():
    with pytest.raises(FrontendError, match="gate: its init calls differ between two seeded builds"):
        net(gate=lambda: torch.empty(2).fill_(float(torch.rand(())) + 1.0))


@pytest.mark.parametrize("init, found", [
    (lambda m: nn.init.uniform_(m.fc2.weight, 0, 1), "uniform\\(mean 0.5, std 0.288675\\)"),
    (lambda m: nn.init.normal_(m.fc2.weight, 0.5, 1.0), "normal\\(mean 0.5, std 1\\)")], ids=["uniform01", "mean_half"])
@pytest.mark.parametrize("widths", [(4, 8), (16, 32)])
def test_a_mean_has_one_verdict_at_every_base_width(init, found, widths):
    traced, _, rules, build = net(widths, init=init)
    assert traced.base_init["fc2.weight"].kind == "rescaled"
    with pytest.raises(FrontendError, match=f"fc2.weight: a use sums over a growing fan-in.*{found}"):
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
    assert traced.base_init["embed.weight"][::3] == ("normal", (0, (0,))) and traced.base_init["embed.weight"].value == 1.0
    model = Tokens(64)
    own = model.embed.weight.detach().clone()
    stated = traced.init_(model, rules, {"width": 64})
    assert not model.embed.weight[0].any()
    assert model.embed.weight[1:].ne(0).all() and not torch.equal(model.embed.weight, own)       # redrawn
    assert next(s for s in stated if s.name == "masked draw").at == ("embed.weight",)


def _zero_rows(m):
    with torch.no_grad():
        m.fc2.weight[: m.fc2.weight.shape[0] // 2].zero_()


def _scale_rows(m):
    with torch.no_grad():
        m.fc1.weight[: m.fc1.weight.shape[0] // 2] *= 100


def test_zero_rows_whose_number_grows_with_the_width_are_refused_on_a_growing_fan_in():
    """Half the rows: not the same slices at every size, so not a masked draw."""
    traced, _, rules, build = net(init=_zero_rows)
    assert traced.base_init["fc2.weight"][::3] == ("rescaled", None)
    with pytest.raises(FrontendError, match="fc2.weight: a use sums over a growing fan-in.*8 of 16 entries filled"):
        traced.init_(build(64), rules, {"width": 64})


def _zero_row(m):
    m.fc2.weight.data[1].zero_()


@pytest.mark.parametrize("generated", [False, True])
def test_a_zeroed_row_of_a_drawn_matrix_stays_zero_by_the_traced_mask_and_the_rest_is_redrawn(generated):
    traced, derivation, rules, build = net(init=_zero_row)
    assert traced.base_init["fc2.weight"].masked == (0, (1,))
    model, scale = build(64), {"width": 64}
    with torch.no_grad():
        model.fc2.weight[5].zero_()         # zero on this model only: not the trace's mask
    if generated:
        code = generate(traced, model, rules, scale, 1e-3, 1e-8, premises=coefficient_premises(derivation),
                        base_betas=(0.9, 0.99), reference=traced.bases)
        code.load()["init_"](model)
        assert "masked draw" in [s.name for s in code.stated]
    else:
        assert "masked draw" in [s.name for s in traced.init_(model, rules, scale)]
    zero = model.fc2.weight.eq(0).all(1)
    assert zero.nonzero().flatten().tolist() == [1] and model.fc2.weight[~zero].ne(0).all()


def test_a_parameter_zeroed_by_scaling_its_draw_starts_at_zero():
    traced, _, _, _ = net(init=lambda m: m.head.weight.data.mul_(0))
    assert traced.base_init["head.weight"][:2] == ("const", 0.0)


def test_row_blocks_of_unequal_scale_are_kept():
    traced, _, rules, build = net(init=_scale_rows)
    assert traced.base_init["fc1.weight"].kind == "rescaled"
    model = build(16)
    traced.init_(model, rules, {"width": 16})
    assert model.fc1.weight[:8].std() / model.fc1.weight[8:].std() > 50


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(width, width, bias=False)

    def forward(self, h):
        return h + self.fc(torch.tanh(h))


class Stack(nn.Module):
    def __init__(self, width, depth, init):
        super().__init__()
        self.inp = nn.Linear(8, width, bias=False)
        self.blocks = nn.Sequential(*(Block(width) for _ in range(depth)))
        self.head = nn.Linear(width, 2, bias=False)
        init(self)

    def forward(self, x):
        return self.head(self.blocks(self.inp(x)))


@pytest.mark.parametrize("init", [
    lambda m: nn.init.zeros_(m.blocks[-1].fc.weight),
    lambda m: [nn.init.normal_(block.fc.weight, std=0.01 * 10 ** k) for k, block in enumerate(m.blocks)],
], ids=["zero_last", "std_by_index"])
def test_an_init_set_by_block_index_is_refused(init):
    """The base build's one block is not read for every block: the deeper build shows them apart."""
    with pytest.raises(FrontendError, match="blocks.0.fc.weight: its init differs between the blocks of stack 'blocks'"):
        trace(lambda width, depth: Stack(width, depth, init), lambda m: (X,), None, {"x": "BF"},
              axes={"width": (16, 32), "depth": (1, 2)})


def test_one_init_for_every_block_scaled_by_the_depth_is_read():
    init = lambda m: [nn.init.normal_(block.fc.weight, std=0.02 / len(m.blocks) ** 0.5) for block in m.blocks]
    traced = trace(lambda width, depth: Stack(width, depth, init), lambda m: (X,), None, {"x": "BF"},
                   axes={"width": (16, 32), "depth": (1, 2)})
    assert traced.base_init["blocks.0.fc.weight"][:2] == ("normal", 0.02)


@pytest.mark.parametrize("edit", [lambda m: nn.init.normal_(m.gate), lambda m: nn.init.constant_(m.gate, 3.0),
                                  lambda m: nn.init.constant_(m.head.weight, 0.1)], ids=["drawn", "other", "zero"])
@pytest.mark.parametrize("generated", [False, True])
def test_a_fill_refuses_a_parameter_set_to_something_else_after_the_trace(edit, generated):
    """`init_`, the engine's and the generated one, fills only what holds the traced constant (here ones, and a zero
    head) or the fill's own value."""
    traced, derivation, rules, _ = net(init=lambda m: nn.init.zeros_(m.head.weight))
    build = lambda: Net(64, init=lambda m: nn.init.zeros_(m.head.weight))
    scale = {"width": 64}
    if generated:
        code = generate(traced, build(), rules, scale, 1e-3, 1e-8, premises=coefficient_premises(derivation),
                        base_betas=(0.9, 0.99), reference=traced.bases)
        init = code.load()["init_"]
    else:
        init = lambda model: traced.init_(model, rules, scale)
    init(build().double())      # a build of another dtype holds the same constants
    model = build()
    init(model)
    init(model)       # its own values pass
    edit(model)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    with pytest.raises(ValueError, match="the trace read a constant init that this model does not hold"):
        init(model)
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())


def test_a_constant_the_builder_scales_otherwise_than_the_rule_is_refused_not_overwritten():
    """8 / width: 2 at the base; the target build holds 0.125, neither the traced constant nor the rule's fill."""
    traced, _, rules, _ = net(init=lambda m: nn.init.constant_(m.gate, 8.0 / m.fc1.weight.shape[0]))
    assert traced.base_init["gate"][:2] == ("const", 2.0)
    model = Net(64, init=lambda m: nn.init.constant_(m.gate, 8.0 / 64))
    before = {key: value.clone() for key, value in model.state_dict().items()}
    with pytest.raises(ValueError, match="gate: the trace read a constant init that this model does not hold"):
        traced.init_(model, rules, {"width": 64})
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())


def test_a_constant_that_is_zero_at_the_base_build_alone_is_refused():
    with pytest.raises(FrontendError, match="gate: its init is the constant 0 in the base build and not in every"):
        net(init=lambda m: nn.init.constant_(m.gate, m.fc1.weight.shape[0] - 4))


@pytest.mark.parametrize("held, dtype, traced, refused", [
    (0.01, torch.float64, "float32", False),        # a finer build of a float32 trace's constant
    (1.0 + 1e-9, torch.float64, "float64", True), (1.0, torch.float64, "float64", False),
    (1e-30, torch.float32, "float32", True)], ids=["finer build", "off by 1e-9", "same", "not zero"])
def test_a_held_constant_is_compared_at_the_coarser_of_the_traced_and_the_models_dtype(held, dtype, traced, refused):
    constant = {0.01: float(torch.tensor(0.01)), 1e-30: 0.0}.get(held, 1.0)
    model = nn.Linear(2, 2, bias=False).to(dtype)
    with torch.no_grad():
        model.weight.fill_(held)
    with pytest.raises(ValueError, match="does not hold") if refused else contextlib.nullcontext():
        setup_runtime.init_(model, [("weight", "const", 5.0)], {"weight": (constant, traced)}, {})
    assert bool((model.weight == 5.0).all()) != refused


def test_a_float64_trace_refuses_a_float64_model_whose_constant_is_off_by_1e_9():
    build = lambda width: Net(width).double()
    traced = trace(build, lambda m: (X.double(),), (4, 8), {"x": "BF"})
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    assert traced.base_init["gate"].dtype == "float64"
    traced.init_(build(64), rules, {"width": 64})
    model = build(64)
    with torch.no_grad():
        model.gate.fill_(1.0 + 1e-9)
    with pytest.raises(ValueError, match="gate: the trace read a constant init that this model does not hold"):
        traced.init_(model, rules, {"width": 64})


def test_param_groups_state_that_the_init_is_not_checked():
    """The groups never read the parameters: `Traced.param_groups`' result and the generated setup say so."""
    traced, derivation, rules, build = net()
    scale = {"width": 64}
    groups = traced.param_groups(build(64), rules, scale, base_lr=1e-3, base_betas=(0.9, 0.99), base_eps=1e-8,
                                 reference=traced.bases, stock=True)
    assert groups.stated == (UNCHECKED_INIT,) and {group["name"] for group in groups} == set(rules)
    torch.optim.Adam(groups)
    code = generate(traced, build(64), rules, scale, 1e-3, 1e-8, premises=coefficient_premises(derivation),
                    base_betas=(0.9, 0.99), reference=traced.bases)
    assert UNCHECKED_INIT in code.stated
    assert "which is not checked on this model" in code.load()["param_groups"].__doc__
