"""EngineOptimizer's state: a resumed run is the uninterrupted one; weight decay on free groups; Adam's bias correction
under changing betas."""
import io

import pytest
import torch

from tests.beta_domains import domain_betas
from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine import derive_for, parameterize
from tensor_engine.calculus import (SGD, SHAMPOO, Chain, Elementwise, Grafted, Identity,
                                  Kronecker, Orthogonal, executed_transforms)
from tensor_engine.geometry import HYPERP
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.update_norms import PostSecondMoment

from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine import ADAM


class Transformer:
    """A tiny HyperP transformer (Muon hidden matrices and Adam head on spheres) on a fixed token stream."""
    steps = 16

    def __init__(self):
        graph = deep_transformer(modern=True)
        d = derive_for(graph, HYPERP, init_independent_of=("depth",))
        torch.manual_seed(0)
        base = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
        self.model = GraphModel(graph, d, parameterize(d, HYPERP), Shape(base, {"width": 2.0, "depth": 1.0}, {"stream": 2}))
        self.optimizer = EngineOptimizer(param_groups(self.model, 1e-2, 1e-8, optimizer=HYPERP,
                                                      base_betas=(0.9, 0.99)))
        self.params = self.model.params
        generator = torch.Generator().manual_seed(1)
        self.data = [torch.randint(0, 32, (4, 16), generator=generator) for _ in range(self.steps)]

    def run(self, start, stop):
        for tokens in self.data[start:stop]:
            self.optimizer.zero_grad()
            loss_fn(self.model(tokens)[0], tokens).backward()
            self.optimizer.step()


def test_resumed_run_is_the_uninterrupted_run():
    """N steps uninterrupted == 8 steps, save (through torch.save and a weights_only load), a freshly constructed
    optimizer and model, N - 8 steps."""
    whole = Transformer()
    whole.run(0, whole.steps)

    first = Transformer()
    first.run(0, 8)
    buffer = io.BytesIO()
    torch.save({"params": {k: p.detach() for k, p in first.params.items()}, "opt": first.optimizer.state_dict()}, buffer)
    saved = torch.load(io.BytesIO(buffer.getvalue()), weights_only=True)

    resumed = Transformer()
    with torch.no_grad():
        for k, p in resumed.params.items():
            p.copy_(saved["params"][k])
    resumed.optimizer.load_state_dict(saved["opt"])
    resumed.run(8, resumed.steps)

    for k, p in whole.params.items():
        assert torch.equal(p, resumed.params[k]), k


def _shampoo(w, optimizer=SHAMPOO):
    return EngineOptimizer([{"optimizer": optimizer, "transform": optimizer.transform, "betas": (0.9, 0.99),
                             "params": [w], "lr": 1e-2, "eps": 1e-8, "out_ndim": 1}])


def test_a_half_precision_parameter_resumes_its_working_precision_state():
    """Audit 2026-12-30 optimizer #2: torch's load cast Shampoo's float32 preconditioners to the bfloat16 parameter's
    dtype, and the resumed step failed. Each state keeps its dtype, so the resumed step is the uninterrupted one."""
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(4, 3, dtype=torch.bfloat16))
    grads = [torch.randn_like(w) for _ in range(2)]
    first = _shampoo(w)
    w.grad = grads[0]
    first.step()
    resumed, start = _shampoo(w), w.detach().clone()
    resumed.load_state_dict(first.state_dict())
    assert {k: v.dtype for k, v in resumed.state[w].items() if torch.is_tensor(v)} == {
        k: v.dtype for k, v in first.state[w].items() if torch.is_tensor(v)}
    for opt in (first, resumed):
        with torch.no_grad():
            w.copy_(start)
        w.grad = grads[1]
        opt.step()
        if opt is first:
            whole = w.detach().clone()
    assert torch.equal(w.detach(), whole)


def test_a_saved_state_resumes_only_its_own_transform():
    """Audit 2026-12-30 optimizer #3: hand-built groups carry no contract, so an Adam group resumed Shampoo's state.
    The saved group names its transform, and another is refused."""
    w = torch.nn.Parameter(torch.randn(4, 3))
    saved = _shampoo(w)
    w.grad = torch.randn_like(w)
    saved.step()
    _shampoo(w).load_state_dict(saved.state_dict())
    with pytest.raises(ValueError, match="the saved state is of transform Kronecker"):
        _shampoo(w, ADAM).load_state_dict(saved.state_dict())


def test_weight_decay_shrinks_a_free_parameter_by_one_minus_lr_wd():
    """The engine's coupled decay (the step includes -lr wd theta, as torch.optim.AdamW applies it), on a free group;
    a zero gradient leaves only the decay."""
    w = torch.nn.Parameter(torch.ones(4, 3))
    plain = torch.nn.Parameter(torch.ones(4, 3))
    opt = EngineOptimizer([{"optimizer": SGD, "betas": (0.9, 0.99), "params": [w], "lr": 0.1, "weight_decay": 1.0, "direction": "sgd"},
                           {"optimizer": SGD, "betas": (0.9, 0.99), "params": [plain], "lr": 0.1, "direction": "sgd"}])
    for p in (w, plain):
        p.grad = torch.zeros_like(p)
    opt.step()
    assert torch.equal(w.detach(), torch.full((4, 3), 1 - 0.1 * 1.0)) and torch.equal(plain.detach(), torch.ones(4, 3))
    opt.step()
    assert torch.allclose(w.detach(), torch.full((4, 3), (1 - 0.1) ** 2))
    reference = torch.nn.Parameter(torch.ones(4, 3))
    sgd = torch.optim.AdamW([reference], lr=0.1, weight_decay=1.0)
    reference.grad = torch.zeros_like(reference)
    sgd.step()
    sgd.step()
    assert torch.allclose(w.detach(), reference.detach())


@pytest.mark.parametrize("gradient", [0.0, 2.0])
def test_decay_is_applied_before_the_direction(gradient):
    """theta <- theta (1 - lr wd) - lr u: the decay scales the parameter the direction's step starts from."""
    free = torch.nn.Parameter(torch.ones(4))
    opt = EngineOptimizer([{"optimizer": SGD, "params": [free], "lr": 0.5, "direction": "sgd", "betas": (0.0, 0.0),
                            "weight_decay": 0.3}])
    for _ in range(3):
        before = free.detach().clone()
        free.grad = torch.full_like(free, gradient)
        opt.step()
        assert opt.param_groups[0]["weight_decay"] == 0.3
        assert torch.allclose(free, before * (1 - 0.5 * 0.3) - 0.5 * free.grad, atol=1e-7, rtol=0)


def test_weight_decay_on_a_sphere_is_refused():
    """The radius replaces decay on a sphere: a nonzero weight_decay there is an error, not silently ignored."""
    w = torch.nn.Parameter(torch.randn(4, 3))
    with pytest.raises(ValueError, match="radius replaces decay"):
        EngineOptimizer([{"optimizer": ADAM, "betas": (0.9, 0.99), "params": [w], "lr": 0.1, "direction": "adam", "eps": DEFAULT_EPS, "sphere": True,
                          "weight_decay": 0.1}])
    EngineOptimizer([{"optimizer": ADAM, "betas": (0.9, 0.99), "params": [w], "lr": 0.1, "direction": "adam", "eps": DEFAULT_EPS, "sphere": True,
                      "weight_decay": 0.0}])


@pytest.mark.parametrize("key", ["memory_class", "memory_clocks"])
def test_a_group_memory_setting_is_refused(key):
    """The optimizer reads only the group's betas: a memory class or clocks on a group is an error, not ignored."""
    w = torch.nn.Parameter(torch.randn(4, 3))
    with pytest.raises(ValueError, match=f"'{key}'.*rendered into the group's 'betas'"):
        EngineOptimizer([{"optimizer": ADAM, "betas": (0.9, 0.99), "params": [w], "lr": 0.1, "direction": "adam", "eps": DEFAULT_EPS, key: "fixed"}])


def test_load_refuses_sphere_decay():
    opt = EngineOptimizer([{"optimizer": ADAM, "betas": (0.9, 0.99), "params": [torch.nn.Parameter(torch.randn(8, 6))], "lr": 1.0,
                            "direction": "adam", "eps": DEFAULT_EPS, "sphere": True},
                           {"optimizer": ADAM, "betas": (0.9, 0.99), "params": [torch.nn.Parameter(torch.randn(4))], "lr": 0.5,
                            "direction": "adam", "eps": DEFAULT_EPS}])
    saved = opt.state_dict()
    saved["param_groups"][0]["weight_decay"] = 0.1
    with pytest.raises(ValueError, match="radius replaces decay"):
        opt.load_state_dict(saved)
    assert opt.param_groups[0]["weight_decay"] == 0


def test_adam_ignores_the_muon_momentum_setting():
    """The generic ``momentum`` group option configures transforms that expose momentum (not Adam, whose filters
    are its betas), so changing it leaves the executed transform unchanged."""
    def optimizer(momentum):
        return EngineOptimizer([{"optimizer": ADAM, "betas": (0.9, 0.99), "params": [torch.nn.Parameter(torch.ones(4, 4))], "lr": 1.0,
                                 "sphere": True, "direction": "adam", "eps": DEFAULT_EPS, "momentum": momentum}])

    source, target = optimizer(0.95), optimizer(0.8)
    assert source.param_groups[0]["transform"] == target.param_groups[0]["transform"]


def test_adam_bias_correction_tracks_varying_beta_products():
    """A constant gradient stays a unit Adam direction as both EMA clocks change between steps."""
    parameter = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    opt = EngineOptimizer([{"optimizer": ADAM, "betas": (0.9, 0.99), "params": [parameter], "lr": 1.0, "direction": "adam",
                           "eps": 0.0}])
    beta_pairs = ((0.8, 0.6), (0.9, 0.8), (0.9333, 0.8667))
    updates = []
    for betas in beta_pairs:
        opt.param_groups[0]["betas"] = betas
        parameter.grad = torch.ones_like(parameter)
        before = parameter.item()
        opt.step()
        updates.append(before - parameter.item())

    # Cumulative-product bias correction makes m_hat = sqrt(v_hat) = 1; allow only float64 rounding.
    assert updates == pytest.approx([1.0] * len(beta_pairs), rel=0.0,
                                    abs=4 * torch.finfo(torch.float64).eps)


def test_manifold_enums_are_serialized_as_plain_strings_for_weights_only_load():
    from tensor_engine.calculus import ManifoldPer, ManifoldStep

    parameter = torch.nn.Parameter(torch.ones(3, 4))
    optimizer = EngineOptimizer([{"optimizer": ADAM, "betas": (0.9, 0.99), "params": [parameter], "lr": 0.1, "direction": "adam", "eps": DEFAULT_EPS,
                                  "sphere": True,
                                  "per": ManifoldPer.ROW, "step": ManifoldStep.NORMALIZED}])
    group = optimizer.param_groups[0]
    assert type(group["per"]) is str and type(group["step"]) is str

    buffer = io.BytesIO()
    torch.save(optimizer.state_dict(), buffer)
    restored = torch.load(io.BytesIO(buffer.getvalue()), weights_only=True)
    saved_group = restored["param_groups"][0]
    assert type(saved_group["per"]) is str and type(saved_group["step"]) is str
    assert (saved_group["per"], saved_group["step"]) == ("row", "normalized")


def test_a_sphere_group_takes_normalised_steps_by_default():
    """As `Sphere` does: a group that names no step is rescaled to lr * radius."""
    opt = EngineOptimizer([{"optimizer": ADAM, "betas": (0.9, 0.99), "params": [torch.nn.Parameter(torch.randn(8, 8))], "lr": 1.0,
                            "sphere": True, "direction": "adam", "eps": DEFAULT_EPS}])
    assert opt.param_groups[0]["step"] == "normalized"


def _group(transform, **extra):
    weight = torch.nn.Parameter(torch.randn(3, 4, generator=torch.Generator().manual_seed(0)))
    weight.grad = torch.randn(3, 4, generator=torch.Generator().manual_seed(1))
    return {"optimizer": Chain(transform), "name": "probe", "betas": domain_betas(transform), "params": [weight], "lr": 0.1,
            "transform": transform, **extra}


@pytest.mark.parametrize("transform", executed_transforms(), ids=lambda t: t.name)
def test_group_without_eps_is_refused_exactly_when_its_step_is_damped(transform):
    """A raw group lacking eps (or with eps None) raises, naming the group, iff its transform is damped
    (`damping`); an undamped one steps without it."""
    group = _group(transform, step="raw")
    if transform.damping is None:
        EngineOptimizer([group]).step()
        return
    for missing in ({}, {"eps": None}):
        with pytest.raises(ValueError, match="'probe'.*no eps"):
            EngineOptimizer([{**group, **missing}])
    EngineOptimizer([{**group, "eps": DEFAULT_EPS}]).step()


@pytest.mark.parametrize("transform", [t for t in executed_transforms() if t.unit_ball() is not None],
                         ids=lambda t: t.name)
def test_tangent_group_needs_no_eps(transform):
    """A tangent step is undamped (`Manifold.undamped`): even a damped transform's group steps without eps."""
    optimizer = EngineOptimizer([_group(transform, sphere=True, step="tangent")])
    before = optimizer.param_groups[0]["params"][0].detach().clone()
    optimizer.step()
    assert "eps" not in optimizer.param_groups[0]
    assert not torch.equal(optimizer.param_groups[0]["params"][0], before)


def _betas_corrected(state: dict) -> set[float]:
    """The betas whose 1 - beta^t the executed step divided by (`calculus._bias_correction`'s record), at any depth."""
    found = set()
    for key, value in state.items():
        if isinstance(value, dict):
            found |= _betas_corrected(value)
        elif isinstance(value, list):
            found |= {b for item in value if isinstance(item, dict) for b in _betas_corrected(item)}
        elif key.endswith("_constant_beta"):
            found.add(value)
    return found


@pytest.mark.parametrize("transform", [t for t in executed_transforms() if t.keeps_second_moment],
                         ids=lambda t: t.name)
def test_second_moment_bias_correction_is_the_executed_one(transform):
    """Two executed steps at distinct betas (0.9, 0.99): the step divides by 1 - beta2^t exactly where its transform
    declares every kept second moment corrected (`second_moment_bias_corrected`; first moments run on beta1)."""
    group = _group(transform, step="raw", eps=DEFAULT_EPS)
    optimizer = EngineOptimizer([group])
    for _ in range(2):
        optimizer.step()
    beta2 = group["betas"][1]
    assert (beta2 in _betas_corrected(optimizer.state[group["params"][0]])) is transform.second_moment_bias_corrected


MIXED_GRAFTS = (Grafted(Elementwise(), Kronecker("1/2", "1/2")), Grafted(Identity(), Elementwise()),
                Grafted(Elementwise(), PostSecondMoment(Orthogonal())),
                Grafted(PostSecondMoment(Orthogonal(), beta=None), Elementwise()))
MOMENT_KEEPERS = tuple(t for t in executed_transforms() + MIXED_GRAFTS if t.keeps_second_moment)


def _constant_gradient_steps(transform, beta2: float, steps: int) -> list[torch.Tensor]:
    """The executed steps on one constant gradient, beta1 = 0 (every first moment on it is g) and an eps of the
    gradient's order, so a second moment's scale shows through a renormalised step too."""
    gen = torch.Generator().manual_seed(2)
    g, weight = (torch.randn(6, 8, generator=gen, dtype=torch.float64) for _ in range(2))
    state = {}
    return [transform.execute(g, state, t, (0.0, beta2), 0.3, weight=weight) for t in range(1, steps + 1)]


@pytest.mark.parametrize("transform", [t for t in MOMENT_KEEPERS if t.second_moment_bias_corrected], ids=str)
def test_a_corrected_second_moment_executes_its_stationary_value(transform):
    """Every second moment on beta2 divided by 1 - beta2^t is g^2's own statistic at every step on a constant
    gradient, so the steps do not depend on beta2; one left uncorrected, (1 - beta2^t) times it, would."""
    for low, high in zip(_constant_gradient_steps(transform, 0.9, 3), _constant_gradient_steps(transform, 0.99, 3)):
        torch.testing.assert_close(low, high, rtol=1e-10, atol=0)


@pytest.mark.parametrize("transform", [t for t in MOMENT_KEEPERS if not t.second_moment_bias_corrected], ids=str)
def test_an_uncorrected_second_moment_shows_in_its_first_step(transform):
    """A kept second moment left uncorrected is (1 - beta^t) times its stationary value: on a constant gradient the
    first step differs from the settled one (every beta here, 0.9 or a transform's own 0.95, settles by step 400). A
    first moment on its own beta may add to the difference; the corrected direction above is the exact check."""
    first, *_, settled = _constant_gradient_steps(transform, 0.9, 400)
    assert (first - settled).norm() > 1e-3 * settled.norm()
