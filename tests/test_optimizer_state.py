"""EngineOptimizer's state: `state_dict` / `load_state_dict` carry the lr-free algorithm, so a resumed run is the
uninterrupted one; weight decay on free groups; the anytime average retracted like the step."""
import io
import math
from dataclasses import replace

import pytest
import torch

from tensor_engine import derive_for, parameterize, sampled_map
from tensor_engine.exponents import Mono
from tensor_engine.geometry import HYPERP
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer

from tensor_engine.model_zoo.models import deep_transformer

ANYTIME = dict(lr_free=True, anytime=True, window=10, check_every=5, average_power=(8.0, 2.0))


class Transformer:
    """A tiny HyperP transformer (Muon hidden matrices and Adam head on spheres) on a fixed token stream."""
    steps = 16

    def __init__(self, **kwargs):
        graph = deep_transformer(modern=True)
        d = derive_for(graph, HYPERP, init_independent_of=("depth",))
        torch.manual_seed(0)
        base = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
        self.model = GraphModel(graph, d, parameterize(d, HYPERP), Shape(base, {"width": 2.0, "depth": 1.0}, {"stream": 2}))
        lr = 1.0 if kwargs.get("lr_free") else 1e-2                  # lr_free: the groups' lrs are engine ratios
        self.optimizer = EngineOptimizer(param_groups(self.model, lr, 1e-8, optimizer=HYPERP), **kwargs)
        self.params = self.model.params
        generator = torch.Generator().manual_seed(1)
        self.data = [torch.randint(0, 32, (4, 16), generator=generator) for _ in range(self.steps)]

    def run(self, start, stop):
        for tokens in self.data[start:stop]:
            self.optimizer.zero_grad()
            loss_fn(self.model(tokens)[0], tokens).backward()
            self.optimizer.step()


class Restoring:
    """Three tensors (a sphere matrix, a per-row sphere, a free vector) pulled back to their init by a
    restoring force plus noise, so the anytime detector fires (at step 50 for the fixed noise)."""
    steps = 60

    def __init__(self, **kwargs):
        generator = torch.Generator().manual_seed(0)
        self.params = {"W": torch.nn.Parameter(torch.randn(8, 6, generator=generator)),
                       "V": torch.nn.Parameter(torch.randn(6, 4, generator=generator)),
                       "b": torch.nn.Parameter(torch.randn(4, generator=generator))}
        self.init = {k: p.detach().clone() for k, p in self.params.items()}
        groups = [{"params": [self.params["W"]], "lr": 1.0, "direction": "adam", "sphere": True},
                  {"params": [self.params["V"]], "lr": 1.0, "direction": "adam", "sphere": True, "per": "row",
                   "side": "out"},
                  {"params": [self.params["b"]], "lr": 0.5, "direction": "adam"}]
        self.optimizer = EngineOptimizer(groups, **kwargs)
        self.noise = [{k: torch.randn(p.shape, generator=generator) for k, p in self.params.items()}
                      for _ in range(self.steps)]

    def run(self, start, stop):
        for noise in self.noise[start:stop]:
            for k, p in self.params.items():
                p.grad = p.detach() - self.init[k] + noise[k]
            self.optimizer.step()


class MuonNoise(Restoring):
    """Two sampled Muon maps plus a free Adam vector; the switch step depends on platform numerics."""
    steps = 30

    def __init__(self, **kwargs):
        generator = torch.Generator().manual_seed(0)
        shapes = {"W": (32, 32), "V": (32, 24), "b": (4,)}
        self.params = {k: torch.nn.Parameter(torch.randn(shape, generator=generator)) for k, shape in shapes.items()}
        groups = [{"params": [p], "lr": 0.5 if k == "b" else 1.0,
                   "direction": "adam" if k == "b" else "muon", "sphere": k != "b"}
                  for k, p in self.params.items()]
        self.optimizer = EngineOptimizer(groups, **kwargs)
        self.noise = [{k: torch.randn(p.shape, generator=generator) for k, p in self.params.items()}
                      for _ in range(self.steps)]

    def run(self, start, stop):
        for noise in self.noise[start:stop]:
            for k, p in self.params.items():
                p.grad = noise[k]
            self.optimizer.step()


def evaluated(run):
    """The parameters the run would be evaluated with: the anytime average if there is one."""
    with run.optimizer.use_average():
        return {k: p.detach().clone() for k, p in run.params.items()}


def test_muon_anytime_is_identical_with_a_warm_cache_and_diagnostics():
    sampled_map._NULL_MAPS.clear()
    first = MuonNoise(**ANYTIME)
    first.run(0, first.steps)
    second = MuonNoise(**ANYTIME)                         # constructed against first's warm cache
    second.run(0, 10)
    second.optimizer.confinement_null()
    second.optimizer.confinement_floor()
    second.run(10, second.steps)
    assert (first.optimizer.checks, first.optimizer.t0) == (second.optimizer.checks, second.optimizer.t0)
    for name in first.params:
        assert torch.equal(first.params[name], second.params[name]), name


@pytest.mark.parametrize("problem, kwargs, split, switched", [
    (Transformer, {}, 8, None),
    (Transformer, dict(lr_free=True), 8, None),
    (Restoring, ANYTIME, 30, False),
    (Restoring, ANYTIME, 55, True),
], ids=["fixed_lr", "lr_free", "anytime_before_switch", "anytime_after_switch"])
def test_resumed_run_is_the_uninterrupted_run(problem, kwargs, split, switched):
    """N steps uninterrupted == ``split`` steps, save (through torch.save and a weights_only load), a freshly
    constructed optimizer and model, N - split steps: parameters, algorithm state and the evaluation average."""
    sampled_map._NULL_MAPS.clear()
    whole = problem(**kwargs)
    whole.run(0, whole.steps)

    first = problem(**kwargs)
    first.run(0, split)
    if switched is not None:
        assert (first.optimizer.t0 is not None) == switched
    buffer = io.BytesIO()
    torch.save({"params": {k: p.detach() for k, p in first.params.items()}, "opt": first.optimizer.state_dict()}, buffer)
    saved = torch.load(io.BytesIO(buffer.getvalue()), weights_only=True)

    # Resume cold even though the saving run saw the warm cache left by ``whole``.
    sampled_map._NULL_MAPS.clear()
    resumed = problem(**kwargs)
    with torch.no_grad():
        for k, p in resumed.params.items():
            p.copy_(saved["params"][k])
    resumed.optimizer.load_state_dict(saved["opt"])
    resumed.run(split, resumed.steps)

    for k, p in whole.params.items():
        assert torch.equal(p, resumed.params[k]), k
    a, b = whole.optimizer, resumed.optimizer
    if kwargs.get("lr_free"):
        assert a.t == b.t == whole.steps and a.r_max == b.r_max
    if kwargs.get("anytime"):
        assert (a.t0, a.eta0, a.etas) == (b.t0, b.eta0, b.etas)
        assert a.checks == b.checks
        resumed_average = evaluated(resumed)
        for k, p in evaluated(whole).items():
            assert torch.equal(p, resumed_average[k]), k


def test_resumed_run_shortly_before_the_switch_is_exact():
    """Choose checkpoint positions from the uninterrupted run's observed switch, rather than baking in a
    sample-dependent switch step.  Both checkpoints are still before, and close to, the switch."""
    sampled_map._NULL_MAPS.clear()
    probe = Restoring(**ANYTIME)
    probe.run(0, probe.steps)
    assert probe.optimizer.t0 is not None
    for distance in (3, 1):
        split = probe.optimizer.t0 - distance
        assert split > 0
        test_resumed_run_is_the_uninterrupted_run(Restoring, ANYTIME, split, False)


class MuonRestoring(MuonNoise):
    """Sampled Muon directions under strong confinement, for resume on both sides of a switch."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.init = {k: p.detach().clone() for k, p in self.params.items()}

    def run(self, start, stop):
        for noise in self.noise[start:stop]:
            for k, p in self.params.items():
                p.grad = 10 * (p.detach() - self.init[k]) + noise[k]
            self.optimizer.step()


def test_muon_resumes_identically_before_and_after_confinement():
    sampled_map._NULL_MAPS.clear()
    probe = MuonRestoring(**ANYTIME)
    probe.run(0, probe.steps)
    t0 = probe.optimizer.t0
    assert t0 is not None
    _, statistic, spread = probe.optimizer.checks[-1]
    margin = (1 - statistic) / math.hypot(spread, probe.optimizer.confinement_floor())
    assert margin > 6, margin
    splits = sorted({max(1, t0 - 3), max(1, t0 - 1), min(probe.steps - 1, t0 + 1)})
    for split in splits:
        test_resumed_run_is_the_uninterrupted_run(MuonRestoring, ANYTIME, split, split >= t0)


def test_pure_noise_muon_resumes_with_a_cold_cache():
    test_resumed_run_is_the_uninterrupted_run(MuonNoise, ANYTIME, 12, None)


def test_load_state_dict_invalidates_confinement_view_cache():
    first, second = Restoring(**ANYTIME), Restoring(**ANYTIME)
    second.noise = [{k: value * (-1) ** t for k, value in noise.items()}
                    for t, noise in enumerate(second.noise)]
    first.run(0, 10)
    second.run(0, 10)
    before = first.optimizer.confinement_null()
    expected = second.optimizer.confinement_null()
    assert before != expected
    assert hasattr(first.optimizer, "_confinement_view_cache")
    first.optimizer.load_state_dict(second.optimizer.state_dict())
    assert not hasattr(first.optimizer, "_confinement_view_cache")
    assert first.optimizer.confinement_null() == expected
    assert first.optimizer.confinement_null() != before


def test_loading_needs_an_optimizer_built_like_the_saved_one():
    anytime, plain, fixed = Restoring(**ANYTIME), Restoring(lr_free=True), Restoring()
    saved = anytime.optimizer.state_dict()
    with pytest.raises(ValueError, match="built with"):
        plain.optimizer.load_state_dict(saved)
    with pytest.raises(ValueError, match="not lr_free"):
        fixed.optimizer.load_state_dict(saved)
    with pytest.raises(ValueError, match="is lr_free"):
        anytime.optimizer.load_state_dict(fixed.optimizer.state_dict())


@pytest.mark.parametrize("side", ["in", "out"])
def test_anytime_average_is_retracted_like_the_step(side):
    """On a per-row (per-column) sphere with unequal radii and unequal rotations the average goes back to each
    row's (column's) own radius, not to the matrix's Frobenius norm."""
    generator = torch.Generator().manual_seed(0)
    scale = torch.tensor([0.5, 1.0, 2.0, 3.0, 4.0, 6.0])
    w = torch.nn.Parameter(torch.randn(6, 6, generator=generator) * (scale[:, None] if side == "in" else scale[None, :]))
    dim = 1 if side == "in" else 0
    radii = w.detach().norm(dim=dim, keepdim=True)
    opt = EngineOptimizer([{"params": [w], "lr": 1.0, "direction": "adam", "sphere": True, "per": "row", "side": side}],
                          lr_free=True, anytime=True, average_power=2.0, window=10, check_every=5)
    steady = torch.randn(6, 6, generator=generator)
    turning = (0,) if side == "in" else (slice(None), 0)
    expected = w.detach().clone()
    for t in range(1, 21):
        w.grad = steady * (-1) ** t                                # the steps of all but one vector cancel
        w.grad[turning] = steady[turning]                          # that row (column) keeps turning
        opt.step()
        c = 3 / (t + 2)
        expected = (1 - c) * expected + c * w.detach()
        expected = expected * radii / expected.norm(dim=dim, keepdim=True)
    anchor = opt.anchors[0][1]
    moved = (w.detach() / radii - anchor / radii).norm(dim=dim)       # the unit vectors' displacements
    assert moved.max() > 3 * moved.min()                         # unequal rotations
    with opt.use_average():
        average = w.detach().clone()
    assert torch.allclose(average.norm(dim=dim, keepdim=True), radii, rtol=1e-5)
    assert torch.allclose(average, expected, rtol=1e-4, atol=1e-6)


def test_weight_decay_shrinks_a_free_parameter_by_one_minus_lr_wd():
    """The engine's coupled decay (the step includes -lr wd theta, as torch.optim.AdamW applies it), on a free group;
    a zero gradient leaves only the decay. lr_free uses its current lr (ratio x angle)."""
    w = torch.nn.Parameter(torch.ones(4, 3))
    plain = torch.nn.Parameter(torch.ones(4, 3))
    opt = EngineOptimizer([{"params": [w], "lr": 0.1, "weight_decay": 1.0, "direction": "sgd"},
                           {"params": [plain], "lr": 0.1, "direction": "sgd"}])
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


def test_weight_decay_on_a_sphere_is_refused():
    """The radius replaces decay on a sphere: a nonzero weight_decay there is an error, not silently ignored."""
    w = torch.nn.Parameter(torch.randn(4, 3))
    with pytest.raises(ValueError, match="radius replaces decay"):
        EngineOptimizer([{"params": [w], "lr": 0.1, "direction": "adam", "sphere": True, "weight_decay": 0.1}])
    EngineOptimizer([{"params": [w], "lr": 0.1, "direction": "adam", "sphere": True, "weight_decay": 0.0}])


@pytest.mark.parametrize("settings", [{"betas": (0.5, 0.9)}, {"direction": "muon"}])
def test_lr_free_load_rejects_different_group_filters(settings):
    def optimizer(settings):
        return EngineOptimizer([{"params": [torch.nn.Parameter(torch.ones(4, 4))], "lr": 1.0,
                                 "sphere": True, "direction": "adam", **settings}], lr_free=True)
    saved = optimizer({}).state_dict()
    target = optimizer(settings)
    with pytest.raises(ValueError, match="built with"):
        target.load_state_dict(saved)


def test_adam_ignores_the_muon_momentum_setting_when_loading():
    """The generic ``momentum`` group option configures transforms that expose momentum (not Adam, whose filters
    are its betas), so changing it leaves both the executed transform and checkpoint-compatible state unchanged."""
    def optimizer(momentum):
        return EngineOptimizer([{"params": [torch.nn.Parameter(torch.ones(4, 4))], "lr": 1.0,
                                 "sphere": True, "direction": "adam", "momentum": momentum}], lr_free=True)

    source, target = optimizer(0.95), optimizer(0.8)
    assert source.param_groups[0]["transform"] == target.param_groups[0]["transform"]
    target.load_state_dict(source.state_dict())


@pytest.mark.parametrize("setting,value", [("per", "row"), ("side", "out"), ("out_ndim", 2),
                                             ("eps", 1e-6), ("sphere", False), ("step", "raw")])
def test_lr_free_load_validates_geometry_and_numerics_before_mutation(setting, value):
    parameter = torch.nn.Parameter(torch.ones(4, 4))
    source = EngineOptimizer([{"params": [parameter], "lr": 1.0, "sphere": True,
                               "direction": "adam"}], lr_free=True)
    saved = source.state_dict()
    target_parameter = torch.nn.Parameter(torch.ones(4, 4))
    group = {"params": [target_parameter], "lr": 1.0, "sphere": True, "direction": "adam", setting: value}
    if setting == "sphere":
        group["sphere"] = True
        saved["lr_free"]["config"]["groups"][0]["sphere"] = False
    if setting == "step":
        group["step"] = "normalized"
        saved["lr_free"]["config"]["groups"][0]["step"] = "raw"
    target = EngineOptimizer([group], lr_free=True)
    old_lr = target.param_groups[0]["lr"]
    with pytest.raises(ValueError, match="built with"):
        target.load_state_dict(saved)
    assert target.param_groups[0]["lr"] == old_lr and target.state == {}


def test_lr_free_load_rejects_parameter_shape_before_mutation():
    source = EngineOptimizer([{"params": [torch.nn.Parameter(torch.ones(4, 4))], "lr": 1.0,
                               "sphere": True, "direction": "adam"}], lr_free=True)
    target = EngineOptimizer([{"params": [torch.nn.Parameter(torch.ones(4, 5))], "lr": 1.0,
                               "sphere": True, "direction": "adam"}], lr_free=True)
    with pytest.raises(ValueError, match="built with"):
        target.load_state_dict(source.state_dict())
    assert target.state == {}


def test_lr_free_load_validates_nested_entries_before_mutation():
    source = Restoring(**ANYTIME).optimizer
    saved = source.state_dict()
    del saved["lr_free"]["snapshots"][0][1][0]
    target = Restoring(**ANYTIME).optimizer
    before = [(g["lr"], g["weight_decay"]) for g in target.param_groups]
    with pytest.raises(ValueError, match="snapshot"):
        target.load_state_dict(saved)
    assert [(g["lr"], g["weight_decay"]) for g in target.param_groups] == before
    assert target.state == {}


def test_load_refuses_sphere_decay():
    opt = Restoring().optimizer
    saved = opt.state_dict()
    saved["param_groups"][0]["weight_decay"] = 0.1
    with pytest.raises(ValueError, match="radius replaces decay"):
        opt.load_state_dict(saved)
    assert opt.param_groups[0]["weight_decay"] == 0


@pytest.mark.parametrize("anytime_mode", [False, True])
@pytest.mark.parametrize("gradient", [0.0, 2.0])
def test_lr_free_decay_before_direction_and_anytime_rule(anytime_mode, gradient):
    from tensor_engine.sde import anytime

    sphere = torch.nn.Parameter(torch.ones(4, 4))
    free = torch.nn.Parameter(torch.ones(4))
    opt = EngineOptimizer([{"params": [sphere], "lr": 1.0, "sphere": True, "direction": "adam"},
                           {"params": [free], "lr": 0.5, "direction": "sgd", "betas": (0.0, 0.0), "weight_decay": 0.3}],
                          lr_free=True, anytime=anytime_mode, window=10, check_every=5)
    for _ in range(3):
        before = free.detach().clone()
        free.grad = torch.full_like(free, gradient)
        eta = opt.angle
        opt.step()
        assert opt.param_groups[1]["weight_decay"] == 0.3
        assert torch.allclose(free, before * (1 - 0.5 * eta * 0.3) - 0.5 * eta * free.grad, atol=1e-7, rtol=0)
    if not anytime_mode:
        return
    opt.t0, opt.eta0 = opt.t, eta
    opt.duration_rules = replace(opt.duration_rules, weight_decay=Mono.of(tokens=-0.25))
    saved = opt.state_dict()
    for _ in range(3):
        before = free.detach().clone()
        rule = anytime(opt.duration_rules, opt.t + 1, opt.t0)
        lr, wd = 0.5 * opt.eta0 * rule["lr"], 0.3 * rule["weight_decay"]
        duration = anytime(opt.beta_duration_rules[1], opt.t + 1, opt.t0)
        beta1 = 1 - duration["one_minus_beta1"]
        old_m = opt.state[free]["m"].clone()
        opt.step()
        assert opt.param_groups[1]["weight_decay"] == wd
        direction = beta1 * old_m + free.grad
        assert torch.allclose(free, before * (1 - lr * wd) - lr * direction, atol=1e-7, rtol=0)
    opt.load_state_dict(saved)
    opt.step()
    assert opt.param_groups[1]["weight_decay"] == 0.3 * anytime(opt.duration_rules, 4, 3)["weight_decay"]


def test_manifold_enums_are_serialized_as_plain_strings_for_weights_only_load():
    from tensor_engine import ManifoldPer, ManifoldStep

    parameter = torch.nn.Parameter(torch.ones(3, 4))
    optimizer = EngineOptimizer([{"params": [parameter], "lr": 0.1, "direction": "adam", "sphere": True,
                                  "per": ManifoldPer.ROW, "step": ManifoldStep.NORMALIZED}])
    group = optimizer.param_groups[0]
    assert type(group["per"]) is str and type(group["step"]) is str

    buffer = io.BytesIO()
    torch.save(optimizer.state_dict(), buffer)
    restored = torch.load(io.BytesIO(buffer.getvalue()), weights_only=True)
    saved_group = restored["param_groups"][0]
    assert type(saved_group["per"]) is str and type(saved_group["step"]) is str
    assert (saved_group["per"], saved_group["step"]) == ("row", "normalized")


def test_step_observer_receives_only_states_updated_in_the_current_step():
    first = torch.nn.Parameter(torch.zeros(2))
    second = torch.nn.Parameter(torch.zeros(2))
    observed_ages = []

    def observer(group, states):
        observed_ages.append([state["t"] for state in states])

    optimizer = EngineOptimizer([{"params": [first, second], "lr": 0.1, "eps": 2.0,
                                  "direction": "adam", "name": "pair"}], betas=(0.5, 0.75),
                                step_observer=observer)
    gradients = ((torch.tensor([3.0, 4.0]), None),
                 (torch.tensor([1.0, 2.0]), torch.tensor([8.0, 4.0])))
    for pair in gradients:
        for parameter, gradient in zip((first, second), pair):
            parameter.grad = gradient
        optimizer.step()

    assert observed_ages == [[1], [2, 1]]
    assert [optimizer.state[first]["t"], optimizer.state[second]["t"]] == [2, 1]


def test_default_optimizer_does_not_checkpoint_observation_state():
    parameter = torch.nn.Parameter(torch.zeros(2))
    optimizer = EngineOptimizer([{"params": [parameter], "lr": 0.1, "direction": "adam"}])
    parameter.grad = torch.ones(2)
    optimizer.step()

    assert "damping_history" not in optimizer.param_groups[0]
    assert "damping_history" not in optimizer.state_dict()["param_groups"][0]
