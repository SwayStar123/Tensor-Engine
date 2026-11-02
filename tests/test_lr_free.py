"""Learning-rate-free training in angle units (EngineOptimizer(lr_free=True))."""
import math

import pytest
import torch

from tensor_engine import derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer, momentum_walk

from tensor_engine.model_zoo.models import deep_transformer


def test_momentum_walk_limits():
    assert momentum_walk(1, 0.95) == pytest.approx(1.0)
    assert momentum_walk(100, 0.0) == pytest.approx(10.0)                      # no momentum: sqrt(t)
    tau = (1 + 0.95) / (1 - 0.95)
    assert momentum_walk(100_000, 0.95) / math.sqrt(tau * 100_000) == pytest.approx(1.0, rel=1e-3)
    assert momentum_walk(3, 0.95) == pytest.approx(3.0, rel=0.05)              # short paths coherent


def setup():
    geometry = PRESETS["hyperp"]
    graph = deep_transformer(modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    base = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    torch.manual_seed(0)
    model = GraphModel(graph, d, rules, Shape(base, {"width": 2.0, "depth": 1.0}, {"stream": 2}))
    groups = param_groups(model, 1.0, 1e-8, optimizer=geometry.optimizer,
                          base_betas=(0.9, 0.99))       # lrs are engine ratios
    return model, EngineOptimizer(groups, lr_free=True, r_eps=1e-2)


def test_lr_free_trains_and_sets_its_own_angle():
    model, opt = setup()
    # each sphere matrix walks with its own group's filter: HyperP's hidden matrices with Muon's Nesterov
    # momentum (0.95), its head with Adam's EMA (0.9)
    rates = {rho.slowest for _, rho in opt.walk_filters}
    assert rates == {0.95, 0.9}
    # the walk at the calibration window is the RMS of the matrices' derived walks;
    # Muon's is below the EMA formula (orthogonalisation)
    assert opt.walk(opt.calibration) == pytest.approx(math.sqrt(sum(w * w for w in opt.walk_window) / len(opt.walk_window)))
    ratio = opt.walk(100) / momentum_walk(100, 0.95)
    assert 0.7 < ratio < 0.9
    assert opt.angle == pytest.approx(1e-2 / opt.walk(1))         # starts at r_eps over one step's walk
    tokens = torch.randint(0, 32, (4, 16))
    losses = []
    for _ in range(40):
        (logits,), _ = model(tokens)
        loss = loss_fn([logits], tokens)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    assert opt.displacement() > 1e-2 and opt.r_max >= opt.displacement() - 1e-9
    # the angle is the distance moved over what this optimizer's noise would move in as many steps
    assert opt.angle == pytest.approx(opt.r_max / opt.walk(opt.t + 1))


def test_lr_free_needs_sphere_parameters():
    geometry = PRESETS["mup"]
    graph = deep_transformer(modern=True)
    d = derive_for(graph, geometry.optimizer)
    rules = parameterize(d, geometry.optimizer)
    model = GraphModel(graph, d, rules, Shape({"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32},
                                              {"width": 1.0, "depth": 1.0}, {"stream": 2}))
    with pytest.raises(ValueError, match="lr_free measures angles on sphere parameters; the optimizer has none"):
        EngineOptimizer(param_groups(model, 1.0, 1e-8, optimizer=geometry.optimizer,
                                     base_betas=(0.9, 0.99)), lr_free=True)


def test_lr_free_rejects_raw_sphere_steps():
    """A raw sphere step's angle depends on the direction's size (Adam's |m / sqrt(v)| shrinks on noise),
    so no lr is an angle: lr_free refuses nGPT's raw steps. Groups that do not say take normalised
    steps, as `Sphere` does by default."""
    geometry = PRESETS["ngpt"]
    graph = deep_transformer(stream=geometry.stream)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    model = GraphModel(graph, d, rules, Shape({"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32},
                                              {"width": 1.0, "depth": 1.0}, {"stream": 2}))
    groups = param_groups(model, 1.0, 1e-8, optimizer=geometry.optimizer, base_betas=(0.9, 0.99))
    assert any(g["sphere"] and g["step"] == "raw" for g in groups)
    with pytest.raises(ValueError, match="raw or tangent steps"):
        EngineOptimizer(groups, lr_free=True)
    EngineOptimizer(groups)                                   # with a learning rate they are fine
    w = torch.nn.Parameter(torch.randn(8, 8))
    opt = EngineOptimizer([{"betas": (0.9, 0.99), "params": [w], "lr": 1.0, "sphere": True, "direction": "adam"}],
                          lr_free=True)
    assert opt.param_groups[0]["step"] == "normalized"


def test_noise_walk_matches_the_ema_formula_without_momentum():
    from .walk_simulation import noise_walk

    group = dict(direction="adam", sphere=True, per="matrix", step="normalized", side="in")
    walk = noise_walk((32, 32), group, (10, 50), betas=(0.0, 0.99))        # memoryless steps
    assert walk[10] == pytest.approx(math.sqrt(10), rel=0.05) and walk[50] == pytest.approx(math.sqrt(50), rel=0.05)


def _anytime_model():
    geometry = PRESETS["hyperp"]
    graph = deep_transformer(modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    base = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    torch.manual_seed(0)
    model = GraphModel(graph, d, rules, Shape(base, {"width": 2.0, "depth": 1.0}, {"stream": 2}))
    return model, param_groups(model, 1.0, 1e-8, optimizer=geometry.optimizer, base_betas=(0.9, 0.99))


def test_anytime_detects_confinement_and_then_decays_as_t_to_the_minus_half():
    """Training on one fixed batch drives the weights into a basin: the detector fires (after its first
    possible check, so it detected something), then the angle decays as (t / t0)^-1/2."""
    model, groups = _anytime_model()
    opt = EngineOptimizer(groups, lr_free=True, anytime=True, average_power=(8.0, 2.0), window=50, check_every=10)
    tokens = torch.randint(0, 32, (4, 16))
    for _ in range(600):
        (logits,), _ = model(tokens)
        opt.zero_grad()
        loss_fn([logits], tokens).backward()
        opt.step()
    assert opt.t0 is not None and opt.window < opt.t0 < 600
    assert opt.angle == pytest.approx(opt.eta0 * (601 / opt.t0) ** -0.5)
    before = [p.detach().clone() for p in opt.params]
    with opt.use_average(2.0):
        assert any(not torch.equal(p, b) for p, b in zip(opt.params, before))
    assert all(torch.equal(p, b) for p, b in zip(opt.params, before))


def test_anytime_betas_use_each_groups_resolved_memory_class():
    """A normalised sphere has fixed memory while the same raw Adam transform follows the duration clock."""
    from tensor_engine.calculus import transform_named

    sphere = torch.nn.Parameter(torch.eye(2))
    raw = torch.nn.Parameter(torch.ones(2))
    groups = [
        {"betas": (0.8, 0.6), "params": [sphere], "lr": 1.0, "transform": transform_named("adam"),
         "sphere": True, "step": "normalized"},
        {"betas": (0.8, 0.6), "params": [raw], "lr": 1.0, "transform": transform_named("adam"), "sphere": False},
    ]
    opt = EngineOptimizer(groups, lr_free=True, anytime=True,
                          window=2, check_every=1)
    assert [group["memory_class"] for group in opt.param_groups] == ["fixed", "slow"]
    opt.t = opt.t0 = 1
    opt.eta0 = 0.01
    sphere.grad = torch.ones_like(sphere)
    raw.grad = torch.ones_like(raw)
    opt.step()
    assert opt.param_groups[0]["betas"] == (0.8, 0.6)
    assert opt.param_groups[1]["betas"] == pytest.approx((0.9, 0.8))


def test_adam_bias_correction_tracks_varying_beta_products():
    """A constant gradient stays a unit Adam direction as both EMA clocks change between steps."""
    parameter = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    opt = EngineOptimizer([{"betas": (0.9, 0.99), "params": [parameter], "lr": 1.0, "direction": "adam"}], eps=0.0)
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


def test_anytime_does_not_fire_on_a_random_walk():
    """Pure-noise gradients: a random walk on the sphere is not confinement (the curvature-corrected
    null). Before the audit's fix the detector fired on this."""
    model, groups = _anytime_model()
    opt = EngineOptimizer(groups, lr_free=True, anytime=True, window=50, check_every=10)
    torch.manual_seed(1)
    for _ in range(400):
        for p in opt.params:
            p.grad = torch.randn_like(p)
        opt.step()
    assert opt.t0 is None


def test_anytime_schedule_is_derived_from_the_slowest_filter():
    """HyperP's slowest filter is Muon's Nesterov momentum 0.95: memory 20 steps, window 3 memories, a check every
    memory, the first window starting at step 0 when every transform's null is exact from the init (first check at 60;
    after one memory, 80, otherwise). Explicit settings must stay on the grid."""
    from tensor_engine.walk import confinement_schedule

    assert confinement_schedule(0.95) == (60, 20) and confinement_schedule(0.9) == (30, 10)
    assert confinement_schedule(0.0) == (3, 1)
    model, groups = _anytime_model()
    opt = EngineOptimizer(groups, lr_free=True, anytime=True)
    assert (opt.window, opt.check_every) == (60, 20)
    with pytest.raises(ValueError, match="multiple"):
        EngineOptimizer(_anytime_model()[1], lr_free=True, anytime=True, window=50, check_every=20)


def test_anytime_first_check_is_at_the_first_window_and_calibrated_on_noise():
    """Pure noise: the first check is at window + first_start (HyperP's Muon and Adam nulls are exact from the init, so
    its first window starts at step 0), and every statistic (early ones included) is within its null sd of 1 on 6
    seeds, without a firing."""
    z = []
    for seed in range(6):
        model, groups = _anytime_model()
        opt = EngineOptimizer(groups, lr_free=True, anytime=True)
        gen = torch.Generator().manual_seed(seed)
        for _ in range(3 * opt.window):
            for p in opt.params:
                p.grad = torch.randn(p.shape, generator=gen)
            opt.step()
        assert opt.first_start == 0
        assert opt.t0 is None and opt.checks[0][0] == opt.window + opt.first_start
        z += [(s - 1) / sd for _, s, sd in opt.checks]
    assert min(z) > -3 and abs(sum(z) / len(z)) < 0.5, z


def test_anytime_fires_at_different_steps_across_conditions():
    """The detector localises the onset: fixed batch vs fresh batches, and a 3x larger starting angle, fire at
    different steps, none at the first possible check (cf. experiments/confinement_fire.py)."""
    fired = {}
    for mode, r_eps in (("fixed", 1e-2), ("stream", 1e-2), ("fixed", 3e-2)):
        model, groups = _anytime_model()
        opt = EngineOptimizer(groups, lr_free=True, anytime=True, r_eps=r_eps)
        gen = torch.Generator().manual_seed(0)
        fixed = torch.randint(0, 32, (4, 16), generator=gen)
        for _ in range(300):
            tokens = fixed if mode == "fixed" else torch.randint(0, 32, (4, 16), generator=gen)
            (logits,), _ = model(tokens)
            opt.zero_grad()
            loss_fn([logits], tokens).backward()
            opt.step()
            if opt.t0 is not None:
                break
        fired[mode, r_eps] = opt.t0
    assert all(t is not None and t > opt.window + opt.first_start for t in fired.values()), fired
    assert len(set(fired.values())) == 3, fired
