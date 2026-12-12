"""experiments/hf_pergroup.py: role multipliers on the real engine groups, the per-role schedule and fits on synthetic
landscapes with known octave optima, every verdict / gap rule, and a toy end-to-end run."""
from __future__ import annotations

import contextlib
import dataclasses
import json
import math

import pytest
import torch

import experiments.hf_pergroup as hp
import experiments.hf_transfer as h
from experiments.release.arms import ROLES, TUNED_ROLES
from tests.test_hf_transfer import TOY, InlinePool, fill, proxy_factor, synthetic_source

INF = math.inf
P = h.Protocol(**h.FOLLOWUP)
TOY_P = dataclasses.replace(TOY, **{**h.FOLLOWUP, "widths": TOY.widths})
WIDTHS = (128, 512)
COND = {w: (w, 2) for w in WIDTHS}


# ---------------------------------------------------------------- role multipliers on the real engine groups

VIT_ROLES = ROLES
LLAMA_ROLES = TUNED_ROLES


def expected_role(model, name):
    """The release PROTOCOL.md role of a parameter, written out by name as an oracle (the code never uses names)."""
    def has(*ends):
        return name.endswith(ends)
    if model == "vit":
        if has("patch_embed.proj.weight", "cls_token", "pos_embed"):
            return "in"
        if has("head.weight"):
            return "out"
        if has("head.bias"):
            return "other"
        if has("attn.qkv.weight", "mlp.fc1.weight"):
            return "hidden"
        if has("attn.proj.weight", "mlp.fc2.weight"):
            return "write"
        return "vector"
    if has("embed_tokens.weight"):
        return "in"
    if has("lm_head.weight"):
        return "out"
    if has("q_proj.weight", "k_proj.weight", "v_proj.weight", "gate_proj.weight", "up_proj.weight"):
        return "hidden"
    if has("o_proj.weight", "down_proj.weight"):
        return "write"
    return "vector"


@pytest.fixture(params=["vit", "llama"])
def model(request):
    return request.param


@pytest.mark.corpus
def test_engine_roles_are_the_release_protocol_roles(model):
    traced = h.engine(model, TOY)[0]
    from experiments.release.arms import engine_roles
    found = engine_roles(traced)
    _, optimizer = h.make_arm(TOY, model, "engine", 64, 2, -9.0, 1)
    assert [found[traced.engine_name(g["name"])] for g in optimizer.param_groups] == [
        expected_role(model, g["name"]) for g in optimizer.param_groups]
    assert set(found.values()) == set(VIT_ROLES if model == "vit" else LLAMA_ROLES)


@pytest.mark.corpus
def test_a_role_multiplier_reaches_exactly_that_roles_groups(model):
    traced, _, rules = h.engine(model, TOY)
    moved = proxy_factor(traced, {"width": 64, "depth": 2})
    base_net, base = h.make_arm(TOY, model, "engine", 64, 2, -9.0, 1)
    for role in VIT_ROLES if model == "vit" else LLAMA_ROLES:
        net, scaled = h.make_arm(TOY, model, "engine", 64, 2, -9.0, 1, {role: 4.0})
        assert all(torch.equal(x, y) for x, y in zip(base_net.parameters(), net.parameters())), role   # init untouched
        hit = 0
        for group, plain in zip(scaled.param_groups, base.param_groups):
            engine_lr = 2.0 ** -9 * moved(rules[traced.engine_name(group["name"])].lr)
            is_role = expected_role(model, group["name"]) == role
            hit += is_role
            assert plain["lr"] == pytest.approx(engine_lr), group["name"]
            assert group["lr"] == pytest.approx(engine_lr * (4.0 if is_role else 1.0)), (role, group["name"])
            assert group["role"] == expected_role(model, group["name"])
            assert {k: v for k, v in group.items() if k not in ("params", "lr", "role")} == {
                k: v for k, v in plain.items() if k not in ("params", "lr")}
        assert hit > 0, role


@pytest.mark.corpus
def test_without_multipliers_role_scaling_never_runs(model, monkeypatch):
    def refuse(*args):
        raise AssertionError("role scaling ran without a multiplier")
    monkeypatch.setattr(h, "_scale_role_lr", refuse)
    for role_lr in (None, {}):
        _, optimizer = h.make_arm(TOY, model, "engine", 64, 2, -9.0, 1, role_lr)
        assert all("role" not in g for g in optimizer.param_groups)


@pytest.mark.corpus
def test_the_multiplier_scales_adamw_decay_with_the_lr(model):
    def decay_after_a_zero_gradient_step(role_lr):
        net, optimizer = h.make_arm(TOY, model, "engine", 64, 2, -9.0, 1, role_lr)
        before = {n: p.detach().clone() for n, p in net.named_parameters()}
        for p in net.parameters():
            p.grad = torch.zeros_like(p)
        optimizer.step()
        def decay(n, p):
            ratio = p.detach().double() / before[n].double()
            return 1 - float(ratio[before[n] != 0].mean()) if before[n].any() else 0.0    # zero bias: nothing to decay
        return {n: decay(n, p) for n, p in net.named_parameters()}
    plain = decay_after_a_zero_gradient_step(None)
    for multiplier in (4.0, 0.25):
        scaled = decay_after_a_zero_gradient_step({"hidden": multiplier})
        for name in plain:
            hidden = expected_role(model, name) == "hidden"
            assert scaled[name] == pytest.approx(plain[name] * (multiplier if hidden else 1.0), rel=1e-3), name
    assert any(v > 0 for v in plain.values())


@pytest.mark.corpus
def test_unknown_or_absent_role_and_non_engine_arm_raise(model):
    with pytest.raises(ValueError, match="no parameter has: \\['nonsense'\\]"):
        h.make_arm(TOY, model, "engine", 64, 2, -9.0, 1, {"nonsense": 2.0})
    if model == "llama":                                # a real role name the model has no parameter of
        with pytest.raises(ValueError, match="no parameter has: \\['other'\\]"):
            h.make_arm(TOY, model, "engine", 64, 2, -9.0, 1, {"other": 2.0})
    with pytest.raises(ValueError, match="engine arms"):
        h.make_arm(TOY, model, "sp", 64, 2, -9.0, 1, {"hidden": 2.0})


@pytest.mark.corpus
def test_train_runs_with_the_scaled_lrs_and_records_the_multipliers(model, tmp_path, monkeypatch):
    source = synthetic_source(model, tmp_path)
    nets = []
    real = h.make_arm

    def capture(*args):
        arm = real(*args)
        nets.append(arm[0])
        return arm
    monkeypatch.setattr(h, "make_arm", capture)
    point = h.Point("engine", 32, 2, -18, 1)
    assert "role_lr" not in h.train(TOY_P, model, point, source)       # the old arms' records are unchanged
    record = h.train(TOY_P, model, point, source, {"hidden": 0.0})            # lr 0: that role's tensors never move
    assert record["role_lr"] == {"hidden": 0.0}
    start = real(TOY_P, model, "engine", 32, 2, -9.0, 1)[0]
    moved = {name: not torch.equal(p, q) for (name, p), q in zip(nets[-1].named_parameters(), start.parameters())}
    assert not any(m for name, m in moved.items() if expected_role(model, name) == "hidden")
    assert all(m for name, m in moved.items() if expected_role(model, name) == "out")


@pytest.mark.corpus
def test_a_zero_multiplier_gives_the_role_lr_exactly_zero_and_its_parameters_never_move(model):
    net, optimizer = h.make_arm(TOY, model, "engine", 64, 2, -9.0, 1, {"write": 0.0})
    start = {name: p.detach().clone() for name, p in net.named_parameters()}
    generator = torch.Generator().manual_seed(0)
    for _ in range(3):
        for p in net.parameters():
            p.grad = torch.randn(p.shape, generator=generator)
        optimizer.step()
    write = [g for g in optimizer.param_groups if g["role"] == "write"]
    assert write and all(g["lr"] == 0.0 and g["weight_decay"] > 0 for g in write)     # decay is lr-coupled: none
    for name, p in net.named_parameters():
        assert torch.equal(p, start[name]) == (expected_role(model, name) == "write"), name


# ---------------------------------------------------------------- synthetic landscapes

CURVATURE = 0.1


def optima_table(**per_role):
    """role -> {width: true optimum in octaves}; a role given one value has it at both widths."""
    return {r: v if isinstance(v, dict) else dict.fromkeys(WIDTHS, v) for r, v in per_role.items()}


def landscape(optima, seed_shift=0.0, test_shift=0.0, vector_limit=1, frozen=None):
    """(val, test) loss of an engine point: a separable bowl in the octave of every role (seed s moves a role's
    optimum by (s - 2) * seed_shift); the test optimum is test_shift octaves away and the test loss 0.5 higher. The
    vector role diverges at `vector_limit` octaves; a frozen role (octave None) adds frozen[width] to the loss."""
    def term(width, octs, seed, shift, role, o):
        if octs.get(role, 0.0) is None:
            return frozen[width]
        return CURVATURE * (octs.get(role, 0.0) - o[width] - shift - (seed - 2) * seed_shift) ** 2

    def loss(width, octs, seed, shift=0.0):
        if octs.get("vector", 0) >= vector_limit and "vector" in optima:
            return INF
        return 1 + sum(term(width, octs, seed, shift, r, o) for r, o in optima.items())
    return lambda width, octs, seed: (loss(width, octs, seed), loss(width, octs, seed, test_shift) + 0.5)


PHASE_B_CODE, FOLLOWUP_CODE = {"commit": "b" * 40, "dirty": False}, {"commit": "f" * 40, "dirty": True}


def record_of(val, test):
    return {"val": None if val == INF else val, "test": None if test == INF else test, "clipped_fraction": None,
            "code": PHASE_B_CODE}


def play(land, roles, width=128, p=P):
    """Run the role schedules at one width against a landscape; returns the run table."""
    runs = {}
    while points := hp.role_points(runs, roles, COND[width], p):
        for pt in points:
            runs.setdefault((pt.arm, pt.width, pt.depth), {})[(pt.k, pt.seed)] = record_of(
                *land(width, hp.octaves(pt), pt.seed))
    return runs


def js(runs, role, width=128):
    return {k for k in runs[(role, width, 2)]}


def test_interior_optimum_is_in_octaves_not_grid_halves():
    land = landscape(optima_table(**{"in": 0.3, "hidden": 0.0}))
    runs = play(land, ["in", "hidden"])
    fit = hp.role_fit(runs, "in", COND[128], P)
    assert fit.optimum == pytest.approx(0.3) and fit.best == 0 and fit.why is None      # not 0.15: the step is 1 octave
    assert fit.seed_optima == pytest.approx([0.3] * 3)
    assert js(runs, "in") == {(j, 1) for j in (-2, -1, 1, 2)} | {(j, s) for j in (-1, 1) for s in (2, 3)}
    assert hp.role_fit(runs, "hidden", COND[128], P).optimum == pytest.approx(0.0)
    default_step = h.fit_condition(hp.role_losses(runs, "in", COND[128]), 0, hp.role_protocol(P))
    assert default_step.optimum == pytest.approx(0.15)                                  # half an octave per index


def test_j0_is_one_shared_set_of_three_seeds_that_no_role_owns():
    land = landscape(optima_table(**{"in": 3.2, "hidden": 0.2}))
    runs = play(land, ["in", "hidden"])                                    # "in" never needs j 0 seeds 2, 3
    assert js(runs, "all") == {(0, 1), (0, 2), (0, 3)}
    assert all(j != 0 for role in ("in", "hidden") for j, _ in js(runs, role))
    assert hp.role_losses(runs, "in", COND[128])[(0, 2)] == hp.role_losses(runs, "hidden", COND[128])[(0, 2)]
    points = hp.role_points({}, ["in", "hidden"], COND[128], P)
    assert len(points) == len(set(points)) and sum(pt.arm == "all" for pt in points) == 3


def test_edge_minimum_extends_the_grid_one_octave_at_a_time_up_to_twice():
    runs = play(landscape(optima_table(**{"in": 3.2})), ["in"])
    assert {j for j, s in js(runs, "in") if s == 1} == {-2, -1, 1, 2, 3, 4}          # j = 0 is in "all"
    fit = hp.role_fit(runs, "in", COND[128], P)
    assert fit.best == 3 and fit.points == [2, 3, 4] and fit.optimum == pytest.approx(3.2)
    runs = play(landscape(optima_table(**{"in": -9.0})), ["in"])
    assert min(j for j, _ in js(runs, "in")) == -7 and max(j for j, _ in js(runs, "in")) == 2


def test_monotone_role_is_undetermined_edge_with_a_direction_after_two_shifts():
    runs = play(landscape(optima_table(**{"in": 12.0})), ["in"])
    fit = hp.role_fit(runs, "in", COND[128], P)
    assert fit.points == [3, 4, 5, 6, 7] and fit.best == 7 and (fit.optimum, fit.why) == (None, "edge")
    assert hp.direction(fit, hp.role_losses(runs, "in", COND[128])) == "up"
    assert max(j for j, _ in js(runs, "in")) == 7                                       # j stays within +-7
    runs = play(landscape(optima_table(**{"in": -12.0})), ["in"])
    fit = hp.role_fit(runs, "in", COND[128], P)
    assert fit.why == "edge" and fit.points == [-7, -6, -5, -4, -3]
    assert hp.direction(fit, hp.role_losses(runs, "in", COND[128])) == "down"


def test_seed_disagreement_shifts_the_window_and_gives_per_seed_optima():
    runs = play(landscape(optima_table(**{"in": 0.0}), seed_shift=0.8), ["in"])         # seed optima -0.8, 0, 0.8
    fit = hp.role_fit(runs, "in", COND[128], P)
    assert fit.points == [-2, -1, 0, 1] and fit.best == 0
    assert fit.optimum == pytest.approx(0.0) and fit.seed_optima == pytest.approx([-0.8, 0.0, 0.8])


def test_direction_rules():
    val = {(j, s): 1.0 for j in range(-3, 4) for s in h.SEEDS}
    def fit(why, best):
        return h.Fit([-1, 0, 1], best, None, why, [None] * 3)
    assert hp.direction(fit("edge", -1), val) == "down" and hp.direction(fit("edge", 1), val) == "up"
    assert hp.direction(fit("diverged neighbour", 0), {**val, (1, 2): INF}) == "up"
    assert hp.direction(fit("diverged neighbour", 0), {**val, (-1, 3): INF}) == "down"
    assert hp.direction(fit("diverged neighbour", 0), {**val, (-1, 3): INF, (1, 1): INF}) is None
    assert hp.direction(fit("not convex", 0), val) is None and hp.direction(fit("no finite loss", None), val) is None
    assert hp.direction(h.Fit([-1, 0, 1], 0, 0.1, None, [0.1] * 3), val) is None


def test_chosen_octaves_fallbacks():
    def fit(best, optimum, why):
        return h.Fit([], best, optimum, why, [None] * 3)
    chosen = hp.chosen_octaves({"a": fit(0, 0.3, None), "b": fit(2, None, "edge"),
                                "c": fit(1, None, "diverged neighbour"), "d": fit(None, None, "no finite loss")})
    assert chosen == {"a": 0.3, "b": 2.0, "c": 1.0, "d": 0.0}
    assert hp.chosen_octaves({"a": fit(0, 0.3, None), "b": fit(None, None, "incomplete")}) is None


# ---------------------------------------------------------------- verdict rules

def fit_of(optimum, seeds):
    return h.Fit([], 0, optimum, None, list(seeds))


def verdict(near, far):
    return hp.role_verdict(fit_of(*near), fit_of(*far))


def test_width_exponent_off_needs_a_shift_of_half_an_octave_with_one_sign_in_every_seed():
    assert verdict((-0.1, [-0.1] * 3), (0.6, [0.6] * 3)) == (hp.WIDTH_OFF, False)
    assert verdict((0.1, [0.1] * 3), (-0.6, [-0.6] * 3)) == (hp.WIDTH_OFF, False)
    assert verdict((0.0, [0.0] * 3), (0.5, [0.5] * 3)) == (hp.WIDTH_OFF, False)         # |s| = T counts
    assert verdict((0.0, [0.0] * 3), (0.49, [0.49] * 3))[0] != hp.WIDTH_OFF
    assert verdict((0.0, [0.0] * 3), (0.5, [0.5, 0.5, 0.0])) == (hp.INCONCLUSIVE, False)  # an exact 0 has no sign
    assert verdict((0.0, [0.0] * 3), (0.5, [0.5, 0.5, -0.1])) == (hp.INCONCLUSIVE, False)
    assert verdict((0.6, [0.6] * 3), (1.4, [1.4] * 3)) == (hp.WIDTH_OFF, False)         # rule 2 before rule 3


def test_width_exponent_is_noise_limited_when_a_seed_shift_is_under_half_an_octave():
    assert verdict((0.0, [0.0] * 3), (0.6, [0.6, 0.6, 0.4])) == (hp.WIDTH_OFF, True)
    assert verdict((0.0, [0.0] * 3), (0.6, [0.6, 0.6, 0.5])) == (hp.WIDTH_OFF, False)


def test_base_constant_off_needs_both_widths_and_all_six_seeds_beyond_half_an_octave_one_side():
    assert verdict((-0.7, [-0.7] * 3), (-0.8, [-0.8] * 3)) == (hp.BASE_OFF, False)
    assert verdict((0.9, [0.9] * 3), (0.5, [0.5] * 3)) == (hp.BASE_OFF, False)          # |o| = T at one width counts
    assert verdict((-0.4, [-0.4] * 3), (-0.7, [-0.7] * 3))[0] == hp.INCONCLUSIVE      # one width inside T
    assert verdict((-0.7, [-0.7] * 3), (0.8, [0.8] * 3))[0] == hp.WIDTH_OFF      # opposite signs: large shift
    assert verdict((-0.7, [-0.7, -0.7, 0.1]), (-0.8, [-0.8] * 3))[0] == hp.INCONCLUSIVE   # a seed on the other side
    assert verdict((-0.7, [-0.7, -0.7, 0.0]), (-0.8, [-0.8] * 3))[0] == hp.INCONCLUSIVE   # an exact 0 is neither side
    assert verdict((-0.7, [-0.7] * 3), (-0.7, [-0.7] * 3)) == (hp.BASE_OFF, False)


def test_base_constant_is_noise_limited_when_a_seed_optimum_is_inside_the_threshold():
    assert verdict((-0.7, [-0.7, -0.7, -0.3]), (-0.8, [-0.8] * 3)) == (hp.BASE_OFF, True)
    assert verdict((-0.7, [-0.7] * 3), (-0.8, [-0.8, -0.8, -0.1])) == (hp.BASE_OFF, True)


def test_consistent_with_the_engine_needs_small_optima_and_a_shift_range_containing_zero():
    assert verdict((0.1, [0.1] * 3), (0.1, [-0.1, 0.0, 0.3])) == (hp.CONSISTENT, False)  # shifts -0.2, -0.1, 0.2
    assert verdict((0.1, [0.1] * 3), (0.1, [0.1, 0.2, 0.3])) == (hp.CONSISTENT, False)   # min shift 0: inclusive
    assert verdict((0.0, [0.0] * 3), (0.2, [0.2] * 3)) == (hp.INCONCLUSIVE, False)       # all shifts positive
    assert verdict((0.0, [0.0] * 3), (0.5, [0.0] * 3))[0] == hp.INCONCLUSIVE            # |o(512)| = T is not < T
    assert verdict((-0.5, [0.0] * 3), (0.0, [0.0] * 3))[0] == hp.INCONCLUSIVE


def test_consistent_is_noise_limited_when_a_seed_value_reaches_a_threshold_the_rule_used():
    assert verdict((0.1, [0.1] * 3), (0.1, [-0.1, 0.0, 0.6])) == (hp.CONSISTENT, True)   # o_s = 0.6 >= T
    assert verdict((0.1, [0.1, 0.1, -0.5]), (0.1, [0.1, 0.1, 0.0])) == (hp.CONSISTENT, True)   # o_s = -0.5, s_s = 0.5
    assert verdict((0.1, [0.1] * 3), (0.1, [0.5, 0.0, -0.4])) == (hp.CONSISTENT, True)   # o_s = 0.5 is not < T


def test_an_undetermined_optimum_at_either_width_is_the_first_verdict():
    undetermined = h.Fit([], 2, None, "edge", [None] * 3)
    assert hp.role_verdict(undetermined, fit_of(0.0, [0.0] * 3)) == (hp.UNDETERMINED, False)
    assert hp.role_verdict(fit_of(0.0, [0.0] * 3), undetermined) == (hp.UNDETERMINED, False)


def test_labels_carry_noise_and_null_fired_suffixes_on_the_right_rules():
    label = hp.verdict_label
    assert label(hp.WIDTH_OFF, False, False) == "width exponent off"
    assert label(hp.WIDTH_OFF, True, True) == "width exponent off (noise-limited) (null fired)"
    assert label(hp.BASE_OFF, False, True) == "base constant off (null fired)"
    for rule in (hp.CONSISTENT, hp.INCONCLUSIVE, hp.UNDETERMINED):
        assert "null fired" not in label(rule, False, True)
    assert label(hp.CONSISTENT, True, False) == "consistent with the engine (noise-limited)"


def test_gain_and_above_null():
    val = {(0, 1): 1.3, (0, 2): 1.2, (0, 3): 1.1, (2, 1): 1.0, (2, 2): 1.1, (2, 3): 1.2}
    g = hp.gain(val, h.Fit([], 2, 2.0, None, []))
    assert g["mean"] == pytest.approx(0.1) and g["per_seed"] == pytest.approx([0.3, 0.1, -0.1])
    assert hp.gain(val, h.Fit([], None, None, "no finite loss", [])) is None
    null = {"mean": 0.05, "per_seed": [0.1, 0.0, 0.0]}
    assert hp.above_null({"mean": 0.2, "per_seed": [0.3, 0.1, 0.1]}, null) is True
    assert hp.above_null({"mean": 0.2, "per_seed": [0.3, 0.1, -0.1]}, null) is False   # a seed gain is not positive
    assert hp.above_null({"mean": 0.05, "per_seed": [0.3, 0.1, 0.1]}, null) is False   # not above the null's gain
    assert hp.above_null({"mean": 0.2, "per_seed": [0.3, 0.1, 0.0]}, null) is False    # zero is not positive
    assert hp.above_null({"mean": 0.2, "per_seed": [0.3] * 3}, None) is None
    assert hp.above_null({"mean": INF, "per_seed": [INF] * 3}, null) is None          # every j = 0 seed diverged


# ---------------------------------------------------------------- gap rules

def row(values, log2_lr=-10.0):
    return {"log2_lr": log2_lr, "test": list(values), "seed_ids": [1, 2, 3], "seeds": 3, "mean": sum(values) / 3,
            "range": max(values) - min(values), "clipped": [None] * 3}


def test_closes_is_the_one_sided_claim_rule():
    sp = row([1.50, 1.52, 1.51])                                       # range 0.02
    assert hp.closes(row([1.50, 1.54, 1.52]), sp) is True              # mean gap 0.01 <= 0.04
    assert hp.closes(row([1.40, 1.41, 1.42]), sp) is True              # better than SP closes it
    assert hp.closes(row([1.60, 1.62, 1.61]), sp) is False
    assert hp.closes(row([1.50 + 0.02] * 3), row([1.50] * 3)) is False
    assert hp.closes(row([1.50] * 3), row([1.50] * 3)) is True         # equal: the inequality is <=
    assert hp.closes(None, sp) is None and hp.closes(sp, None) is None


@pytest.mark.parametrize("diverged", [[1.5, INF, 1.5], [INF] * 3])
def test_a_row_with_a_diverged_seed_never_closes_or_agrees_in_either_argument_order(diverged):
    sp, bad = row([1.50, 1.52, 1.51]), row(diverged)
    assert hp.closes(bad, sp) is False                          # not inf - sp <= max(inf, r)
    assert hp.closes(sp, bad) is None                           # tuned SP has no finite mean: undefined
    assert hp.closes(bad, row([INF] * 3)) is None and hp.closes(row([INF] * 3), bad) is None
    assert hp.agrees(bad, (1.6, 0.05)) is False
    assert hp.agrees(None, (1.6, 0.05)) is None


def test_fractions_closed_on_means_only_when_the_gap_is_present_and_per_seed_where_defined():
    e, sp = row([1.8, 1.7, 1.6]), row([1.5, 1.5, 1.5])
    x = row([1.6, 1.6, 1.6])
    f = hp.fractions(e, x, sp, True)
    assert f["mean"] == pytest.approx(0.5)
    assert f["per_seed"] == pytest.approx([2 / 3, 0.5, 0.0])
    assert hp.fractions(e, x, sp, False)["mean"] is None
    assert hp.fractions(row([1.5, 1.4, 1.6]), x, sp, True)["per_seed"] == [None, None, 0.0]   # E <= SP: undefined
    assert hp.fractions(e, None, sp, True) is None
    assert hp.fractions(e, {**x, "seed_ids": [1, 2, 4]}, sp, True) is None
    for rows in ((row([1.8, INF, 1.6]), x, sp), (e, row([INF] * 3), sp), (e, x, row([1.5, 1.5, INF]))):
        assert hp.fractions(*rows, True) is None


@pytest.mark.parametrize("present, closes_t, closes_p, expected", [
    (False, True, True, "gap not reproduced"),
    (False, False, False, "gap not reproduced"),
    (True, True, True, "per-role base constants, and they transfer"),
    (True, True, False, "per-role lr, width-dependent"),
    (True, False, False, "not per-role lr: init or interactions"),
    (True, False, True, "inconclusive"),
    (None, True, True, None),
    (True, None, True, None),
    (True, True, None, None),
])
def test_the_five_readings_at_the_target(present, closes_t, closes_p, expected):
    assert hp.reading(present, closes_t, closes_p) == expected


# ---------------------------------------------------------------- phase A: base lr and its checks

def bowl(x0):
    def loss(k, s):
        return 1 + 0.1 * (k * h.LOG2_STEP - x0) ** 2
    return loss


def phase_a_runs(engine_at=-10.0, sp_at=-9.0, engine_land=None, p=P):
    """Phase A's run table from the hf_transfer schedule on bowls with known optima (`engine_at`: or {width: opt})."""
    runs = {}
    for arm, at in (("sp", sp_at), ("mup", -9.0), ("engine", engine_at)):
        optima = at if isinstance(at, dict) else dict.fromkeys(p.widths, at)
        for i, width in enumerate(p.widths):
            land = engine_land if arm == "engine" and engine_land else bowl(optima[width])
            fill(runs, (arm, width, 2), land, centre=h.grid_index(optima[p.widths[0]]) if i else -18, p=p)
    return runs


def write_phase_a(base, model, p, source="cifar", **kwargs):
    """`phase_a_runs` as run files, with phase A's protocol and provenance."""
    (base / "runs").mkdir(parents=True)
    h._check_out(base, p, model, source)
    for (arm, width, depth), rs in phase_a_runs(p=p, **kwargs).items():
        for (k, seed), r in rs.items():
            full = {**r, "model": model, "arm": arm, "width": width, "depth": depth, "log2_lr": k * h.LOG2_STEP,
                    "seed": seed}
            (base / "runs" / f"{model}_w{width}_d{depth}_{arm}_k{k}_s{seed}.json").write_text(json.dumps(full))


def now(source="cifar"):
    return h.provenance("vit", source)


@pytest.mark.corpus
def test_base_lr_is_read_from_phase_a_run_files(tmp_path):
    write_phase_a(tmp_path, "vit", P, engine_at=-10.2)
    assert hp.check_inputs("vit", P, now(), tmp_path / "out", tmp_path) == -20      # grid point nearest the fit
    fits = h.sweep_fits(h.load_runs(tmp_path, "vit"), P, "W")
    assert fits["engine"][0].optimum == pytest.approx(-10.2)


@pytest.mark.corpus
def test_phase_a_with_an_undetermined_proxy_optimum_missing_runs_or_another_protocol_refuses(tmp_path):
    write_phase_a(tmp_path / "edge", "vit", P, engine_land=lambda k, s: -k * h.LOG2_STEP)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="undetermined \\(edge\\)"):
        hp.check_inputs("vit", P, now(), out, tmp_path / "edge")
    h._check_out(tmp_path / "empty", P, "vit", "cifar")
    with pytest.raises(ValueError, match="undetermined \\(incomplete\\)"):
        hp.check_inputs("vit", P, now(), out, tmp_path / "empty")
    write_phase_a(tmp_path / "ok", "vit", P)
    with pytest.raises(ValueError, match="different protocol"):
        hp.check_inputs("vit", dataclasses.replace(P, steps=5), now(), out, tmp_path / "ok")


def test_phase_a_summary_reports_residual_global_shift_and_the_53_check():
    runs_a = phase_a_runs({128: -10.2, 512: -9.4})
    a = hp.phase_a_summary(runs_a, P, -20, "vit")
    assert a["residual"] == pytest.approx(-0.2) and a["global_shift"] == pytest.approx(0.8)
    assert a["seed_shifts"]["values"] == pytest.approx([0.8] * 3)
    repro = a["reproduction"]
    assert repro["proxy_optimum"] == {"grid": -10.0, "ref": -10.0, "agrees": True}
    assert repro["engine_transfer"]["ref"] == (1.720, 0.064) and repro["tuned_sp"]["ref"] == (1.632, 0.035)
    assert repro["engine_transfer"]["mean"] == pytest.approx(1.536) and repro["engine_transfer"]["agrees"] is False
    assert repro["tuned_sp"]["mean"] == pytest.approx(1.5) and repro["tuned_sp"]["agrees"] is False
    assert "reproduction" not in hp.phase_a_summary(runs_a, P, -20, "llama")


def reproduction(engine_test, sp_test):
    """#53's check at d512 with the given test losses (None: diverged), val losses at the registered optima."""
    runs = phase_a_runs()
    for arm, k, test in (("engine", -20, engine_test), ("sp", -18, sp_test)):
        for seed, value in zip(h.SEEDS, test):
            runs[(arm, 512, 2)][(k, seed)]["test"] = value
    return hp.phase_a_summary(runs, P, -20, "vit")["reproduction"]


@pytest.mark.parametrize("engine, sp, agrees", [
    ([1.70, 1.74, 1.72], [1.62, 1.64, 1.63], (True, True)),    # means 1.720 and 1.630
    ([1.60] * 3, [1.70] * 3, (False, False)),                   # ranges 0 against #53's 0.064 and 0.035
    ([1.657] * 3, [1.666] * 3, (True, True)),                   # 0.063 and 0.034 away: within #53's ranges
    ([1.655] * 3, [1.668] * 3, (False, False)),                 # 0.065 and 0.036 away
    ([1.72, None, 1.72], [1.63] * 3, (False, True))])          # a diverged seed never agrees
def test_the_53_agreement_rule_is_the_larger_range(engine, sp, agrees):
    repro = reproduction(engine, sp)
    assert (repro["engine_transfer"]["agrees"], repro["tuned_sp"]["agrees"]) == agrees


# ---------------------------------------------------------------- the schedule end to end on a synthetic landscape

ROLE_NAMES = list(VIT_ROLES)
MEMBERS = {role: [f"{role}.weight"] for role in ROLE_NAMES}
# in: the exponent is off (0.2 -> 1.4); hidden: a base constant (-0.9 both); write, out: one-signed shifts under T,
# so inconclusive; vector: diverges above its lr; other (the null role): consistent
BASE_OPTIMA = optima_table(**{"in": {128: 0.2, 512: 1.4}, "hidden": -0.9, "write": {128: 0.1, 512: 0.0},
                              "out": {128: 0.1, 512: 0.3}, "vector": 0.0, "other": 0.0})
BASE_K = -20


def fake_train(land, calls, code):
    def train(p, model, point, source, role_lr=None):
        octs = {r: None if m == 0 else math.log2(m) for r, m in (role_lr or {}).items()}
        val, test = land(point.width, octs, point.seed)
        calls.append((point.width, tuple(sorted(octs.items()))))
        return {"model": model, "arm": point.arm, "width": point.width, "depth": point.depth,
                "log2_lr": point.k * h.LOG2_STEP, "seed": point.seed, "steps": p.steps, "role_lr": role_lr or {},
                "val": None if val == INF else val, "test": None if test == INF else test,
                "diverged": val == INF, "clipped_fraction": None, "seconds": 0.0, "code": code}
    return train


def run_phase_b(out, base, monkeypatch, land, calls=None, members=MEMBERS, model="vit", source="cifar"):
    monkeypatch.setattr(h, "train", fake_train(land, [] if calls is None else calls, PHASE_B_CODE))
    monkeypatch.setattr(h, "write_engine_report", lambda *args: None)
    monkeypatch.setattr(hp, "role_members", lambda model, p: members)
    hp.execute_pergroup(InlinePool(), P, model, base, out, source)
    return hp.load_runs(out, model, BASE_K)


@pytest.fixture
def base(tmp_path):
    """Phase A on bowls whose engine proxy optimum is log2 lr -10, the grid point BASE_K."""
    write_phase_a(tmp_path / "a", "vit", P)
    return tmp_path / "a"


@pytest.fixture
def phase_b(tmp_path, base, monkeypatch):
    calls = []
    runs = run_phase_b(tmp_path / "b", base, monkeypatch, landscape(BASE_OPTIMA), calls)
    return runs, calls, tmp_path / "b"


@pytest.mark.corpus
def test_order_is_width_128_roles_then_512_roles_then_the_combined_points(phase_b):
    _, calls, _ = phase_b
    single = [len(octs) <= 1 for _, octs in calls]
    last_128_role = max(i for i, (w, octs) in enumerate(calls) if w == 128 and len(octs) <= 1)
    first_512 = min(i for i, (w, _) in enumerate(calls) if w == 512)
    last_role = max(i for i, s in enumerate(single) if s)
    first_combined = min(i for i, s in enumerate(single) if not s)
    assert last_128_role < first_512 and last_role < first_combined
    assert all(not s for s in single[first_combined:])


@pytest.mark.corpus
def test_run_files_hold_the_octaves_and_carry_no_j0_role_runs(phase_b):
    _, _, out = phase_b
    names = {f.name for f in (out / "runs").glob("*.json")}
    assert {"vit_w128_all_j0_s1.json", "vit_w128_in_j-2_s1.json", "vit_w128_combined_s1.json",
            "vit_w512_carried_s2.json"} <= names
    assert not any(n.startswith("vit_w128_carried") for n in names)                     # C_P(128) = C_T(128)
    assert not any("_j0_" in n and "_all_" not in n for n in names)
    record = json.loads((out / "runs" / "vit_w128_in_j-2_s1.json").read_text())
    assert (record["name"], record["j"], record["octaves"], record["role_lr"]) == ("in", -2, {"in": -2}, {"in": 0.25})
    assert record["log2_lr"] == BASE_K * h.LOG2_STEP and record["arm"] == "engine"


@pytest.mark.corpus
def test_combined_points_use_each_roles_own_optimum_and_carried_uses_the_proxy_widths(phase_b):
    runs, _, _ = phase_b
    c128, c512, p512 = (runs[(name, w, 2)][(0, 1)] for name, w in (("combined", 128), ("combined", 512),
                                                                  ("carried", 512)))
    for record, width in ((c128, 128), (c512, 512)):
        for role in ("in", "hidden", "write", "out", "other"):
            assert record["octaves"][role] == pytest.approx(BASE_OPTIMA[role][width]), (width, role)
        assert record["octaves"]["vector"] == 0.0                                       # undetermined: best grid j
        assert record["val"] == pytest.approx(1.0)                                      # the separable minimum
    assert p512["octaves"] == c128["octaves"]
    assert p512["val"] == pytest.approx(1.149)                                  # 1 + 0.1 * (1.2^2 + 0.1^2 + 0.2^2)
    assert all({s for (_, s) in runs[(name, w, 2)]} == {1, 2, 3} for name, w in
               (("combined", 128), ("combined", 512), ("carried", 512)))
    assert (hp.COMBINED, 512, 2) in runs and (hp.CARRIED, 128, 2) not in runs


@pytest.mark.corpus
def test_a_finished_phase_b_resumes_without_running_and_refuses_stale_combined_runs(phase_b, base, monkeypatch):
    runs, _, out = phase_b
    assert hp.missing_points(runs, ROLE_NAMES, P) == []
    calls = []
    again = run_phase_b(out, base, monkeypatch, landscape(BASE_OPTIMA), calls)
    assert calls == [] and again.keys() == runs.keys()
    path = out / "runs" / "vit_w512_carried_s1.json"
    record = json.loads(path.read_text())
    path.write_text(json.dumps({**record, "octaves": {**record["octaves"], "in": 5.0}}))
    with pytest.raises(ValueError, match="carried run d512 seed 1 used octaves"):
        run_phase_b(out, base, monkeypatch, landscape(BASE_OPTIMA))


@pytest.mark.corpus
def test_runs_at_another_base_lr_are_refused(phase_b):
    _, _, out = phase_b
    with pytest.raises(ValueError, match="not phase A's"):
        hp.load_runs(out, "vit", BASE_K + 1)


@pytest.mark.corpus
def test_phase_b_on_other_data_than_phase_a_is_refused_before_it_creates_anything(tmp_path, base):
    with pytest.raises(ValueError, match="different vit provenance"):
        hp.execute_pergroup(InlinePool(), P, "vit", base, tmp_path / "b", "elsewhere")
    assert not (tmp_path / "b").exists()


@pytest.mark.corpus
def test_analyze_refuses_a_phase_a_of_other_data(phase_b, tmp_path):
    write_phase_a(tmp_path / "other", "vit", P, "elsewhere")
    with pytest.raises(ValueError, match="different vit provenance"):
        hp.analyze(phase_b[2], tmp_path / "other")


def refuse_to_trace(*args):
    raise AssertionError("the model was traced")


@pytest.mark.corpus
def test_run_saves_the_role_members_and_analyze_reads_them_without_tracing(phase_b, base, monkeypatch):
    _, _, out = phase_b
    assert json.loads(hp.roles_path(out, "vit").read_text()) == MEMBERS
    monkeypatch.setattr(h, "engine", refuse_to_trace)
    monkeypatch.setattr(hp, "role_members", refuse_to_trace)
    s = hp.analyze(out, base)["vit"]
    assert s["complete"] and s["members"] == MEMBERS


@pytest.mark.corpus
def test_a_plain_run_on_a_finished_phase_b_only_writes_the_roles_file(phase_b, base, monkeypatch):
    _, _, out = phase_b
    hp.roles_path(out, "vit").unlink()
    before = {f.name: f.read_bytes() for f in (out / "runs").glob("*.json")}
    calls = []
    run_phase_b(out, base, monkeypatch, landscape(BASE_OPTIMA), calls)
    assert calls == [] and json.loads(hp.roles_path(out, "vit").read_text()) == MEMBERS
    assert {f.name: f.read_bytes() for f in (out / "runs").glob("*.json")} == before


@pytest.mark.corpus
def test_roles_that_derive_differently_than_the_saved_membership_are_refused_before_any_run(phase_b, base, monkeypatch):
    _, _, out = phase_b
    calls = []
    with pytest.raises(ValueError, match="holds other role members than the model derives now"):
        run_phase_b(out, base, monkeypatch, landscape(BASE_OPTIMA), calls, members={**MEMBERS, "in": ["embed.weight"]})
    assert calls == [] and json.loads(hp.roles_path(out, "vit").read_text()) == MEMBERS


@pytest.mark.corpus
def test_analyze_without_a_saved_membership_refuses(phase_b, base):
    _, _, out = phase_b
    hp.roles_path(out, "vit").unlink()
    with pytest.raises(ValueError, match="roles_vit.json is missing"):
        hp.analyze(out, base)


def analysis(runs, runs_a=None, members=MEMBERS):
    runs_a = runs_a or phase_a_runs()
    return hp.analyze_model(runs, runs_a, P, members, BASE_K, "vit")


@pytest.mark.corpus
def test_read_out_verdicts_shifts_and_gains_on_known_optima(phase_b):
    s = analysis(phase_b[0])
    assert s["complete"] and s["widths"] == [128, 512]
    verdicts = {role: r["verdict"] for role, r in s["roles"].items()}
    assert verdicts == {"in": "width exponent off", "hidden": "base constant off", "write": "inconclusive",
                        "out": "inconclusive", "vector": "undetermined", "other": "consistent with the engine"}
    r = s["roles"]
    assert r["in"]["fits"][0]["optimum"] == pytest.approx(0.2) and r["in"]["fits"][1]["optimum"] == pytest.approx(1.4)
    assert r["in"]["shift"] == pytest.approx(1.2) and r["in"]["seed_shifts"]["values"] == pytest.approx([1.2] * 3)
    assert r["hidden"]["shift"] == pytest.approx(0.0)
    assert r["vector"]["fits"][0]["why"] == "diverged neighbour" and r["vector"]["fits"][0]["direction"] == "up"
    assert r["vector"]["shift"] is None
    assert r["in"]["gains"][1]["mean"] == pytest.approx(0.18)
    assert [g["above_null"] for g in r["in"]["gains"]] == [False, True]     # at 128 its best is j 0: gain 0
    assert r["other"]["gains"][0].get("above_null") is None                              # the null role has no label
    assert r["write"]["gains"][0]["above_null"] is False     # its gain 0 is not above null's 0


@pytest.mark.corpus
def test_null_fired_suffixes_only_exponent_and_constant_verdicts(tmp_path, base, monkeypatch):
    optima = optima_table(**{**BASE_OPTIMA, "other": {128: 0.0, 512: 1.0}})   # null role "off"
    s = analysis(run_phase_b(tmp_path / "b", base, monkeypatch, landscape(optima)))
    verdicts = {role: r["verdict"] for role, r in s["roles"].items()}
    assert verdicts["other"] == "width exponent off (null fired)"
    assert verdicts["in"] == "width exponent off (null fired)"
    assert verdicts["hidden"] == "base constant off (null fired)"
    assert verdicts["write"] == "inconclusive" and verdicts["vector"] == "undetermined"


@pytest.mark.corpus
def test_a_model_without_a_null_role_labels_no_gain_and_fires_no_null(tmp_path, base, monkeypatch):
    members = {r: m for r, m in MEMBERS.items() if r != "other"}
    optima = optima_table(**{r: o for r, o in BASE_OPTIMA.items() if r != "other"})
    s = analysis(run_phase_b(tmp_path / "b", base, monkeypatch, landscape(optima), members=members), members=members)
    assert s["roles"]["in"]["verdict"] == "width exponent off"
    gains = [g for r in s["roles"].values() for g in r["gains"] if g is not None]
    assert gains and all("above_null" in g and g["above_null"] is None for g in gains)


@pytest.mark.corpus
def test_gap_accounting_rows_fractions_and_reading_on_known_losses(phase_b):
    s = analysis(phase_b[0])
    low, high = s["gap"]
    # test = val + 0.5, so the optimum's test loss and tuned SP's are 1.5; E and C_P add 0.1 * sum of squared octaves
    assert low["rows"]["E"]["mean"] == pytest.approx(1.587) and high["rows"]["E"]["mean"] == pytest.approx(1.786)
    assert low["rows"]["E"]["range"] == pytest.approx(0.0)
    assert high["rows"]["C_T"]["mean"] == pytest.approx(1.5) and high["rows"]["tuned SP"]["mean"] == pytest.approx(1.5)
    assert "C_P" not in low["rows"]
    assert high["rows"]["C_P"]["mean"] == pytest.approx(1.649)
    assert high["present"] is True and high["closes"] == {"E": False, "C_T": True, "C_P": False}
    assert high["fractions"]["C_T"]["mean"] == pytest.approx(1.0)
    assert high["fractions"]["C_P"]["mean"] == pytest.approx(0.137 / 0.286)
    assert high["fractions"]["C_T"]["per_seed"] == pytest.approx([1.0] * 3)
    assert high["reading"] == "per-role lr, width-dependent" and low["reading"] is None
    assert high["paired"]["E - tuned SP"]["diffs"] == pytest.approx([0.286] * 3)
    assert high["paired"]["E - tuned SP"]["positive"] == 3
    assert "C_P - E" in high["paired"] and "C_P - E" not in low["paired"]


@pytest.mark.corpus
def test_gap_not_reproduced_when_the_engine_at_1_already_closes(tmp_path, base, monkeypatch):
    optima = optima_table(**{r: 0.0 for r in ROLE_NAMES})
    s = analysis(run_phase_b(tmp_path / "b", base, monkeypatch, landscape(optima)))
    gap = s["gap"][1]
    assert gap["present"] is False and gap["reading"] == "gap not reproduced"
    assert gap["fractions"]["C_T"]["mean"] is None and gap["fractions"]["C_T"]["per_seed"] == [None] * 3


@pytest.mark.corpus
def test_test_loss_never_reaches_a_selection(tmp_path, base, monkeypatch):
    results = {}
    for shift in (0.0, 3.0, -2.0):                          # the test optimum 0, 3 or -2 octaves from the val optimum
        runs = run_phase_b(tmp_path / f"s{shift}", base, monkeypatch, landscape(BASE_OPTIMA, test_shift=shift))
        results[shift] = (runs, analysis(runs))
    ref_runs, ref = results[0.0]
    for shift in (3.0, -2.0):
        runs, s = results[shift]
        assert {k: sorted(v) for k, v in runs.items()} == {k: sorted(v) for k, v in ref_runs.items()}
        assert s["combined"] == ref["combined"]
        for role in ROLE_NAMES:
            assert s["roles"][role]["fits"] == ref["roles"][role]["fits"]
            assert s["roles"][role]["verdict"] == ref["roles"][role]["verdict"]
    assert len({round(results[x][1]["gap"][1]["rows"]["E"]["mean"], 6) for x in results}) == 3    # tests differ


@pytest.mark.corpus
def test_partial_runs_report_not_run_and_no_verdicts(phase_b):
    runs, _, _ = phase_b
    del runs[("in", 512, 2)][(-2, 1)]
    s = analysis(runs)
    assert s == {"complete": False, "missing": 1}
    assert "not run (at least 1 phase B points missing); no verdicts" in hp.format_analysis({"llama": s})


@pytest.mark.corpus
def test_the_report_prints_every_quoted_number_in_its_place(phase_b):
    text = hp.format_analysis(h.json_safe({"vit": analysis(phase_b[0])}))
    for line in (
            "#53 check, engine_transfer: 1.500 ± 0.000 vs 1.720 ± 0.064: differs",
            "#53 check, proxy optimum: grid -10.0 vs -10.0: agrees",
            "| in | 1 | 0.20 | 0.20 .. 0.20 | 1.40 | 1.40 .. 1.40 | 1.20 | 1.20, 1.20, 1.20 | width exponent off |",
            "| vector | 1 | (diverged neighbour, toward up; best 0) | 0.00 .. 0.00 | (diverged neighbour, toward up; "
            "best 0) | 0.00 .. 0.00 | n/a | 0.00, 0.00, 0.00 | undetermined |",
            "| in | 0.0000 (0.0000, 0.0000, 0.0000) not above null | 0.1800 (0.1800, 0.1800, 0.1800) above null |",
            "| other | 0.0000 (0.0000, 0.0000, 0.0000) | 0.0000 (0.0000, 0.0000, 0.0000) |",
            "Combined octaves: combined d128: in 0.20, hidden -0.90, write 0.10, out 0.10, vector 0.00, other 0.00; "
            "combined d512: in 1.40, hidden -0.90, write 0.00, out 0.30, vector 0.00, other 0.00; "
            "carried d512: in 0.20, hidden -0.90, write 0.10, out 0.10, vector 0.00, other 0.00",
            "| E | base | 3 | 1.7860 | 0.0000 |",
            "closes(X) (mean above tuned SP within the larger range): E False, C_T True, C_P False; gap present: True",
            "Fraction of the E - tuned SP gap closed by C_P: mean 0.479, per seed 0.479, 0.479, 0.479",
            "Paired, C_P - E: seed 1 -0.1370, seed 2 -0.1370, seed 3 -0.1370 (0 of 3 > 0)",
            "Reading: per-role lr, width-dependent"):
        assert any(line in shown for shown in text.splitlines()), line


# ---------------------------------------------------------------- post hoc read-outs (not registered)

def test_val_landscape_is_the_seed_mean_where_all_seeds_ran_and_seed_1_everywhere():
    runs = play(landscape(optima_table(**{"in": 0.3, "hidden": 0.0}), seed_shift=0.5), ["in", "hidden"])
    # seed s: in's optimum 0.3 + (s - 2) / 2, hidden's (hidden at 0) 0 + (s - 2) / 2, curvature 0.1
    rows = hp.val_landscape(hp.role_losses(runs, "in", COND[128]))
    assert [(r["j"], r["seeds"]) for r in rows] == [(-2, 1), (-1, 3), (0, 3), (1, 3), (2, 1)]
    assert [r["mean"] for r in rows][0] is None and rows[4]["mean"] is None
    assert [r["mean"] for r in rows[1:4]] == pytest.approx([1.2023333, 1.0423333, 1.0823333])
    assert [r["seed1"] for r in rows] == pytest.approx([1.349, 1.089, 1.029, 1.169, 1.509])


def test_a_diverged_seed_gives_a_non_finite_mean_that_is_json_safe():
    rows = hp.val_landscape({(0, 1): 1.0, (0, 2): 1.0, (0, 3): 1.0, (1, 1): 1.2, (1, 2): INF, (1, 3): 1.2})
    assert rows[1]["mean"] == INF and h.json_safe(rows)[1]["mean"] is None


def test_combined_minus_carried_is_paired_per_seed_with_its_mean_and_positive_count():
    c = hp.combined_minus_carried({"C_T": row([1.50, 1.60, 1.80]), "C_P": row([1.65, 1.55, 1.60])})
    assert c["seeds"] == [1, 2, 3] and c["diffs"] == pytest.approx([-0.15, 0.05, 0.20])
    assert c["positive"] == 2 and c["mean"] == pytest.approx(0.1 / 3)
    assert hp.combined_minus_carried({"C_T": row([1.5, INF, 1.5]), "C_P": row([1.6] * 3)}) is None
    assert hp.combined_minus_carried({"C_T": None, "C_P": row([1.6] * 3)}) is None


def noise_runs(a_val, b_val, a_test=(2.0, 2.1, 2.2), b_test=(2.0, 2.1, 2.2), cond=COND[128]):
    def run(val, test):
        return {"val": val, "test": test}
    runs_a = {("engine", *cond): {(BASE_K, s): run(v, t) for s, v, t in zip(h.SEEDS, a_val, a_test)}}
    runs_a[("engine", *cond)][(BASE_K - 1, 1)] = run(9.0, 9.0)                 # another grid point never enters
    return {(hp.ALL, *cond): {(0, s): run(v, t) for s, v, t in zip(h.SEEDS, b_val, b_test)}}, runs_a


def test_noise_floor_is_the_absolute_difference_per_seed_and_its_maximum():
    runs, runs_a = noise_runs((1.00, 1.10, 1.20), (1.05, 1.04, 1.30), b_test=(2.5, 2.1, 2.0))
    f = hp.noise_floor(runs, runs_a, COND[128], BASE_K)
    assert f["val"]["per_seed"] == pytest.approx([0.05, 0.06, 0.10]) and f["val"]["max"] == pytest.approx(0.10)
    assert f["test"]["per_seed"] == pytest.approx([0.5, 0.0, 0.2]) and f["test"]["max"] == pytest.approx(0.5)


def test_noise_floor_is_n_a_for_a_missing_or_diverged_run():
    runs, runs_a = noise_runs((1.0, 1.1, 1.2), (1.1, 1.1, 1.1), b_test=(2.0, None, 2.5))
    del runs[(hp.ALL, *COND[128])][(0, 3)]
    f = hp.noise_floor(runs, runs_a, COND[128], BASE_K)
    assert f["val"]["per_seed"] == pytest.approx([0.1, 0.0, None]) and f["val"]["max"] is None
    assert f["test"]["per_seed"] == [0.0, None, None] and f["test"]["max"] is None
    assert hp.noise_floor({}, runs_a, COND[128], BASE_K)["val"] == {"per_seed": [None] * 3, "max": None}


@pytest.mark.corpus
def test_post_hoc_section_on_the_known_landscape_and_its_printed_lines(phase_b):
    runs_a = phase_a_runs()
    del runs_a[("engine", 512, 2)][(BASE_K, 3)]                          # one phase A run missing at d512
    s = h.json_safe({"vit": analysis(phase_b[0], runs_a)})["vit"]
    ph = s["post_hoc"]
    assert list(ph["val_landscape"]) == ROLE_NAMES and set(ph["val_landscape"]["in"]) == {"d128", "d512"}
    in512 = {r["j"]: r for r in ph["val_landscape"]["in"]["d512"]}
    # j = 1: 0.1 * (0.4^2 + 0.9^2 + 0.3^2) over in, hidden, out at their d512 optima 1.4, -0.9, 0.3
    assert in512[1]["mean"] == pytest.approx(1.106)
    assert in512[-2]["mean"] is None and in512[-2]["seed1"] == pytest.approx(2.246)
    assert list(ph["combined_minus_carried"]) == ["d512"]               # C_P exists only at the target
    assert ph["combined_minus_carried"]["d512"]["diffs"] == pytest.approx([-0.149] * 3)
    assert ph["combined_minus_carried"]["d512"]["mean"] == pytest.approx(-0.149)
    # E at j 0 is 1 + 0.1 * (sum of squared optima): 0.087 at d128, 0.286 at d512; phase A's bowl is 1 at its optimum
    assert ph["noise_floor"]["d128"]["val"]["per_seed"] == pytest.approx([0.087] * 3)
    assert ph["noise_floor"]["d128"]["test"]["max"] == pytest.approx(0.087)
    assert ph["noise_floor"]["d512"]["val"] == {"per_seed": pytest.approx([0.286, 0.286, None]), "max": None}
    text = hp.format_analysis({"vit": s})
    assert text.count("#### Post hoc (not registered; added after the results were seen)") == 1
    assert text.index("Reading: per-role lr, width-dependent") < text.index("#### Post hoc")
    for line in ("| in | d512 | -2 | 1 | n/a | 2.2460 |", "| in | d512 | 1 | 3 | 1.1060 | 1.1060 |",
                 "Paired, C_T - C_P at d512 (test loss): seed 1 -0.1490, seed 2 -0.1490, seed 3 -0.1490 "
                 "(0 of 3 > 0), mean -0.1490",
                 "d128: |val diff| per seed 0.0870, 0.0870, 0.0870; max 0.0870; |test diff| per seed "
                 "0.0870, 0.0870, 0.0870; max 0.0870",
                 "d512: |val diff| per seed 0.2860, 0.2860, n/a; max n/a; |test diff| per seed "
                 "0.2860, 0.2860, n/a; max n/a"):
        assert line in text.splitlines(), line
    assert "trace-dependent init std, docs/todo.md item 10.7" in text


@pytest.mark.corpus
def test_a_non_finite_c_p_mean_prints_n_a_in_the_post_hoc_section(phase_b):
    runs = phase_b[0]
    runs[(hp.CARRIED, 512, 2)][(0, 2)]["test"] = None
    s = h.json_safe({"vit": analysis(runs)})["vit"]
    assert s["post_hoc"]["combined_minus_carried"] == {"d512": None}
    assert "Paired, C_T - C_P at d512 (test loss): n/a" in hp.format_analysis({"vit": s}).splitlines()


@pytest.mark.corpus
def test_a_diverged_combined_seed_prints_n_a_and_never_closes(phase_b):
    runs = phase_b[0]
    runs[(hp.COMBINED, 512, 2)][(0, 2)]["test"] = None
    s = h.json_safe({"vit": analysis(runs)})
    gap = s["vit"]["gap"][1]
    assert gap["closes"]["C_T"] is False and gap["fractions"]["C_T"] is None
    assert gap["paired"]["C_T - tuned SP"] is None and gap["paired"]["C_T - E"] is None
    text = hp.format_analysis(s).split("Gap accounting at d512")[1].split("#### Post hoc")[0]
    assert "| C_T | base × role optima | 3 | n/a | n/a |" in text
    assert "Fraction of the E - tuned SP gap closed by C_T: not available" in text
    assert "Paired, C_T" not in text and "Paired, C_P - E: seed 1 -0.1370" in text


# ---------------------------------------------------------------- follow-up: the extended search

def table(points):
    """(j, seed) -> loss from {j: one loss for every seed, three losses, or {seed: loss} for the seeds that ran}."""
    val = {}
    for j, v in points.items():
        by_seed = v if isinstance(v, dict) else dict(zip(h.SEEDS, v if isinstance(v, list) else [v] * 3))
        val |= {(j, s): x for s, x in by_seed.items()}
    return val


def target(role="write", width=128, floor=0.25, reading=hp.FROZEN_WRITE, first=(), frozen=True):
    return hp.Target("vit", role, width, floor, reading, first, frozen)


def needs(val, t=None):
    return hp.search_points(val, t or target())


def test_the_registered_targets_and_floors_are_the_preregistrations():
    assert hp.TARGETS == (hp.Target("vit", "write", 128, 0.0047, hp.FROZEN_WRITE, frozen=True),
                          hp.Target("vit", "write", 512, 0.0084, hp.FROZEN_WRITE, frozen=True),
                          hp.Target("llama", "vector", 512, 0.0047, hp.VECTOR_UP),
                          hp.Target("llama", "vector", 128, 0.0070, hp.VECTOR_HIGH, (3, 4, 5, 6, 7)))
    assert hp.BOUND == 13


def test_j_is_the_j_with_every_seed_or_a_diverged_seed_and_a_mean_with_a_diverged_seed_is_infinite():
    val = table({-2: {1: 1.5}, 0: 1.0, 1: [1.25, 1.5, 1.75], 2: {2: INF}, 3: {1: 1.0, 3: INF}, 4: {1: 1.0, 2: 1.0}})
    assert hp.searched(val) == {0: 1.0, 1: 1.5, 2: INF, 3: INF}                 # -2 and 4 lack a seed and none diverged


def test_the_missing_seeds_run_at_whichever_neighbours_of_the_best_are_outside_j():
    val = table({-7: 1.25, -6: 1.5, -5: 1.75, 0: 2.0})                           # b = -7: only -8 is outside J
    assert needs(val) == [(-8, 1), (-8, 2), (-8, 3)]
    val = table({-7: 1.75, -6: 1.5, -5: 1.25, 0: 2.0, -4: {1: 1.5}, -1: {1: 1.75}})   # a gap in J; -4 has seed 1 only
    assert needs(val) == [(-4, 2), (-4, 3)]
    val = table({-7: 1.75, -6: 1.5, -5: 1.25, -4: 1.5, -3: 1.75, 0: 2.0})                # no neighbour outside J left
    assert needs(val) == []
    val = table({-3: 1.25, 0: 2.0, 5: 1.5})                                              # both neighbours outside J
    assert needs(val) == [(-4, 1), (-4, 2), (-4, 3), (-2, 1), (-2, 2), (-2, 3)]


def test_a_best_at_the_wrong_edge_of_j_is_completed_on_the_open_side_and_then_determined():
    val = table({-7: 1.75, -6: 1.5, -5: 1.25, 0: 2.0})            # the search aims down but the best is J's upper end
    assert needs(val) == [(-4, s) for s in h.SEEDS]
    fit = hp.extended_fit(val)
    assert (fit.best, fit.points, fit.optimum, fit.why) == (-5, [-6, -5], None, "edge")
    assert hp.direction(fit, val) == "up"
    val |= table({-4: 1.5})
    fit = hp.extended_fit(val)
    assert needs(val) == [] and (fit.best, fit.points, fit.optimum, fit.why) == (-5, [-6, -5, -4], -5.0, None)
    assert fit.seed_optima == [-5.0] * 3


def test_the_search_stops_at_13_octaves_and_the_best_there_stays_an_edge():
    val = table({-12: 1.25, -11: 1.5, 0: 2.0})
    assert needs(val) == [(-13, s) for s in h.SEEDS]                             # -13 runs, -14 never does
    val |= table({-13: 1.0})
    fit = hp.extended_fit(val)
    assert needs(val) == [] and (fit.best, fit.points, fit.optimum, fit.why) == (-13, [-13, -12], None, "edge")
    assert hp.direction(fit, val) == "down"
    up = table({12: 1.5, 13: 1.0, 0: 2.0})
    fit = hp.extended_fit(up)
    assert needs(up) == [] and (fit.best, fit.why, hp.direction(fit, up)) == (13, "edge", "up")


def test_a_diverged_point_is_in_j_closes_its_side_and_is_never_the_best():
    val = table({-7: 1.25, -6: 1.5, 0: 2.0, -8: {1: INF}})                       # one seed diverged: -8 is in J
    fit = hp.extended_fit(val)
    assert needs(val) == [] and (fit.best, fit.points, fit.optimum, fit.why) == (-7, [-8, -7, -6], None,
                                                                                  "diverged neighbour")
    assert hp.direction(fit, val) == "down"
    assert fit.seed_optima == [-7.0, None, None]                                 # seeds 2 and 3 never ran -8
    val = table({-7: 1.25, -6: 1.5, 0: 2.0, -8: {1: INF}, -5: [1.75, INF, 1.75]})
    assert hp.extended_fit(val).best == -7 and needs(val) == []
    all_inf = table({0: INF, 1: [INF, INF, 1.0]})
    assert needs(all_inf) == [] and hp.extended_fit(all_inf).why == "no finite loss"


def test_the_first_j_of_a_target_run_at_every_seed_before_the_fill_rule():
    t = target("vector", 128, reading=hp.VECTOR_HIGH, first=(3, 4, 5, 6, 7), frozen=False)
    val = table({-1: 1.25, 0: 1.0, 1: 1.25, 2: 1.5})                             # best 0, neighbours in J
    assert needs(val, t) == [(j, s) for j in (3, 4, 5, 6, 7) for s in h.SEEDS]
    val |= table({3: {1: 1.5}, 4: 1.5, 5: 1.5, 6: 1.5, 7: 1.5})
    assert needs(val, t) == [(3, 2), (3, 3)]
    val |= table({3: 1.5})
    assert needs(val, t) == []                                                   # b = 0 again: nothing outside J


def test_the_fit_is_the_parabola_through_the_best_and_its_neighbours_per_seed_too():
    val = table({-10: [1.25, 1.5, 1.25], -9: 1.0, -8: [1.5, 1.25, 1.25], 0: 2.0})
    fit = hp.extended_fit(val)
    assert fit.best == -9 and fit.points == [-10, -9, -8] and fit.why is None and fit.optimum == pytest.approx(-9.0)
    assert fit.seed_optima == pytest.approx([-9 - 1 / 6, -9 + 1 / 6, -9.0])      # (y0 - y2) / (2 curvature) = -+1/6


def test_flat_when_both_neighbours_are_within_the_floor_of_a_determined_optimum():
    val = table({-1: 1.125, 0: 1.0, 1: 1.25})
    fit = hp.extended_fit(val)
    assert hp.is_flat(val, fit, 0.25) is True                                    # 0.125 and 0.25: both <= floor
    assert hp.is_flat(val, fit, 0.125) is False
    edge = table({0: 1.0, 1: 1.0625})
    assert hp.is_flat(edge, hp.extended_fit(edge), 0.25) is False        # undetermined: no location to call flat
    diverged = table({-1: 1.0625, 0: 1.0, 1: INF})
    assert hp.is_flat(diverged, hp.extended_fit(diverged), 0.25) is False


# ---- readings

def reading_of(t, val, frozen=None):
    fit = hp.extended_fit(val)
    return hp.target_reading(t, fit, val, hp.gain(val, fit), frozen and hp.frozen_delta(val, frozen))


LOW_EDGE = table({**{j: 1.0 + (j + 13) / 16 for j in range(-13, -6)}, 0: 2.0})     # V(-13) = 1.0 is the best


def frozen_at(*losses):
    return {(0, s): x for s, x in zip(h.SEEDS, losses)}


@pytest.mark.parametrize("frozen, delta, reading", [
    ((1.5, 1.5, 1.5), 0.5, "optimum below 2^-13, above 0"),
    ((1.25, 1.25, 1.25), 0.25, "not distinguishable from frozen at this horizon"),        # Δ = F is not > F
    ((1.75, 1.75, 0.75), 5 / 12, "not distinguishable from frozen at this horizon"),      # a seed's Δ_s < 0
    ((1.5, 1.5, 1.0), 1 / 3, "not distinguishable from frozen at this horizon"),         # a seed's Δ_s = 0
    ((0.5, 0.5, 0.5), -0.5, "frozen best at this horizon"),
    ((0.75, 0.75, 0.75), -0.25, "not distinguishable from frozen at this horizon"),       # Δ = -F is not < -F
    ((0.0, 0.5, 1.25), -5 / 12, "not distinguishable from frozen at this horizon"),       # a seed's Δ_s > 0
])
def test_the_frozen_readings_at_a_low_edge(frozen, delta, reading):
    d = hp.frozen_delta(LOW_EDGE, frozen_at(*frozen))
    assert d["min_j"] == -13 and d["mean"] == pytest.approx(delta)
    assert d["per_seed"] == pytest.approx([x - 1.0 for x in frozen])
    assert reading_of(target(), LOW_EDGE, frozen_at(*frozen)) == reading


def test_a_frozen_delta_off_the_low_edge_is_only_reported():
    interior = table({-10: 1.25, -9: 1.0, -8: 1.25, 0: 2.0})
    d = hp.frozen_delta(interior, frozen_at(1.5, 1.5, 1.5))
    assert (d["min_j"], d["mean"], d["frozen"]) == (-10, 0.25, 1.5)
    assert reading_of(target(), interior, frozen_at(1.5, 1.5, 1.5)) is None             # o is determined
    upper = table({13: 1.0, 12: 1.25, 0: 2.0})                                            # an edge toward up
    assert reading_of(target(), upper, frozen_at(1.5, 1.5, 1.5)) is None


def test_a_frozen_delta_at_a_partly_run_diverged_min_j_is_infinite():
    partial = table({-9: 1.25, -8: 1.0, -7: 1.25, 0: 2.0}) | {(-10, 1): math.inf}    # -10: seed 1 diverged only
    d = hp.frozen_delta(partial, frozen_at(1.5, 1.5, 1.5))
    assert d["min_j"] == -10 and d["mean"] == math.inf and d["per_seed"] == [math.inf] * 3


def test_a_non_finite_delta_is_no_reading_where_a_finite_one_reads_optimum_below():
    assert reading_of(target(), LOW_EDGE, frozen_at(1.5, 1.5, 1.5)) == "optimum below 2^-13, above 0"
    for frozen in ((1.5, INF, 1.5), (INF, INF, INF)):
        assert hp.frozen_delta(LOW_EDGE, frozen_at(*frozen))["mean"] == INF
        assert reading_of(target(), LOW_EDGE, frozen_at(*frozen)) is None
    diverged_low = table({-13: [1.0, INF, 1.0], -12: 1.5, 0: 2.0})
    assert hp.frozen_delta(diverged_low, frozen_at(1.5, 1.5, 1.5))["per_seed"] == [INF] * 3


def vector(width, floor=0.25):
    return target("vector", width, floor, hp.VECTOR_UP if width == 512 else hp.VECTOR_HIGH, frozen=False)


def test_the_llama_vector_readings_at_d512():
    edge = table({**{j: 1.0 + (13 - j) / 16 for j in range(8, 14)}, 0: 2.0})
    assert reading_of(vector(512), edge) == "no optimum up to 2^13"
    diverged = table({5: 1.5, 6: 1.25, 7: 1.0, 8: {2: INF}, 0: 2.0})
    assert reading_of(vector(512), diverged) == "best at 2^7, the next octave diverges"
    down = table({-8: {1: INF}, -7: 1.0, -6: 1.25, 0: 2.0})                              # diverges on the other side
    assert reading_of(vector(512), down) is None
    both = table({6: {1: INF}, 7: 1.0, 8: {1: INF}, 0: 2.0})
    assert reading_of(vector(512), both) is None
    interior = table({6: 1.25, 7: 1.0, 8: 1.25, 0: 2.0})
    assert reading_of(vector(512), interior) is None
    assert reading_of(vector(512), table({-13: 1.0, -12: 1.25, 0: 2.0})) is None          # an edge, but not at 13


@pytest.mark.parametrize("points, reading", [
    ({0: 2.0, 3: 1.5, 4: 1.0, 5: 1.5}, "improves at high multipliers"),                       # b = 4, g = 1 > F
    ({0: 2.0, 2: 1.25, 3: 1.0, 4: 1.5}, "improves at high multipliers"),                      # b = 3 counts
    ({0: 2.0, 1: 1.5, 2: 1.0, 3: 1.5}, "no improvement at high multipliers"),                 # b = 2 < 3
    ({0: 1.25, 3: 1.5, 4: 1.0, 5: 1.5}, "no improvement at high multipliers"),                # g = F is not > F
    ({0: [2.0, 2.0, 1.0], 3: 1.5, 4: 1.0, 5: 1.5}, "no improvement at high multipliers"),     # a seed's g_s = 0
    ({0: [2.0, 2.0, 0.5], 3: 1.5, 4: 1.0, 5: 1.5}, "no improvement at high multipliers"),     # a seed's g_s < 0
    ({0: INF, 3: INF}, "no improvement at high multipliers"),                                 # nothing finite
])
def test_the_llama_vector_reading_at_d128(points, reading):
    assert reading_of(vector(128), table(points)) == reading


# ---- the whole model's read-out on landscapes played in memory

WRITE_MEMBERS = {role: MEMBERS[role] for role in ("write", "other")}
VECTOR_MEMBERS = {"vector": MEMBERS["vector"]}


def play_followup(land, roles, model, p=P):
    """Phase B's role schedules, then the follow-up's schedule, against one landscape; both run tables."""
    runs_b = play(land, roles, 128) | play(land, roles, 512)
    runs_f = {}
    while points := hp.followup_points(runs_b, runs_f, p, model):
        for pt in points:
            runs_f.setdefault((pt.arm, pt.width, pt.depth), {})[(pt.k, pt.seed)] = record_of(
                *land(pt.width, hp.octaves(pt), pt.seed))
    return runs_b, runs_f


def write_land(write, other=0.0, excess=0.5):
    return landscape(optima_table(write=write, other={128: 0.0, 512: other}), frozen={128: excess, 512: excess})


def test_the_first_points_follow_the_table_order_with_the_frozen_runs_last():
    land = write_land({128: -8.6, 512: -9.4})
    runs_b = play(land, ["write", "other"], 128) | play(land, ["write", "other"], 512)
    frozen = (("write", None),)
    assert hp.followup_points(runs_b, {}, P, "vit") == (
        [hp.RolePoint("write", w, 2, -8, s) for w in (128, 512) for s in h.SEEDS]
        + [hp.RolePoint(hp.FROZEN, w, 2, 0, s, frozen) for w in (128, 512) for s in h.SEEDS])


def test_vit_write_determined_at_both_widths_gets_a_shift_a_verdict_and_the_frozen_delta_only_reported():
    runs_b, runs_f = play_followup(write_land({128: -8.6, 512: -9.4}), ["write", "other"], "vit")
    s = hp.followup_model(runs_b, runs_f, P, WRITE_MEMBERS, "vit")
    r = s["roles"]["write"]
    assert s["complete"] and s["widths"] == [128, 512] and r["verdict"] == "width exponent off"
    assert [f["optimum"] for f in r["fits"]] == pytest.approx([-8.6, -9.4])
    assert r["shift"] == pytest.approx(-0.8) and r["seed_shifts"]["values"] == pytest.approx([-0.8] * 3)
    near, far = r["targets"]
    assert (near["best"], far["best"]) == (-9, -9) and not near["flat"] and not far["flat"]
    assert [v["j"] for v in far["searched"]] == [-10, -9, -8, -7, -6, -5, -4, -3, 0]
    assert far["searched"][0]["mean"] == pytest.approx(1.036)
    assert near["gain"]["mean"] == pytest.approx(7.38) and far["gain"]["mean"] == pytest.approx(8.82)
    assert near["frozen"]["mean"] == pytest.approx(0.304) and far["frozen"]["mean"] == pytest.approx(0.464)
    assert near["reading"] is None and far["reading"] is None                     # o is determined: Δ only reported
    assert sum(len(v) for k, v in runs_f.items() if k[0] == "write") == 18        # -8, -9, -10 at each width


def test_the_verdict_carries_null_fired_when_phase_bs_null_role_fired():
    runs_b, runs_f = play_followup(write_land({128: -8.6, 512: -9.4}, other=1.0), ["write", "other"], "vit")
    s = hp.followup_model(runs_b, runs_f, P, WRITE_MEMBERS, "vit")
    assert s["null_fired"] is True and s["roles"]["write"]["verdict"] == "width exponent off (null fired)"
    no_null = hp.followup_model(runs_b, runs_f, P, {"write": WRITE_MEMBERS["write"]}, "vit")
    assert no_null["null_fired"] is False and no_null["roles"]["write"]["verdict"] == "width exponent off"


@pytest.mark.parametrize("excess, delta, reading", [
    (0.9, 0.5, "optimum below 2^-13, above 0"),
    (-0.1, -0.5, "frozen best at this horizon"),
    (0.405, 0.005, "not distinguishable from frozen at this horizon")])         # 0.005 is under the floor 0.0084
def test_vit_write_at_the_low_edge_reads_the_frozen_point(excess, delta, reading):
    runs_b, runs_f = play_followup(write_land({128: -8.6, 512: -15.0}, excess=excess), ["write", "other"], "vit")
    r = hp.followup_model(runs_b, runs_f, P, WRITE_MEMBERS, "vit")["roles"]["write"]
    near, far = r["targets"]
    assert r["verdict"] == "undetermined" and r["shift"] is None
    assert far["fit"]["why"] == "edge" and far["fit"]["direction"] == "down" and far["best"] == -13
    assert far["searched"][0] == {"j": -13, "mean": pytest.approx(1.4)}          # 1 + 0.1 * 2^2
    assert far["frozen"]["mean"] == pytest.approx(delta) and far["reading"] == reading
    assert near["fit"]["optimum"] == pytest.approx(-8.6) and near["reading"] is None
    assert sum(len(v) for k, v in runs_f.items() if k[0] == "write") == 27      # -8..-10 at d128, -8..-13 at d512


def test_a_wide_floor_labels_a_determined_target_flat_and_the_report_prints_the_follow_up_section(monkeypatch):
    runs_b, runs_f = play_followup(write_land({128: -8.6, 512: -15.0}, excess=0.9), ["write", "other"], "vit")
    monkeypatch.setattr(hp, "TARGETS", tuple(t._replace(floor=0.45) for t in hp.TARGETS))
    s = hp.followup_model(runs_b, runs_f, P, WRITE_MEMBERS, "vit")
    assert [t["flat"] for t in s["roles"]["write"]["targets"]] == [True, False]       # d512 is an undetermined edge
    text = hp.format_followup(h.json_safe({"vit": {**s, "interaction": None},
                                            "llama": {"complete": False, "missing": 4, "interaction": None}}))
    assert text.count("### vit: Follow-up (post hoc to phase B)\n") == 1
    assert ("null role fired in phase B: False. Floor F (phase B's max |val diff|): write d128 0.45, write d512 0.45"
            in text)
    lines = text.splitlines()
    for line in (
            "| write | 1 | -8.60 | -8.60 .. -8.60 | (edge, toward down; best -13) | n/a | n/a | n/a, n/a, n/a "
            "| undetermined |",
            "| write | 128 | -9 | flat | n/a |",
            "| write | 512 | -13 |  | optimum below 2^-13, above 0 |",
            "| write | 128 | -10 | 1.1960 |", "| write | 512 | -13 | 1.4000 |",
            "| write | 128 | 1.9000 | -10 | 0.7040 (0.7040, 0.7040, 0.7040) |",
            "| write | 512 | 1.9000 | -13 | 0.5000 (0.5000, 0.5000, 0.5000) |",
            "### llama: Follow-up (post hoc to phase B): not run (at least 4 points missing); no verdicts"):
        assert line in lines, line


def vector_land(vector, limit=INF):
    return landscape(optima_table(vector=vector), vector_limit=limit)


LLAMA_OPTIMA = {128: 0.2, 512: 20.0}


def test_llama_vector_with_no_optimum_stops_at_13_and_reads_no_optimum_up_to_2_13():
    runs_b, runs_f = play_followup(vector_land(LLAMA_OPTIMA), ["vector"], "llama")
    r = hp.followup_model(runs_b, runs_f, P, VECTOR_MEMBERS, "llama")["roles"]["vector"]
    near, far = r["targets"]
    assert r["verdict"] == "undetermined"
    assert far["best"] == 13 and far["fit"]["why"] == "edge" and far["reading"] == "no optimum up to 2^13"
    assert sorted({j for j, _ in runs_f[("vector", 512, 2)]}) == [8, 9, 10, 11, 12, 13]
    assert near["fit"]["optimum"] == pytest.approx(0.2) and near["best"] == 0 and near["gain"]["mean"] == 0.0
    assert near["reading"] == "no improvement at high multipliers"
    assert sorted({j for j, _ in runs_f[("vector", 128, 2)]}) == [3, 4, 5, 6, 7]
    assert sum(len(v) for v in runs_f.values()) == 33 and not any(k[0] == hp.FROZEN for k in runs_f)


def test_llama_vector_whose_next_octave_diverges_reads_best_at_2_b():
    runs_b, runs_f = play_followup(vector_land(LLAMA_OPTIMA, limit=8), ["vector"], "llama")
    far = hp.followup_model(runs_b, runs_f, P, VECTOR_MEMBERS, "llama")["roles"]["vector"]["targets"][1]
    assert far["fit"]["why"] == "diverged neighbour" and far["fit"]["direction"] == "up" and far["best"] == 7
    assert far["reading"] == "best at 2^7, the next octave diverges"
    assert sorted(runs_f[("vector", 512, 2)]) == [(8, 1), (8, 2), (8, 3)]                # one octave, all seeds


# ---- on disk: the runs, phase B untouched, refusals

@pytest.fixture
def write_world(tmp_path, base, monkeypatch):
    """Phase B on disk (roles write and other) on a landscape whose write optima, -8.6 and -9.4, are below its edge."""
    land = write_land({128: -8.6, 512: -9.4})
    run_phase_b(tmp_path / "b", base, monkeypatch, land, members=WRITE_MEMBERS)
    return land, tmp_path / "b"


def follow_up(out, phase_b, base, monkeypatch, land, calls=None, members=WRITE_MEMBERS, model="vit", source="cifar"):
    monkeypatch.setattr(h, "train", fake_train(land, [] if calls is None else calls, FOLLOWUP_CODE))
    monkeypatch.setattr(hp, "role_members", lambda model, p: members)
    hp.execute_followup(InlinePool(), P, model, base, phase_b, out, source)


def snapshot(directory):
    return {str(f.relative_to(directory)): (f.read_bytes(), f.stat().st_mtime_ns)
            for f in sorted(directory.rglob("*")) if f.is_file()}


@pytest.mark.corpus
def test_the_follow_up_runs_into_its_own_directory_resumes_and_analyze_prints_the_read_out_from_the_run_files(
        write_world, base, tmp_path, monkeypatch):
    land, phase_b = write_world
    before, out, calls = snapshot(phase_b), tmp_path / "f", []
    follow_up(out, phase_b, base, monkeypatch, land, calls)
    assert snapshot(phase_b) == before
    names = {f.name for f in (out / "runs").glob("*.json")}
    assert len(names) == 24 == len(calls)                               # 2 x (-8, -9, -10) x 3 seeds, 2 x 3 frozen
    assert {"vit_w128_write_j-10_s1.json", "vit_w512_write_j-8_s3.json", "vit_w128_frozen_s1.json",
            "vit_w512_frozen_s3.json"} <= names
    assert calls.count((128, (("write", None),))) == 3 and calls.count((512, (("write", None),))) == 3
    frozen = json.loads((out / "runs" / "vit_w512_frozen_s2.json").read_text())
    assert (frozen["name"], frozen["octaves"], frozen["role_lr"], frozen["log2_lr"]) == (
        "frozen", {"write": None}, {"write": 0.0}, BASE_K * h.LOG2_STEP)
    searched = json.loads((out / "runs" / "vit_w128_write_j-10_s2.json").read_text())
    assert (searched["name"], searched["j"], searched["role_lr"]) == ("write", -10, {"write": 2.0 ** -10})
    after, again = snapshot(out), []
    follow_up(out, phase_b, base, monkeypatch, land, again)
    assert again == [] and snapshot(out) == after and snapshot(phase_b) == before
    monkeypatch.setattr(h, "engine", refuse_to_trace)
    monkeypatch.setattr(hp, "role_members", refuse_to_trace)
    summary = hp.analyze_followup(out, phase_b, base)
    assert snapshot(phase_b) == before and json.loads((out / "summary.json").read_text()) == summary
    r = summary["vit"]["roles"]["write"]
    assert r["verdict"] == "width exponent off" and r["shift"] == pytest.approx(-0.8)
    assert [t["frozen"]["mean"] for t in r["targets"]] == pytest.approx([0.304, 0.464])
    lines = hp.format_followup(summary).splitlines()
    for line in (
            "Run records' code: phase B at bbbbbbbbb; follow-up at fffffffff+dirty",
            "| write | 1 | -8.60 | -8.60 .. -8.60 | -9.40 | -9.40 .. -9.40 | -0.80 | -0.80, -0.80, -0.80 "
            "| width exponent off |",
            "| write | 7.3800 (7.3800, 7.3800, 7.3800) | 8.8200 (8.8200, 8.8200, 8.8200) |",
            "| write | 128 | 1.5000 | -10 | 0.3040 (0.3040, 0.3040, 0.3040) |",
            "| write | 512 | 1.5000 | -10 | 0.4640 (0.4640, 0.4640, 0.4640) |"):
        assert line in lines, line


def test_commits_lists_each_distinct_short_commit_with_its_dirty_flag():
    runs = {("a", 1, 2): {(0, 1): {"code": PHASE_B_CODE}, (0, 2): {"code": FOLLOWUP_CODE}},
            ("b", 1, 2): {(0, 1): {"code": {"commit": "a" * 40, "dirty": False}}, (0, 2): {"code": PHASE_B_CODE}}}
    assert hp.commits(runs) == "aaaaaaaaa, bbbbbbbbb, fffffffff+dirty"


@pytest.mark.corpus
def test_an_unfinished_follow_up_reports_not_run_and_no_verdicts(write_world, base, tmp_path, monkeypatch):
    land, phase_b = write_world
    out = tmp_path / "f"
    follow_up(out, phase_b, base, monkeypatch, land)
    (out / "runs" / "vit_w512_frozen_s3.json").unlink()
    summary = hp.analyze_followup(out, phase_b, base)
    assert summary == {"vit": {"complete": False, "missing": 1, "interaction": None}}
    assert hp.format_followup(summary) == (
        "\n### vit: Follow-up (post hoc to phase B): not run (at least 1 points missing); no verdicts")


def edit(path, change):
    path.write_text(json.dumps(change(json.loads(path.read_text()))))


def other_data_in_phase_a(tmp_path, base, phase_b):
    write_phase_a(tmp_path / "a2", "vit", P, "elsewhere")
    return tmp_path / "a2", phase_b, WRITE_MEMBERS


def other_data_in_phase_b(tmp_path, base, phase_b):
    edit(phase_b / "provenance.json", lambda x: {**x, "vit": {**x["vit"], "data": "elsewhere"}})
    return base, phase_b, WRITE_MEMBERS


def other_protocol_in_phase_b(tmp_path, base, phase_b):
    edit(phase_b / "protocol.json", lambda x: {**x, "steps": 5})
    return base, phase_b, WRITE_MEMBERS


def unfinished_phase_b(tmp_path, base, phase_b):
    (phase_b / "runs" / "vit_w512_write_j-3_s1.json").unlink()
    return base, phase_b, WRITE_MEMBERS


def other_base_lr_in_phase_b(tmp_path, base, phase_b):
    edit(phase_b / "runs" / "vit_w512_write_j-3_s1.json", lambda x: {**x, "log2_lr": -9.5})
    return base, phase_b, WRITE_MEMBERS


def other_roles_than_phase_b_used(tmp_path, base, phase_b):
    return base, phase_b, {**WRITE_MEMBERS, "write": ["other.weight"]}


def phase_b_without_roles(tmp_path, base, phase_b):
    hp.roles_path(phase_b, "vit").unlink()
    return base, phase_b, WRITE_MEMBERS


@pytest.mark.corpus
@pytest.mark.parametrize("broken, message", [
    (other_data_in_phase_a, "\\(phase A\\) and this run ran on different vit provenance"),
    (other_data_in_phase_b, "\\(phase B\\) and this run ran on different vit provenance"),
    (other_protocol_in_phase_b, "holds a different protocol"),
    (unfinished_phase_b, "phase B is unfinished \\(1 points missing\\)"),
    (other_base_lr_in_phase_b, "not phase A's"),
    (other_roles_than_phase_b_used, "holds other role members than the model derives now"),
    (phase_b_without_roles, "roles_vit.json is missing")])
def test_a_follow_up_on_a_mismatched_phase_a_or_b_is_refused_before_it_runs_or_creates_anything(
        broken, message, write_world, base, tmp_path, monkeypatch):
    land, phase_b = write_world
    base, phase_b, members = broken(tmp_path, base, phase_b)
    out, calls = tmp_path / "f", []
    with pytest.raises(ValueError, match=message):
        follow_up(out, phase_b, base, monkeypatch, land, calls, members)
    assert calls == [] and not out.exists()


@pytest.mark.corpus
def test_a_run_refuses_phase_a_or_bs_own_directory_as_its_output(write_world, base, monkeypatch):
    land, phase_b = write_world
    before = {d: snapshot(d) for d in (base, phase_b)}
    for out, name in ((phase_b, "phase B"), (base, "phase A")):
        with pytest.raises(ValueError, match=f"--out is {name}'s directory"):
            follow_up(out, phase_b, base, monkeypatch, land)
    with pytest.raises(ValueError, match="--out is phase A's directory"):
        hp.execute_pergroup(InlinePool(), P, "vit", base, base, "cifar")
    assert {d: snapshot(d) for d in (base, phase_b)} == before


def test_the_cli_takes_followup_and_the_directories_the_same_way_in_run_and_analyze(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(h, "spawn_pool", lambda workers: contextlib.nullcontext(f"pool{workers}"))
    for name in ("execute_pergroup", "execute_followup"):
        monkeypatch.setattr(hp, name, lambda *args, name=name: seen.append((name, *args)))
    for name in ("analyze", "analyze_followup"):
        monkeypatch.setattr(hp, name, lambda *args, name=name: seen.append((name, *args)) or {})
    hp.main(["run", "--followup", "--model", "llama", "--phase-b", "pb", "--base", "pa"])
    hp.main(["run", "--model", "llama", "--base", "pa"])
    hp.main(["analyze", "--followup", "--phase-b", "pb", "--base", "pa"])
    hp.main(["analyze", "--followup", "--out", "f", "--base", "pa"])
    hp.main(["analyze", "--base", "pa"])
    assert seen == [("execute_followup", "pool4", P, "llama", "pa", "pb", "results/hf_pergroup_followup", None),
                    ("execute_pergroup", "pool4", P, "llama", "pa", "results/hf_pergroup", None),
                    ("analyze_followup", "results/hf_pergroup_followup", "pb", "pa"),
                    ("analyze_followup", "f", "results/hf_pergroup", "pa"), ("analyze", "results/hf_pergroup", "pa")]
    for argv, message in ((["run", "--model", "vit"], "--data"), (["run", "--followup", "--model", "vit"], "--data"),
                          (["analyze", "--phase-b", "pb"], "--phase-b applies only with --followup")):
        with pytest.raises(SystemExit):
            hp.main(argv)
        assert message in capsys.readouterr().err


# ---------------------------------------------------------------- follow-up 2: Llama's vector gain and out

LLAMA_MEMBERS = {role: MEMBERS[role] for role in ("out", "vector")}
OUT_STAR = 1.7                                  # out's optimum at both widths of the landscape below


def interacting(width, octs, seed):
    """Val loss with out's bowl at 1.7 and the vector's bowl at 8, which out at 1.7 halves (the interaction)."""
    out, vector = octs.get("out", 0.0), octs.get("vector", 0.0)
    val = 1 + 0.1 * (out - OUT_STAR) ** 2 + (0.1 if out == 0 else 0.05) * (vector - 8) ** 2
    return val, val + 0.5


@pytest.fixture
def llama_world(tmp_path, monkeypatch):
    """Phase B on disk for Llama (roles out and vector) on `interacting`; phase A beside it; the files' snapshots."""
    write_phase_a(tmp_path / "a", "llama", P, "shard")
    run_phase_b(tmp_path / "b", tmp_path / "a", monkeypatch, interacting, members=LLAMA_MEMBERS, model="llama",
                source="shard")
    return tmp_path / "a", tmp_path / "b", tmp_path / "f"


def llama_follow_up(world, monkeypatch, calls=None, land=interacting):
    base, phase_b, out = world
    follow_up(out, phase_b, base, monkeypatch, land, calls, LLAMA_MEMBERS, "llama", "shard")


def interaction_names(out):
    return sorted(f.name for f in (out / "runs").glob("llama_w512_interaction_*.json"))


@pytest.mark.corpus
def test_the_nine_points_are_llama_vector_d512_at_0_4_8_with_out_at_phase_bs_d512_fit(llama_world):
    base, phase_b, out = llama_world
    runs_b = hp.load_runs(phase_b, "llama", BASE_K)
    points = hp.interaction_points(runs_b, {}, P, "llama")
    assert [(pt.arm, pt.width, pt.depth, pt.k, pt.seed) for pt in points] == [
        ("interaction", 512, 2, j, s) for j in (0, 4, 8) for s in (1, 2, 3)]
    assert all(pt.octaves == (("out", pytest.approx(1.7)), ("vector", pt.k)) for pt in points)
    assert hp.multipliers(points[3]) == {"out": pytest.approx(2 ** 1.7), "vector": 16.0}
    roles = list(LLAMA_MEMBERS)
    assert hp.combined_octaves(runs_b, roles, P)[(hp.COMBINED, COND[512])]["out"] == points[0].octaves[0][1]
    assert hp.interaction_points(runs_b, {}, P, "vit") == []
    done = {("interaction", 512, 2): {(0, 1): {}, (4, 2): {}, (8, 3): {}}}
    assert [(pt.k, pt.seed) for pt in hp.interaction_points(runs_b, done, P, "llama")] == [
        (0, 2), (0, 3), (4, 1), (4, 3), (8, 1), (8, 2)]


def test_the_out_octave_is_phase_bs_fit_at_d512_not_d128():
    land = landscape(optima_table(out={128: 0.4, 512: 2.5}, vector=0.0), vector_limit=INF)
    runs_b = play(land, ["out"], 128) | play(land, ["out"], 512)
    assert hp.out_octave(runs_b, P) == pytest.approx(2.5)


def d(mean, *per_seed):
    return {"mean": mean, "per_seed": list(per_seed)}


def test_paired_delta_is_the_mean_and_per_seed_difference_and_infinite_with_a_diverged_seed():
    delta = hp.paired_delta([1.0, 2.0, 3.5], [1.5, 2.0, 3.0])
    assert delta == {"mean": 0.0, "per_seed": [-0.5, 0.0, 0.5]}
    assert hp.paired_delta([1.0, INF, 1.0], [1.0] * 3) == {"mean": INF, "per_seed": [INF] * 3}
    assert hp.paired_delta([1.0] * 3, [1.0, 1.0, INF]) == {"mean": INF, "per_seed": [INF] * 3}


@pytest.mark.parametrize("deltas, v0, reading", [
    ([d(-0.01, -0.01, -0.02, -0.0001), d(-0.02, -0.02, -0.02, -0.02)], 1.0, hp.PERSISTS),
    ([d(-0.001, -0.001, -0.001, -0.001), d(-0.0048, -0.01, -0.01, -0.0001)], 1.0, hp.PERSISTS),   # one is enough
    ([d(-0.0047, -0.01, -0.01, -0.01), d(0.3, 0.3, 0.3, 0.3)], 1.0, hp.AN_INTERACTION),            # -F is not < -F
    ([d(-0.001, -0.001, -0.001, -0.001), d(0.0, 0.0, 0.0, 0.0)], 1.0, hp.AN_INTERACTION),
    ([d(-0.01, -0.02, -0.02, 0.0), d(0.0, 0.0, 0.0, 0.0)], 1.0, hp.INCONCLUSIVE),                  # a seed is not < 0
    ([d(-0.01, -0.02, -0.02, 0.01), d(0.0, 0.0, 0.0, 0.0)], 1.0, hp.INCONCLUSIVE),
    ([d(-0.02, -0.02, -0.02, 0.01), d(-0.02, -0.03, -0.02, 0.01)], 1.0, hp.INCONCLUSIVE),
    ([d(-0.0047, -0.0047, -0.0047, -0.0047), d(-0.0048, -0.01, -0.01, 0.0)], 1.0, hp.INCONCLUSIVE),
    ([d(-0.02, -0.02, -0.02, -0.02), d(INF, INF, INF, INF)], 1.0, hp.PERSISTS),                    # Δ_8 = ∞
    ([d(-0.001, -0.001, -0.001, -0.001), d(INF, INF, INF, INF)], 1.0, hp.AN_INTERACTION),
    ([d(INF, INF, INF, INF), d(INF, INF, INF, INF)], 1.0, hp.AN_INTERACTION),
    ([d(-0.02, -0.02, -0.02, -0.02), d(-0.02, -0.02, -0.02, -0.02)], INF, hp.INCONCLUSIVE),       # V(0) = ∞
    ([d(INF, INF, INF, INF), d(INF, INF, INF, INF)], INF, hp.INCONCLUSIVE)])
def test_the_three_readings_with_the_floor_the_per_seed_signs_and_infinite_deltas(deltas, v0, reading):
    assert hp.interaction_reading(deltas, v0, 0.0047) == reading


def test_the_registered_label_of_no_vector_gain_in_follow_up_2():
    assert hp.AN_INTERACTION == (
        "no vector gain at 2^4 or 2^8 beyond the floor with out at its optimum: an interaction with out")


@pytest.mark.corpus
def test_the_interaction_runs_a_rerun_runs_nothing_and_phase_bs_files_are_never_written(llama_world, monkeypatch):
    base, phase_b, out = llama_world
    before = {d: snapshot(d) for d in (base, phase_b)}
    calls = []
    llama_follow_up(llama_world, monkeypatch, calls)
    assert {d: snapshot(d) for d in (base, phase_b)} == before
    assert interaction_names(out) == [f"llama_w512_interaction_j{j}_s{s}.json" for j in (0, 4, 8) for s in (1, 2, 3)]
    assert sum(1 for c in calls if c[1] == (("out", pytest.approx(1.7)), ("vector", 4))) == 3
    record = json.loads((out / "runs" / "llama_w512_interaction_j4_s2.json").read_text())
    assert (record["name"], record["j"], record["seed"], record["log2_lr"]) == (
        "interaction", 4, 2, BASE_K * h.LOG2_STEP)
    assert record["octaves"] == {"out": pytest.approx(1.7), "vector": 4}
    assert record["role_lr"] == {"out": pytest.approx(2 ** 1.7), "vector": 16.0}
    after, again = snapshot(out), []
    llama_follow_up(llama_world, monkeypatch, again)
    assert again == [] and snapshot(out) == after
    for f in (out / "runs").glob("llama_w512_interaction_*.json"):     # follow-up 1 is complete: only these 9 re-run
        f.unlink()
    rerun = []
    llama_follow_up(llama_world, monkeypatch, rerun)
    assert len(rerun) == 9 and {c[0] for c in rerun} == {512}
    assert sorted({dict(c[1])["vector"] for c in rerun}) == [0, 4, 8] and len(interaction_names(out)) == 9
    assert {d: snapshot(d) for d in (base, phase_b)} == before


@pytest.mark.corpus
def test_analyze_prints_follow_up_2_under_its_own_heading_after_follow_up_1(llama_world, monkeypatch):
    base, phase_b, out = llama_world
    llama_follow_up(llama_world, monkeypatch)
    summary = hp.analyze_followup(out, phase_b, base)
    assert json.loads((out / "summary.json").read_text()) == summary
    s = summary["llama"]["interaction"]
    assert s["reading"] == hp.PERSISTS and s["out"] == pytest.approx(1.7) and s["top"] == 8
    assert [(x["j"], x["mean"]) for x in s["deltas"]] == [(4, pytest.approx(-2.4)), (8, pytest.approx(-3.2))]
    assert s["contrast_out_1"]["mean"] == pytest.approx(-6.4) and s["difference"]["mean"] == pytest.approx(3.2)
    lines = hp.format_followup(summary).splitlines()
    for line in (
            "### llama: Follow-up (post hoc to phase B)",
            "### llama: Follow-up 2 (post hoc to follow-up 1)",
            "Vector at 2^j, out at 2^1.70 (phase B's optimum), floor F 0.0047. Reading: "
            "vector gain persists with out at its optimum",
            "Δ_4 = V(4) - V(0), out at its optimum: -2.4000 (-2.4000, -2.4000, -2.4000)",
            "Δ_8 = V(8) - V(0), out at its optimum: -3.2000 (-3.2000, -3.2000, -3.2000)",
            "Δ_8 with out at 1 (follow-up 1's contrast): -6.4000 (-6.4000, -6.4000, -6.4000)",
            "Difference of the two contrasts at j = 8: 3.2000 (3.2000, 3.2000, 3.2000)",
            "| 0 | 4.2000 | 4.7000 ± 0.0000 |", "| 4 | 1.8000 | 2.3000 ± 0.0000 |",
            "| 8 | 1.0000 | 1.5000 ± 0.0000 |"):
        assert line in lines, line
    assert lines.index("### llama: Follow-up (post hoc to phase B)") < lines.index(
        "### llama: Follow-up 2 (post hoc to follow-up 1)")
    assert sum("Follow-up 2" in line for line in lines) == 1


@pytest.mark.corpus
def test_before_the_nine_runs_analyze_says_follow_up_2_has_not_run(llama_world, monkeypatch):
    base, phase_b, out = llama_world
    llama_follow_up(llama_world, monkeypatch)
    for f in (out / "runs").glob("llama_w512_interaction_*_s3.json"):
        f.unlink()
    summary = hp.analyze_followup(out, phase_b, base)
    assert summary["llama"]["interaction"] == {"complete": False, "missing": 3}
    text = hp.format_followup(summary)
    assert ("\n### llama: Follow-up 2 (post hoc to follow-up 1): not run (at least 3 points missing); no verdicts"
            in text)
    assert "### llama: Follow-up (post hoc to phase B)\n" in text           # follow-up 1's section is still read out


# ---------------------------------------------------------------- toy end to end, and the one CLI rule

@pytest.mark.corpus
@pytest.mark.parametrize("model_name", ["vit", "llama"])
def test_toy_run_resume_and_analyze_with_real_training(model_name, tmp_path, monkeypatch):
    monkeypatch.setattr(hp, "GRID", {"radius": 1, "extend_by": 1, "max_extensions": 0, "max_shifts": 0})
    real = hp.role_members
    monkeypatch.setattr(hp, "role_members", lambda m, p: {r: real(m, p)[r] for r in ("hidden", "out")})
    source = synthetic_source(model_name, tmp_path)
    base, out = tmp_path / "a", tmp_path / "b"
    write_phase_a(base, model_name, TOY_P, source, engine_at=-9.0)
    assert hp.check_inputs(model_name, TOY_P, h.provenance(model_name, source), out, base) == -18
    hp.execute_pergroup(InlinePool(), TOY_P, model_name, base, out, source)
    records = [json.loads(f.read_text()) for f in sorted((out / "runs").glob("*.json"))]
    assert {r["name"] for r in records} == {"all", "hidden", "out", "combined", "carried"}
    assert all(r["arm"] == "engine" and r["steps"] == TOY_P.steps and r["log2_lr"] == -9.0 and not r["diverged"]
               and r["clipped_fraction"] is None for r in records)
    assert all(set(r.get("role_lr", {})) == set(r["octaves"]) for r in records)   # only the role runs carry role_lr
    assert {w for r in records if r["name"] == "carried" for w in [r["width"]]} == {64}
    before = {f: f.stat().st_mtime_ns for f in (out / "runs").glob("*.json")}
    hp.execute_pergroup(InlinePool(), TOY_P, model_name, base, out, source)
    assert {f: f.stat().st_mtime_ns for f in (out / "runs").glob("*.json")} == before
    summary = hp.analyze(out, base)
    s = summary[model_name]
    assert s["complete"] and list(s["roles"]) == ["hidden", "out"]
    assert json.loads((out / "summary.json").read_text()) == summary
    assert s["phase_a"]["log2_lr"] == -9.0
    text = hp.format_analysis(summary)
    assert "hidden" in text and "Gap accounting at d64" in text
    next(f for f in (out / "runs").glob("*_hidden_j1_s1.json")).unlink()
    assert hp.analyze(out, base)[model_name] == {"complete": False, "missing": 1}
