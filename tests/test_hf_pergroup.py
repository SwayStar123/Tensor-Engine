"""experiments/hf_pergroup.py: role multipliers on the real engine groups, the per-role schedule and fits on synthetic
landscapes with known octave optima, every verdict / gap rule, and a toy end-to-end run."""
from __future__ import annotations

import dataclasses
import json
import math

import pytest
import torch

import experiments.hf_pergroup as hp
import experiments.hf_transfer as h
from tests.test_hf_transfer import TOY, InlinePool, fill, synthetic_source

INF = math.inf
P = h.Protocol(**h.FOLLOWUP)
TOY_P = dataclasses.replace(TOY, **{**h.FOLLOWUP, "widths": TOY.widths})
WIDTHS = (128, 512)
COND = {w: (w, 2) for w in WIDTHS}


# ---------------------------------------------------------------- role multipliers on the real engine groups

VIT_ROLES = ("in", "hidden", "write", "out", "vector", "other")
LLAMA_ROLES = VIT_ROLES[:-1]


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


def need(model):
    pytest.importorskip("transformers" if model == "llama" else "timm")


@pytest.fixture(params=["vit", "llama"])
def model(request):
    need(request.param)
    return request.param


def test_engine_roles_are_the_release_protocol_roles(model):
    traced, _, rules = h.engine(model, TOY)
    from experiments.release.arms import engine_roles
    found = engine_roles(traced, rules)
    _, optimizer = h.make_arm(TOY, model, "engine", 64, 2, -9.0, 1)
    assert [found[traced.engine_name(g["name"])] for g in optimizer.param_groups] == [
        expected_role(model, g["name"]) for g in optimizer.param_groups]
    assert set(found.values()) == set(VIT_ROLES if model == "vit" else LLAMA_ROLES)


def test_a_role_multiplier_reaches_exactly_that_roles_groups(model):
    traced, _, rules = h.engine(model, TOY)
    ratios = traced.ratios({"width": 64, "depth": 2})
    base_net, base = h.make_arm(TOY, model, "engine", 64, 2, -9.0, 1)
    for role in VIT_ROLES if model == "vit" else LLAMA_ROLES:
        net, scaled = h.make_arm(TOY, model, "engine", 64, 2, -9.0, 1, {role: 4.0})
        assert all(torch.equal(x, y) for x, y in zip(base_net.parameters(), net.parameters())), role   # init untouched
        hit = 0
        for group, plain in zip(scaled.param_groups, base.param_groups):
            engine_lr = 2.0 ** -9 * rules[traced.engine_name(group["name"])].lr.value(ratios)
            is_role = expected_role(model, group["name"]) == role
            hit += is_role
            assert plain["lr"] == pytest.approx(engine_lr), group["name"]
            assert group["lr"] == pytest.approx(engine_lr * (4.0 if is_role else 1.0)), (role, group["name"])
            assert group["role"] == expected_role(model, group["name"])
            assert {k: v for k, v in group.items() if k not in ("params", "lr", "role")} == {
                k: v for k, v in plain.items() if k not in ("params", "lr")}
        assert hit > 0, role


def test_without_multipliers_role_scaling_never_runs(model, monkeypatch):
    def refuse(*args):
        raise AssertionError("role scaling ran without a multiplier")
    monkeypatch.setattr(h, "_scale_role_lr", refuse)
    for role_lr in (None, {}):
        _, optimizer = h.make_arm(TOY, model, "engine", 64, 2, -9.0, 1, role_lr)
        assert all("role" not in g for g in optimizer.param_groups)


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


def test_unknown_or_absent_role_and_non_engine_arm_raise(model):
    with pytest.raises(ValueError, match="no parameter has: \\['nonsense'\\]"):
        h.make_arm(TOY, model, "engine", 64, 2, -9.0, 1, {"nonsense": 2.0})
    if model == "llama":                                # a real role name the model has no parameter of
        with pytest.raises(ValueError, match="no parameter has: \\['other'\\]"):
            h.make_arm(TOY, model, "engine", 64, 2, -9.0, 1, {"other": 2.0})
    with pytest.raises(ValueError, match="engine arms"):
        h.make_arm(TOY, model, "sp", 64, 2, -9.0, 1, {"hidden": 2.0})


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


# ---------------------------------------------------------------- synthetic landscapes

CURVATURE = 0.1


def optima_table(**per_role):
    """role -> {width: true optimum in octaves}; a role given one value has it at both widths."""
    return {r: v if isinstance(v, dict) else dict.fromkeys(WIDTHS, v) for r, v in per_role.items()}


def landscape(optima, seed_shift=0.0, test_shift=0.0):
    """(val, test) loss of an engine point: a separable bowl in the octave of every role (seed s moves a role's
    optimum by (s - 2) * seed_shift); the test optimum is test_shift octaves away and the test loss 0.5 higher."""
    def loss(width, octs, seed, shift=0.0):
        if octs.get("vector", 0) >= 1 and "vector" in optima:       # the vector role diverges at 2x its lr
            return INF
        return 1 + sum(CURVATURE * (octs.get(r, 0.0) - o[width] - shift - (seed - 2) * seed_shift) ** 2
                       for r, o in optima.items())
    return lambda width, octs, seed: (loss(width, octs, seed), loss(width, octs, seed, test_shift) + 0.5)


def record_of(val, test):
    return {"val": None if val == INF else val, "test": None if test == INF else test, "clipped_fraction": None}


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


def write_phase_a(base, model, p, engine_at=-10.0, sp_at=-9.0, engine_land=None, source="cifar"):
    """Phase A's run files from the hf_transfer schedule on bowls with known optima, and its provenance."""
    runs = {}
    for arm, x0 in (("sp", sp_at), ("mup", -9.0), ("engine", engine_at)):
        for i, width in enumerate(p.widths):
            land = engine_land if arm == "engine" and engine_land else bowl(x0)
            fill(runs, (arm, width, 2), land, centre=h.grid_index(x0) if i else -18, p=p)
    (base / "runs").mkdir(parents=True)
    h._check_out(base, p, model, source)
    for (arm, width, depth), rs in runs.items():
        for (k, seed), r in rs.items():
            full = {**r, "model": model, "arm": arm, "width": width, "depth": depth, "log2_lr": k * h.LOG2_STEP,
                    "seed": seed}
            (base / "runs" / f"{model}_w{width}_d{depth}_{arm}_k{k}_s{seed}.json").write_text(json.dumps(full))
    return runs


def test_base_lr_is_read_from_phase_a_run_files(tmp_path):
    write_phase_a(tmp_path, "vit", P, engine_at=-10.2)
    assert hp.base_index(tmp_path, "vit", P) == -20                                  # grid point nearest the fit
    fits = h.sweep_fits(h.load_runs(tmp_path, "vit"), P, "W")
    assert fits["engine"][0].optimum == pytest.approx(-10.2)


def test_phase_a_with_an_undetermined_proxy_optimum_missing_runs_or_another_protocol_refuses(tmp_path):
    write_phase_a(tmp_path / "edge", "vit", P, engine_land=lambda k, s: -k * h.LOG2_STEP)
    with pytest.raises(ValueError, match="undetermined \\(edge\\)"):
        hp.base_index(tmp_path / "edge", "vit", P)
    empty = tmp_path / "empty"
    (empty / "runs").mkdir(parents=True)
    h._write_atomic(empty / "protocol.json", json.dumps(dataclasses.asdict(P)))
    with pytest.raises(ValueError, match="undetermined \\(incomplete\\)"):
        hp.base_index(empty, "vit", P)
    write_phase_a(tmp_path / "ok", "vit", P)
    with pytest.raises(ValueError, match="different protocol"):
        hp.base_index(tmp_path / "ok", "vit", dataclasses.replace(P, steps=5))


def test_phase_a_summary_reports_residual_global_shift_and_the_53_check():
    runs_a = write_phase_a_in_memory(engine_at={128: -10.2, 512: -9.4})
    a = hp.phase_a_summary(runs_a, P, -20, "vit")
    assert a["residual"] == pytest.approx(-0.2) and a["global_shift"] == pytest.approx(0.8)
    assert a["seed_shifts"]["values"] == pytest.approx([0.8] * 3)
    repro = a["reproduction"]
    assert repro["proxy_optimum"] == {"grid": -10.0, "ref": -10.0, "agrees": True}
    assert repro["engine_transfer"]["ref"] == (1.720, 0.064) and repro["tuned_sp"]["ref"] == (1.632, 0.035)
    assert repro["engine_transfer"]["mean"] == pytest.approx(1.536) and repro["engine_transfer"]["agrees"] is False
    assert repro["tuned_sp"]["mean"] == pytest.approx(1.5) and repro["tuned_sp"]["agrees"] is False
    assert "reproduction" not in hp.phase_a_summary(runs_a, P, -20, "llama")


def write_phase_a_in_memory(engine_at, sp_at=-9.0):
    runs = {}
    for arm in ("sp", "mup", "engine"):
        for width in WIDTHS:
            x0 = engine_at[width] if arm == "engine" else sp_at
            centre = h.grid_index(engine_at[128] if arm == "engine" else -9.0) if width == 512 else -18
            fill(runs, (arm, width, 2), bowl(x0), centre=centre, p=P)
    return runs


def reproduction(engine_test, sp_test):
    """#53's check at d512 with the given test losses (None: diverged), val losses at the registered optima."""
    runs = write_phase_a_in_memory({128: -10.0, 512: -10.0})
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


def fake_train(land, calls):
    def train(p, model, point, source, role_lr=None):
        octs = {r: math.log2(m) for r, m in (role_lr or {}).items()}
        val, test = land(point.width, octs, point.seed)
        calls.append((point.width, tuple(sorted(octs.items()))))
        return {"model": model, "arm": point.arm, "width": point.width, "depth": point.depth,
                "log2_lr": point.k * h.LOG2_STEP, "seed": point.seed, "steps": p.steps, "role_lr": role_lr or {},
                "val": None if val == INF else val, "test": None if test == INF else test,
                "diverged": val == INF, "clipped_fraction": None, "seconds": 0.0}
    return train


def run_phase_b(out, base, monkeypatch, land, calls=None, members=MEMBERS):
    monkeypatch.setattr(h, "train", fake_train(land, [] if calls is None else calls))
    monkeypatch.setattr(h, "write_engine_report", lambda *args: None)
    monkeypatch.setattr(hp, "role_members", lambda model, p: members)
    hp.execute_pergroup(InlinePool(), P, "vit", base, out, "cifar")
    return hp.load_runs(out, "vit", BASE_K)


@pytest.fixture
def base(tmp_path):
    """Phase A on bowls whose engine proxy optimum is log2 lr -10, the grid point BASE_K."""
    write_phase_a(tmp_path / "a", "vit", P, engine_at=-10.0)
    return tmp_path / "a"


@pytest.fixture
def phase_b(tmp_path, base, monkeypatch):
    calls = []
    runs = run_phase_b(tmp_path / "b", base, monkeypatch, landscape(BASE_OPTIMA), calls)
    return runs, calls, tmp_path / "b"


def test_order_is_width_128_roles_then_512_roles_then_the_combined_points(phase_b):
    _, calls, _ = phase_b
    single = [len(octs) <= 1 for _, octs in calls]
    last_128_role = max(i for i, (w, octs) in enumerate(calls) if w == 128 and len(octs) <= 1)
    first_512 = min(i for i, (w, _) in enumerate(calls) if w == 512)
    last_role = max(i for i, s in enumerate(single) if s)
    first_combined = min(i for i, s in enumerate(single) if not s)
    assert last_128_role < first_512 and last_role < first_combined
    assert all(not s for s in single[first_combined:])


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
    assert p512["val"] == pytest.approx(1.149)                                          # 1 + 0.1 * (1.2^2 + 0.1^2 + 0.2^2)
    assert all({s for (_, s) in runs[(name, w, 2)]} == {1, 2, 3} for name, w in
               (("combined", 128), ("combined", 512), ("carried", 512)))
    assert (hp.COMBINED, 512, 2) in runs and (hp.CARRIED, 128, 2) not in runs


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


def test_runs_at_another_base_lr_are_refused(phase_b):
    _, _, out = phase_b
    with pytest.raises(ValueError, match="not phase A's"):
        hp.load_runs(out, "vit", BASE_K + 1)


def test_phase_b_on_other_data_than_phase_a_is_refused_before_it_creates_anything(tmp_path, base):
    with pytest.raises(ValueError, match="different vit provenance"):
        hp.execute_pergroup(InlinePool(), P, "vit", base, tmp_path / "b", "elsewhere")
    assert not (tmp_path / "b").exists()


def test_analyze_refuses_a_phase_a_of_other_data(phase_b, tmp_path):
    write_phase_a(tmp_path / "other", "vit", P, source="elsewhere")
    with pytest.raises(ValueError, match="different vit provenance"):
        hp.analyze(phase_b[2], tmp_path / "other")


def analysis(runs, runs_a=None, members=MEMBERS):
    runs_a = runs_a or write_phase_a_in_memory({128: -10.0, 512: -10.0})
    return hp.analyze_model(runs, runs_a, P, members, BASE_K, "vit")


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


def test_null_fired_suffixes_only_exponent_and_constant_verdicts(tmp_path, base, monkeypatch):
    optima = optima_table(**{**BASE_OPTIMA, "other": {128: 0.0, 512: 1.0}})   # null role "off"
    s = analysis(run_phase_b(tmp_path / "b", base, monkeypatch, landscape(optima)))
    verdicts = {role: r["verdict"] for role, r in s["roles"].items()}
    assert verdicts["other"] == "width exponent off (null fired)"
    assert verdicts["in"] == "width exponent off (null fired)"
    assert verdicts["hidden"] == "base constant off (null fired)"
    assert verdicts["write"] == "inconclusive" and verdicts["vector"] == "undetermined"


def test_a_model_without_a_null_role_labels_no_gain_and_fires_no_null(tmp_path, base, monkeypatch):
    members = {r: m for r, m in MEMBERS.items() if r != "other"}
    optima = optima_table(**{r: o for r, o in BASE_OPTIMA.items() if r != "other"})
    s = analysis(run_phase_b(tmp_path / "b", base, monkeypatch, landscape(optima), members=members), members=members)
    assert s["roles"]["in"]["verdict"] == "width exponent off"
    gains = [g for r in s["roles"].values() for g in r["gains"] if g is not None]
    assert gains and all("above_null" in g and g["above_null"] is None for g in gains)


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


def test_gap_not_reproduced_when_the_engine_at_1_already_closes(tmp_path, base, monkeypatch):
    optima = optima_table(**{r: 0.0 for r in ROLE_NAMES})
    s = analysis(run_phase_b(tmp_path / "b", base, monkeypatch, landscape(optima)))
    gap = s["gap"][1]
    assert gap["present"] is False and gap["reading"] == "gap not reproduced"
    assert gap["fractions"]["C_T"]["mean"] is None and gap["fractions"]["C_T"]["per_seed"] == [None] * 3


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


def test_partial_runs_report_not_run_and_no_verdicts(phase_b):
    runs, _, _ = phase_b
    del runs[("in", 512, 2)][(-2, 1)]
    s = analysis(runs)
    assert s == {"complete": False, "missing": 1}
    assert "not run (at least 1 phase B points missing); no verdicts" in hp.format_analysis({"llama": s})


def test_the_report_prints_every_quoted_number_in_its_place(phase_b):
    text = hp.format_analysis(h._json_safe({"vit": analysis(phase_b[0])}))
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
    assert rows[1]["mean"] == INF and h._json_safe(rows)[1]["mean"] is None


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


def test_post_hoc_section_on_the_known_landscape_and_its_printed_lines(phase_b):
    runs_a = write_phase_a_in_memory({128: -10.0, 512: -10.0})
    del runs_a[("engine", 512, 2)][(BASE_K, 3)]                          # one phase A run missing at d512
    s = h._json_safe({"vit": analysis(phase_b[0], runs_a)})["vit"]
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


def test_a_non_finite_c_p_mean_prints_n_a_in_the_post_hoc_section(phase_b):
    runs = phase_b[0]
    runs[(hp.CARRIED, 512, 2)][(0, 2)]["test"] = None
    s = h._json_safe({"vit": analysis(runs)})["vit"]
    assert s["post_hoc"]["combined_minus_carried"] == {"d512": None}
    assert "Paired, C_T - C_P at d512 (test loss): n/a" in hp.format_analysis({"vit": s}).splitlines()


def test_a_diverged_combined_seed_prints_n_a_and_never_closes(phase_b):
    runs = phase_b[0]
    runs[(hp.COMBINED, 512, 2)][(0, 2)]["test"] = None
    s = h._json_safe({"vit": analysis(runs)})
    gap = s["vit"]["gap"][1]
    assert gap["closes"]["C_T"] is False and gap["fractions"]["C_T"] is None
    assert gap["paired"]["C_T - tuned SP"] is None and gap["paired"]["C_T - E"] is None
    text = hp.format_analysis(s).split("Gap accounting at d512")[1].split("#### Post hoc")[0]
    assert "| C_T | base × role optima | 3 | n/a | n/a |" in text
    assert "Fraction of the E - tuned SP gap closed by C_T: not available" in text
    assert "Paired, C_T" not in text and "Paired, C_P - E: seed 1 -0.1370" in text


# ---------------------------------------------------------------- toy end to end, and the one CLI rule

@pytest.mark.parametrize("model_name", ["vit", "llama"])
def test_toy_run_resume_and_analyze_with_real_training(model_name, tmp_path, monkeypatch):
    need(model_name)
    monkeypatch.setattr(hp, "GRID", {"radius": 1, "extend_by": 1, "max_extensions": 0, "max_shifts": 0})
    real = hp.role_members
    monkeypatch.setattr(hp, "role_members", lambda m, p: {r: real(m, p)[r] for r in ("hidden", "out")})
    source = synthetic_source(model_name, tmp_path)
    base, out = tmp_path / "a", tmp_path / "b"
    write_phase_a(base, model_name, TOY_P, engine_at=-9.0, source=source)
    assert hp.base_index(base, model_name, TOY_P) == -18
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


def test_the_vit_run_needs_the_cifar_folder(capsys):
    with pytest.raises(SystemExit):
        hp.main(["run", "--model", "vit"])
    assert "--data" in capsys.readouterr().err
