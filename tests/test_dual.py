"""Each parameter's derived norm (`param_geometry.ParamNorm`) and steepest descent in it (`dual.Dual`, `DUAL`)."""

from fractions import Fraction

import pytest
import torch

from tensor_engine import MUON, Mono, Sphere, derive_for, parameterize, validate
from tensor_engine.calculus import Chain, Momentum, Orthogonal, executed_transforms, transform_rule_data
from tensor_engine.dual import DUAL, Dual
from tensor_engine.errors import DerivationError, UnsupportedMeasurementError
from tensor_engine.model_zoo import models as M
from tensor_engine.newton_schulz import orthogonalise
from tensor_engine.param_geometry import ParamNorm, param_geometry
from tensor_engine.primitives import conformance_cases
from tensor_engine.sde import TrainingScale
from tensor_engine.symbolic_betas import Gaps
from tensor_engine import core
from tensor_engine.torch_bridge import param_groups as bridge_param_groups
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.unit_ball import UnitBall
from tensor_engine.bounds import UPPER
from tensor_engine.validate import UPPER_ONLY_EPS, Deviation, conformance, expect, off, stale
from tests import references as ref
from tests.known_misses import listed
from tests.rank_counts import damped_crossed, first_step_crossed, first_step_unverified

STILL = DUAL.with_settings(momentum=0.0)      # a momentum-free step, derived for as run

n = Mono.of(width=1)
ONE = Mono()

# every parameter's norm kind, per model: one table per graph, so a changed rule shows up as a changed entry
_TRANSFORMER = {"embed": "columns", "pos_embed": "columns", "unembed": "spectral",
                **{f"W_{s}": "spectral" for s in ("q", "k", "v", "o", "up", "down")},
                **{f"b_{s}": "columns" for s in ("q", "k", "v", "o", "up", "down")},
                **{name: "sign" for name in ("ln_attn", "ln_mlp", "ln_f", "q_norm", "k_norm")}}
_NORMS = ("ln_f",) + tuple(f"{name}{i}" for name in ("ln_attn", "ln_mlp", "q_norm", "k_norm") for i in (0, 1))
_READS = ({f"read_{s}{i}": "rows" for s in ("attn", "mlp") for i in (0, 1)} | {"read_out": "rows", "embed": "columns"}
          | {name: "sign" for name in _NORMS})
EXPECTED = {
    "mlp": (M.mlp, {"W_in": "columns", "W_h1": "spectral", "W_out": "spectral",
                    "b_in": "columns", "b_h1": "columns", "b_out": "columns"}),
    "transformer": (lambda: M.deep_transformer(biases=True, pos_embed=True), _TRANSFORMER),
    "shortconv": (conformance_cases()["shortconv"].graph, {"W_in": "spectral", "conv": "rows", "W_out": "spectral"}),
    "sink": (conformance_cases()["sink_softmax"].graph, {"sink": "sign"}),
    "pool": (conformance_cases()["pool"].graph, {"pooled_bias": "columns", "pooled_overlap_bias": "columns"}),
    "grouped": (conformance_cases()["grouped"].graph, {"W_block": "spectral", "embed": "columns", "ln": "sign",
                                                         "ln_f": "sign"}),
    "depth_read": (conformance_cases()["depth_read"].graph, _READS),
    "tied": (lambda: M.deep_transformer(tied=True), {**_TRANSFORMER, "embed": "spectral"}),     # the max of two uses
}


@pytest.mark.parametrize("model", sorted(EXPECTED))
def test_every_parameter_gets_a_norm_with_its_reason(model):
    """Every parameter of the model gets a norm whose reason names its kind and every use applying it; the kinds of
    the listed parameters are pinned (the rest of each graph is spectral matrices)."""
    build, kinds = EXPECTED[model]
    graph = build()
    for name, geometry in param_geometry(graph).items():
        norm = geometry.norm
        uses = [op for op in graph.ops if op.param is not None and op.param.name == name]
        assert norm.kind == kinds.get(name, "spectral"), (name, norm)
        assert norm.reason.startswith(f"{norm.kind}: ") and all(op.output.name in norm.reason for op in uses), norm


def test_block_fans_follow_the_roles():
    """A lookup's block reads one column; an added vector has no fan-in; a row against an RMS input no fan-out; an
    entrywise multiplier neither; a stack of matrices is per member."""
    geometry = param_geometry(M.deep_transformer(biases=True))
    fans = {name: (g.norm.fan_in, g.norm.fan_out) for name, g in geometry.items()}
    assert fans["embed"] == (ONE, n) and fans["b_q"] == (ONE, n) and fans["ln_f"] == (ONE, ONE)
    assert fans["W_up"] == (n, n) and fans["unembed"] == (n, ONE)
    reads = param_geometry(conformance_cases()["depth_read"].graph())
    assert (reads["read_out"].norm.fan_in, reads["read_out"].norm.fan_out) == (n, ONE)


def test_derived_lrs_carry_no_width_or_depth_exponent():
    """The dual step moves each block's output by O(1) per unit lr, so every width (and, with the derived residual
    multiplier L^-1, depth) exponent of the lr is 0; Muon's head lr keeps its sqrt(fan_out / fan_in)."""
    graph = M.deep_transformer(biases=True, pos_embed=True)
    d = derive_for(graph, DUAL)
    assert d.factors["res_attn"] == d.factors["res_mlp"] == Mono.of(depth=-1)
    assert {name: rule.lr for name, rule in parameterize(d, DUAL).items()} == {name: ONE for name in graph.params}
    assert parameterize(derive_for(graph, MUON), MUON)["unembed"].lr == Mono.of(width="-1/2")


def test_modula_reference():
    """Modula's per-atom step sizes (`tests/references.py`): its GPT's embed, block and head steps and residual branch
    agree with DUAL's derived lrs and multiplier in width and depth; its plain MLP's 1/L per layer is a recorded
    differing assumption (`KNOWN_DISAGREEMENTS`: the engine has no depth axis for a non-residual stack)."""
    d = derive_for(M.deep_transformer(), DUAL)
    rules = parameterize(d, DUAL)
    roles = {"embed": "embed", "unembed": "output", **{f"W_{s}": "hidden" for s in ("q", "k", "v", "o", "up", "down")}}
    assert {name: rules[name].lr for name in roles} == {name: ref.MODULA_GPT[(role, "dual_step")]
                                                        for name, role in roles.items()}
    assert d.factors["res_attn"] == d.factors["res_mlp"] == ref.MODULA_GPT[("branch", "multiplier")]
    engine = {rule.lr for rule in parameterize(derive_for(M.mlp(depth=4), DUAL), DUAL).values()}
    assert engine == {ONE}           # no depth exponent: a plain MLP has no depth axis
    for role in ("input", "hidden", "output"):
        assert ref.MODULA_MLP[(role, "dual_step")] != ONE and ("MODULA_MLP", role, "dual_step") in ref.KNOWN_DISAGREEMENTS


def test_only_a_resolved_step_executes():
    """The descriptor's kind "auto" knows no norm, so it does not execute (a group built by name would otherwise guess);
    an explicit kind is checked against the parameter's derived one, whose fans and layout it takes."""
    assert not Dual().executable and "dual" not in [t.name for t in executed_transforms()]
    with pytest.raises(UnsupportedMeasurementError):
        Dual().execute(torch.ones(2, 2), {}, 1, (0.9, 0.99), 1e-8)
    geometry = param_geometry(M.mlp())
    with pytest.raises(DerivationError, match="dual columns"):
        Dual(kind="columns").resolved(geometry["W_h1"])
    assert Dual(kind="columns").resolved(geometry["W_in"]) == Dual().resolved(geometry["W_in"])


@pytest.mark.parametrize("kind", ["spectral", "columns", "rows", "sign"])
def test_each_kind_is_degree_zero_with_its_declared_damping(kind):
    """Scaling the gradient (and eps by its declared damping degree) leaves the step unchanged; the step is a
    normalised one (`normalises_after_filter`)."""
    torch.manual_seed(2)
    g = torch.randn(5, 7, dtype=torch.double)
    transform = Dual(kind=kind)
    damping = 0 if transform.damping is None else transform.damping[0].grade.gradient
    assert transform.output.grade.gradient == 0 and transform.normalises_after_filter
    torch.testing.assert_close(transform.execute(7.0 * g, {}, 1, (0.9, 0.99), 1e-6 * 7.0 ** damping),
                               transform.execute(g, {}, 1, (0.9, 0.99), 1e-6))


def _step(kind, g, flipped=False, eps=1e-12):
    return Dual(kind=kind, flipped=flipped, momentum=0.0).execute(g, {}, 1, (0.9, 0.99), eps)


def test_each_kind_takes_a_unit_step_in_its_norm():
    """The executed step has norm 1 in its block's norm (claim `dual_step`): unit-RMS columns, rows of norm
    1 / sqrt(length), the sign, and a scaled Newton-Schulz polar factor (singular values in its band: a 6 x 10 Gaussian's
    smallest is far from 0)."""
    torch.manual_seed(0)
    g = torch.randn(6, 10, dtype=torch.double)
    columns = _step("columns", g)
    torch.testing.assert_close(columns.square().mean(dim=0), torch.ones(10, dtype=torch.double))
    rows = _step("rows", g)
    torch.testing.assert_close(rows.norm(dim=1) * 10 ** 0.5, torch.ones(6, dtype=torch.double))
    assert torch.equal(_step("sign", g), torch.sign(g))
    singular = torch.linalg.svdvals(_step("spectral", g)) / (6 / 10) ** 0.5
    assert singular.min() > 0.68 and singular.max() < 1.21
    for kind in ("columns", "rows", "spectral"):    # a flipped view is the same block stored transposed
        torch.testing.assert_close(_step(kind, g.T, flipped=True), _step(kind, g).T)
    assert all((g * _step(kind, g)).sum() > 0 for kind in ("columns", "rows", "sign", "spectral"))


def _closed_form(kind, flipped, g):
    """Claim `dual_step`'s unit step in its closed form, on the block in (out, in) layout (``g`` transposed if
    flipped)."""
    b = g.T if flipped else g
    out, inn = b.shape
    if kind == "sign":
        step = b.sign()
    elif kind == "columns":
        step = b / b.norm(dim=0) * out ** 0.5
    elif kind == "rows":
        step = b / b.norm(dim=1, keepdim=True) / inn ** 0.5
    else:
        u, _, vh = torch.linalg.svd(b, full_matrices=False)
        step = u @ vh * (out / inn) ** 0.5
    return step.T if flipped else step


@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("kind", ["sign", "columns", "rows", "spectral"])
def test_the_unit_ball_and_the_executed_step_match_the_closed_form(kind, flipped):
    """`Dual.unit_ball()`'s LMO is claim `dual_step`'s closed-form unit step, of unit norm in the ball and pairing with g
    as its dual norm; `Dual.direction` (eps 0) is the closed form for lines and the sign, and for an operator norm
    Newton-Schulz's step: singular values in its band (0.68 to 1.21 of the polar factor's), inside the ball up to the
    band, pairing with g within it of the LMO's."""
    torch.manual_seed(0)
    g = torch.randn(5, 12, dtype=torch.double)
    dual = Dual(kind=kind, flipped=flipped, momentum=0.0)
    ball = dual.unit_ball()
    lmo, step = ball.lmo(g), dual.direction(g, eps=0.0)
    closed = _closed_form(kind, flipped, g)
    torch.testing.assert_close(lmo, closed, rtol=1e-10, atol=1e-10)
    assert ball.norm(lmo).item() == pytest.approx(1, rel=1e-12)
    assert (g * lmo).sum().item() == pytest.approx(ball.dual(g).item(), rel=1e-12)
    if kind != "spectral":
        torch.testing.assert_close(step, closed, rtol=1e-10, atol=1e-10)
        return
    singular = torch.linalg.svdvals(step) / ball.r(*g.shape)
    assert 0.68 < singular.min() and singular.max() < 1.21
    assert ball.norm(step).item() < 1.21
    assert (g * step).sum().item() > 0.68 * (g * lmo).sum().item()


@pytest.mark.parametrize("kind", ["auto", None, "frobenius"])
def test_a_unit_ball_of_an_unknown_norm_kind_raises(kind):
    """`UnitBall.of` has the four kinds (sign, columns, rows, spectral), not a fall-through to a line ball."""
    with pytest.raises(ValueError, match="unit ball of norm kind"):
        UnitBall.of(kind, False)


def test_the_shipped_path_lays_every_kind_out_and_steps_it():
    """`param_groups` + `EngineOptimizer` on a GraphModel: each parameter's update, per unit lr, is its kind's unit
    step (a 1-d bias is one column, a gain entrywise, the lookup per selected column, a matrix spectral)."""
    graph = M.deep_transformer(biases=True)
    d = derive_for(graph, STILL)
    shape = Shape({"vocab": 64, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}, {"width": 2.0, "depth": 1.0}, {"stream": 1})
    model = GraphModel(graph, d, parameterize(d, STILL), shape).double()
    groups = param_groups(model, 1e-3, 1e-12, optimizer=STILL, base_betas=(0.9, 0.99))
    torch.manual_seed(1)
    before = {}
    for group in groups:
        (p,) = group["params"]
        p.grad = torch.randn_like(p)
        if group["name"].startswith("embed"):
            p.grad[:, : p.shape[1] // 2] = 0          # tokens not in the batch
        before[group["name"]] = p.detach().clone()
    EngineOptimizer(groups).step()
    for group in groups:
        (p,) = group["params"]
        step = (before[group["name"]] - p.detach()) / group["lr"]
        kind = group["transform"].kind
        if kind == "sign":
            torch.testing.assert_close(step, torch.sign(p.grad))
        elif group["name"].startswith("embed"):     # the lookup: unit-RMS columns where it has a gradient, else 0
            torch.testing.assert_close(step.square().mean(dim=0), (p.grad.abs().sum(dim=0) > 0).double())
        elif kind == "columns":                     # a bias: one unit-RMS column
            torch.testing.assert_close(step.square().mean(), torch.tensor(1.0, dtype=torch.double))
        else:                                       # the matrix view of its out dims, orthogonalised and scaled
            assert group["out_ndim"] == len(graph.params[group["name"].rsplit("__", 1)[0]].out_dims)
            rows = p.shape[:group["out_ndim"]].numel()
            grad = p.grad.reshape(rows, -1)
            expected = orthogonalise(grad, eps=group["eps"]) * (rows / grad.shape[1]) ** 0.5
            torch.testing.assert_close(step.reshape(rows, -1), expected)


def test_sphere_dual_keeps_the_spectral_and_lookup_matrices_on_their_spheres():
    """Sphere(DUAL) puts the spectral and lookup (columns) matrices on spheres; a step moves them and keeps each at its
    init radius."""
    optimizer = Sphere(DUAL)
    graph = M.mlp()
    d = derive_for(graph, optimizer)
    model = GraphModel(graph, d, parameterize(d, optimizer), Shape({"in": 16, "hidden": 32, "out": 8},
                                                                   {"width": 1.0}, {}))
    opt = EngineOptimizer(param_groups(model, 1e-2, 1e-8, optimizer=optimizer, base_betas=(0.9, 0.99)))
    spheres = [g for g in opt.param_groups if g["sphere"]]
    assert {g["transform"].kind for g in spheres} == {"columns", "spectral"}
    matrices = [p for g in spheres for p in g["params"]]
    before = [p.detach().clone() for p in matrices]
    torch.manual_seed(5)
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    for p, b in zip(matrices, before):
        assert not torch.equal(p, b)
        torch.testing.assert_close(p.norm(), b.norm())


def _unit_step(groups):
    """Each group's single parameter: its update per unit lr after one momentum-free step on a random gradient."""
    torch.manual_seed(3)
    before = []
    for group in groups:
        (p,) = group["params"]
        p.grad = torch.randn_like(p)
        before.append(p.detach().clone())
    EngineOptimizer(groups).step()
    return [(b - group["params"][0].detach()) / group["lr"] for b, group in zip(before, groups)]


def test_the_shipped_path_steps_rows_and_a_transposed_lookup():
    """A shortconv's taps (rows: per channel, norm 1 / sqrt(taps)) and an embedding stored (vocab, d) as nn.Embedding
    does (a flipped lookup: every token's row unit RMS)."""
    graph = conformance_cases()["shortconv"].graph()
    d = derive_for(graph, STILL)
    model = GraphModel(graph, d, parameterize(d, STILL), Shape({"d": 8, "in": 4, "out": 3, "kernel": 4},
                                                              {"width": 1.0}, {})).double()
    groups = [g for g in param_groups(model, 1e-3, 1e-12, optimizer=STILL,
                                      base_betas=(0.9, 0.99)) if g["name"].startswith("conv")]
    (taps,) = _unit_step(groups)
    torch.testing.assert_close(taps.norm(dim=1) * taps.shape[1] ** 0.5, torch.ones(taps.shape[0], dtype=torch.double))
    graph = M.deep_transformer()
    rules = parameterize(derive_for(graph, STILL), STILL)
    table = torch.nn.Parameter(torch.randn(64, 16, dtype=torch.double))
    groups = bridge_param_groups({"embed": table}, rules, {"width": 1.0, "depth": 1.0}, 1e-3, 1e-12, optimizer=STILL,
                                 graph=graph, transposed={"embed"}, base_betas=(0.9, 0.99))
    (rows,) = _unit_step(groups)
    torch.testing.assert_close(rows.square().mean(dim=1), torch.ones(64, dtype=torch.double))


CROSSOVER = ("a crossover of the case's own sizes: at 4-16 heads the output change is still below its width-independent "
             "exponent, and settles to it by 64-256 heads (`test_grouped_heads_crossover_settles_to_the_engines_"
             "exponent`, findings 2026-10-23)")
# the deviations DUAL adds to a case's own (`Primitive.conformance_case`, measured under Adam and Muon): (kind, axis,
# quantity, name) -> its cap, measured, not derived (tests/known_misses.py)
CROSSOVER_CAPS = listed("dual crossover caps")
# the finite-size allowance of a slope far past its crossover: W_o's output change over 64-256 heads keeps a residual
# subleading term
SETTLED_SIZES = 0.1


def _exempt(d, graph, axis: str, ratios) -> set:
    """The rows a run leaves without an exponent: displacements and own changes whose first step crosses a crossover
    inside ``ratios`` (`first_step_crossed`), and first-step rows resting on a count no one step shows
    (`first_step_unverified`)."""
    return first_step_crossed(d, DUAL, axis, ratios) | first_step_unverified(d, DUAL, graph)


def _clean_shape(graph, kwargs: dict, axis: str, ratios) -> dict:
    """The run's batch and sequence halved (the batch first) until its first step reads no exempt row (`_exempt`)."""
    batch, seq = kwargs.get("batch", 4), kwargs.get("seq", 16)
    while batch * seq > 1:
        batch, seq = (batch // 2, seq) if batch > 1 else (batch, seq // 2)
        at = validate.at_measurement(graph, kwargs.get("base"), kwargs.get("base_depth", {}), batch=batch, seq=seq)
        if not _exempt(derive_for(at, DUAL), graph, axis, ratios):
            return {**kwargs, "batch": batch, "seq": seq}
    raise AssertionError(f"no batch and sequence below the run's reads no exempt row along {axis}")


@pytest.mark.parametrize("kind", ["depth_read", "shortconv", "pool", "sink_softmax", "grouped"])
def test_dual_conformance_on_the_vector_and_stacked_parameter_cases(kind, monkeypatch):
    """The rows, sign, columns and stacked kinds measured across widths on the shipped path (`Primitive.conformance_case`):
    every tensor's forward, gradient and per-step change has the engine's exponent under DUAL (the case's allowance and
    deviations, open on their side) and DUAL's own deviations (`CROSSOVER_CAPS`, within their caps), which must be
    seen in its runs. The only rows without an exponent are the run's exempt ones (`_exempt`), and the damped rows whose
    step crosses (`damped_crossed`) or whose eps an upper-only gradient sizes; a control run at fewer tokens per step,
    where none is exempt (`_clean_shape`), measures the exempt rows and they pass."""
    case = conformance_cases()[kind]
    own = tuple(Deviation(quantity, name, UPPER, CROSSOVER, axis=axis, cap=cap)
                for (listed_kind, axis, quantity, name), cap in CROSSOVER_CAPS.items() if listed_kind == kind)
    derived, derive = [], validate.derive_for

    def record(*args, **kwargs):        # the derivation each run compares with
        derived.append(derive(*args, **kwargs))
        return derived[-1]
    monkeypatch.setattr(validate, "derive_for", record)

    def run(kwargs: dict) -> tuple:
        before = len(derived)
        checks = expect(conformance(case.graph(), DUAL, axis, **kwargs), case.deviations() + own, axis)
        assert len(derived) == before + 1       # the one derivation this run compares with
        return derived[-1], checks
    runs = []
    for axis in case.axes:
        ratios = dict(case.kwargs).get("ratios", validate.DEFAULT_RATIOS)
        d, checks = run(dict(case.kwargs))
        runs.append(checks)
        exempt = _exempt(d, case.graph(), axis, ratios)
        open_rows = {(c.quantity, c.name): c.undetermined for c in runs[-1] if c.undetermined is not None}
        assert {key for key in open_rows if key[0] != "damped"} == exempt
        # a damped row is open where its step crosses, or where its eps is sized on an upper-only gradient (`_checks`)
        crossed = damped_crossed(d, DUAL, axis, ratios)
        assert crossed <= open_rows.keys() and all(key in crossed or why.startswith(UPPER_ONLY_EPS)
                                                   for key, why in open_rows.items() if key[0] == "damped")
        assert off([c for c in runs[-1] if c.undetermined is None], case.allowance) == []
        if exempt:
            control_d, control = run(_clean_shape(case.graph(), dict(case.kwargs), axis, ratios))
            assert not _exempt(control_d, case.graph(), axis, ratios)
            rows = [c for c in control if (c.quantity, c.name) in exempt]
            assert {(c.quantity, c.name) for c in rows} == exempt and off(rows, case.allowance) == []
    assert stale(runs, own, case.allowance) == []


def test_grouped_heads_crossover_settles_to_the_engines_exponent():
    """The grouped crossover settles: from 64 to 256 heads W_o's output change has the engine's exponent
    (0) within SETTLED_SIZES."""
    case = conformance_cases()["grouped"]
    kwargs = {**dict(case.kwargs), "ratios": (16, 32, 64)}
    (check,) = [c for c in conformance(case.graph(), DUAL, "groups", **kwargs) if (c.quantity, c.name) == ("delta", "W_o")]
    assert off([check], SETTLED_SIZES) == [], check


SLOW_MOMENTUM = ([pytest.param(Orthogonal(memory_class="slow", form=form), id=f"muon-{form.value}")
                  for form in Momentum] +
                 [pytest.param(Dual(kind=kind, memory_class="slow"), id=f"dual-{kind}")
                  for kind in ("spectral", "columns", "rows", "sign")])


@pytest.mark.parametrize("transform", SLOW_MOMENTUM)
@pytest.mark.parametrize("betas", [(0.9, 0.99), (0.5, 0.99)])
def test_slow_memory_executes_and_declares_the_emitted_beta1(transform, betas):
    """Slow memory runs the momentum at beta1 (not the fixed ``momentum``), and declares that filter."""
    torch.manual_seed(3)
    gradients = [torch.randn(4, 6, dtype=torch.double) for _ in range(3)]
    state, expected = {}, {}
    for g in gradients:
        got = transform.filtered(g, state, betas)
        want = transform.form.step(g, expected, betas[0]) if isinstance(transform, Orthogonal) \
            else Orthogonal().form.step(g, expected, betas[0])
        torch.testing.assert_close(got, want)
    filter_ = transform.momentum_filter(betas)
    assert [rate for _, rate in filter_.tails] == [betas[0]]
    fixed = Dual(kind="sign") if isinstance(transform, Dual) else Orthogonal()
    assert [rate for _, rate in fixed.momentum_filter(betas).tails] == [fixed.momentum]


def test_slow_muon_and_slow_dual_derive_from_their_executed_beta1():
    """The executed momentum is geometric in beta1, so its leading sum is positive (checked directly: `schedule` skips
    for Dual(sign)): slow Muon and every slow Dual kind derive (they were refused, or derived from a filter that never
    ran)."""
    scale = TrainingScale.noise_dominated(duration_exponent=None)
    for transform in (param.values[0] for param in SLOW_MOMENTUM):
        filt = transform.step_scale_filter(Gaps.betas())
        report = core.filter_report((Mono.of(batch=1, tokens=-1),) * 2, None, filt)
        assert report.total[0] == "pos"
        rule = ref.at_matched_horizon(transform_rule_data(transform), scale)
        assert rule.lr == Mono.of(batch=1, tokens=-1) and rule.one_minus_beta1 == Mono.of(batch=1, tokens=-1)
        assert rule.weight_decay == Mono()


def test_a_slow_dual_checks_its_memory_like_muon():
    with pytest.raises(ValueError, match="hybrid"):
        Dual(memory_class="hybrid")


@pytest.mark.parametrize("make", [lambda **k: Orthogonal(**k), lambda **k: Dual(kind="sign", **k)], ids=["muon", "dual"])
def test_slow_memory_refuses_an_explicit_momentum(make):
    """Slow memory runs the emitted beta1, so a momentum other than the fixed default is refused, not ignored."""
    with pytest.raises(ValueError, match="momentum applies to fixed memory only"):
        make(memory_class="slow", momentum=0.9)
    assert make(memory_class="fixed", momentum=0.9).momentum == 0.9


def test_engine_optimizer_refuses_a_momentum_for_slow_muon():
    group = {"optimizer": Chain(Orthogonal(memory_class="slow")), "params": [torch.nn.Parameter(torch.randn(4, 6))], "transform": Orthogonal(memory_class="slow"),
             "betas": (0.9, 0.99), "lr": 0.01, "eps": 1e-8}
    with pytest.raises(ValueError, match="momentum applies to fixed memory only"):
        EngineOptimizer([group], momentum=0.9)
    fixed = Orthogonal(memory_class="fixed")
    EngineOptimizer([dict(group, optimizer=Chain(fixed), transform=fixed)], momentum=0.9)


def test_a_max_of_uses_step_damps_quantities_of_its_own_records():
    """A max of uses' norms steps its governing uses' rule, so what its eps is added to are nodes of its recorded step
    (a trained derivation reads them there), on one group of uses or on disjoint slices, and the executed step records
    its damping uses on those very nodes."""
    graph = M.deep_transformer(tied=True)
    d = derive_for(graph, DUAL)
    parameterize(d, DUAL, training=TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2)))
    tied = Dual().resolved(param_geometry(graph)["embed"])
    halves = tuple(ParamNorm("columns", f"half {i}", slice=(Fraction(i, 2), Fraction(i + 1, 2)), governs=True)
                   for i in range(2))
    for transform, shape in ((tied, (2, 5)), (Dual(kind="columns", uses=halves), (1, 6))):
        assert transform.uses and transform.damping
        transform.output.without(transform.damping)
        weight = torch.nn.Parameter(torch.randn(*shape, dtype=torch.double))
        opt = EngineOptimizer([{"optimizer": Chain(transform), "params": [weight], "transform": transform,
                                "betas": (0.9, 0.99), "eps": 1e-3, "lr": 1e-3}], record_damping=True)
        weight.grad = torch.randn(*shape, dtype=torch.double)
        opt.step()
        assert len(opt.damped[weight]) == len(transform.damping) and all(opt.damped[weight])
