"""The frontier models' update normalisations as optimizer-calculus transforms (`tensor_engine/update_norms.py`):
update-RMS matching (`UnitRMS`), the Sinkhorn-balanced update (`Balanced`), and QK-Clip (`score_clip.ScoreClip`,
`update_norms.clip_factor`): their rules, their execution against the closed forms, and the engine's view of them.

"""
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine.errors import DerivationError
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import Mono, TrainingScale, derive_for, parameterize
from tensor_engine.assumptions import Assumptions, ExactRank, Structure
from tensor_engine.calculus import (ADAM, FULL_RANK_GRADIENT, MUON, RANK_ONE_GRADIENT, SHARED_DAMPING, Chain,
                                    Elementwise, OneUseDirection, Identity, Orthogonal, executed_transforms,
                                    read_rank, transform_named, transform_rule_data, with_settings)
from tensor_engine.claims import update_norms as update_norm_claims
from tensor_engine.claims.update_norms import BALANCED_DIAGONAL, BALANCED_RANK_ONE_SIGN
from tensor_engine.geometry import DEEPSEEK_V41, MOONLIGHT, PRESETS
from tensor_engine.exponents import mono_max
from tensor_engine.graph import Graph
from tensor_engine.linear_filter import Filter
from tensor_engine.param_geometry import param_geometry
from tensor_engine.rules import update_gains
from tensor_engine.sde import schedule
from tensor_engine import use_limit
from tensor_engine.step_constants import GradientLaw, Stat, dense_columns
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS, EngineOptimizer
from tensor_engine.update_norms import (ADAMUON, BALANCED_POSITION_SUM, BLOCK_MOMENTS_COMPARABLE, CLIP_AS_MULTIPLIER,
                                        DENSE_RANK_ONE_FACTOR, ENTRY_MOMENTS_SPREAD, ENTRY_REWEIGHT_ALIGNED, NORMUON,
                                        NORMUON_STEP, SIGN_RANK_ONE_STEP, SIGN_TERM_COUNT,
                                        SIGN_SHARED_INPUT, Balanced, Clipped, PostSecondMoment, SignOrthogonal, UnitRMS,
                                        clip_factor, score_clip_factors)
from tests import bands
from tests.patching import patch_claim, with_constants, without_facts
from tests.rank_counts import with_base_counts

from tensor_engine.model_zoo.models import deep_transformer

MATCHED_SCALE = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))    # the matched horizon

BETAS = (0.9, 0.99)    # a param group's (no first step these tests take reads them)

F = Fraction
n = Mono.of(width=1)
ONE = Mono()
MUON_RMS = Chain(UnitRMS())
BALANCED = Chain(Balanced(rank="auto"))
NORMUON_ONE = Chain(with_settings(NORMUON_STEP, rank="one"), "normuon_rank_one")


def mlp(positions=ONE, uses=None, encoding="one_hot"):
    """Fixed input (``encoding``) -> two hidden layers (width) -> fixed output with declared hard uses and P_eff."""
    g = Graph(uses=positions if uses is None else uses, positions=positions)
    d_in, h, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    x = g.act(g.linear(g.input("x", d_in, encoding), h, "W_in"), "relu", name="h0")
    x = g.act(g.linear(x, h, "W_h1"), "relu", name="h1")
    g.loss(g.linear(x, d_out, "W_out"))
    return g


def counted(graph, base_uses=4):
    """``graph`` (`mlp`) at base sizes in = out = 8, hidden = 64, each use counted ``base_uses`` at the base."""
    return with_base_counts(graph, {"in": 8, "hidden": 64, "out": 8}, base_uses)


def lrs(graph, opt):
    rules = parameterize(derive_for(graph, opt, init_independent_of=("depth",)), opt)
    return {k: r.lr for k, r in rules.items()}


# ----- UnitRMS: rules ------------------------------------------------------------------------------------------------

def test_rms_matched_muon_lr_is_muons_divided_by_sqrt_max_fan():
    """The published RMS matching (gamma sqrt(max(n, m)) NS) is Muon with its lr rescaled per shape: the engine's lr is
    Muon's times max(fan_in, fan_out)^-1/2. Along width: input matrix 1, hidden n^-1/2, readout n^-1 (Adam: 1, n^-1,
    n^-1 with O(1) positions per step; 1, n^-1/2, n^-1/2 once the positions outgrow the width)."""
    for pos in (ONE, n):
        graph = mlp(pos)
        muon, rms, adam = lrs(graph, MUON), lrs(graph, MUON_RMS), lrs(graph, ADAM)
        for name, p in graph.params.items():
            assert rms[name] == muon[name] - p.fan_in.max(p.fan_out) / 2, (pos, name)
        assert (rms["W_in"], rms["W_h1"], rms["W_out"]) == (ONE, n * F(-1, 2), -n)
        expected_adam = (ONE, -n, -n) if pos == ONE else (ONE, n * F(-1, 2), n * F(-1, 2))
        assert (adam["W_in"], adam["W_h1"], adam["W_out"]) == expected_adam
    # eps tracks the inner transform's damped quantity (Muon's ||G||_F), unchanged by the rescaling
    graph = mlp()
    eps = lambda opt: {k: r.eps for k, r in parameterize(derive_for(graph, opt), opt).items()}  # noqa: E731
    assert eps(MUON_RMS) == eps(MUON)


def test_published_shape_normalisation_keeps_muons_rank_invariance_actual_does_not():
    """By shape, rank one and full rank give the same lr (Muon's invariance, a fixed per-shape rescaling); by the
    actual RMS the entries are pinned while the action's gain moves with the rank: the hidden lr differs by n^1/2."""
    graph = mlp()
    full, one = lrs(graph, MUON_RMS), lrs(graph, Chain(UnitRMS(Orthogonal(rank="one"))))
    assert full == one
    actual_full = lrs(graph, Chain(UnitRMS(by="actual")))
    actual_one = lrs(graph, Chain(UnitRMS(Orthogonal(rank="one"), by="actual")))
    assert actual_full["W_h1"] == n * F(-1, 2) and actual_one["W_h1"] == -n
    assert UnitRMS().assumes == Orthogonal().assumes
    assert UnitRMS(Orthogonal(rank="one")).assumes == Orthogonal(rank="one").assumes


def test_unit_rms_settings_and_registry():
    assert transform_named("muon_rms") == UnitRMS() and "balanced" in [t.name for t in executed_transforms()]
    assert transform_named("muon_rms", gamma=0.18, momentum=0.9) == UnitRMS(Orthogonal(momentum=0.9), 0.18)
    assert UnitRMS().vectors() == Elementwise(memory_class="fixed") and UnitRMS().transposed() == UnitRMS()
    assert not UnitRMS(Elementwise()).executable
    assert UnitRMS(Elementwise(memory_class="fixed"), by="actual").executable
    with pytest.raises(ValueError, match="incompatible memory classes slow, fixed"):
        UnitRMS(Elementwise(), by="actual")     # the measured RMS normalises after the filter: fixed memory
    with pytest.raises(ValueError, match="by="):
        UnitRMS(by="frobenius")


@pytest.mark.parametrize("inner,normalised", [(Elementwise(memory_class="hybrid"), True), (Orthogonal(), False)])
def test_unit_rms_rule_data_keeps_the_inners_second_moment(inner, normalised):
    """The batch / duration rule reads the wrapped transform's running second moment (hybrid memory needs one)."""
    data = transform_rule_data(UnitRMS(inner))
    assert data.second_moment_sized is normalised and data.memory_class == transform_rule_data(inner).memory_class
    if normalised:
        assert schedule(UnitRMS(inner), MATCHED_SCALE).one_minus_beta2 == Mono.of(batch=1, tokens=-1)


def test_unit_rms_by_actual_renormalises_so_the_inners_second_moment_does_not_size_the_step():
    inner = Elementwise(memory_class="fixed")
    assert transform_rule_data(UnitRMS(inner)).second_moment_sized
    assert not transform_rule_data(UnitRMS(inner, by="actual")).second_moment_sized


# ----- UnitRMS: execution ----------------------------------------------------------------------------------------------

def test_executed_rms_matching_is_the_published_formula():
    """gamma sqrt(max(n, m)) NS(Nesterov momentum): Moonlight / Kimi K2 (0.2) and DeepSeek-V4 (0.18)."""
    gen = torch.Generator().manual_seed(0)
    for shape, gamma in (((48, 80), 0.2), ((96, 32), 0.18)):
        state_a, state_b = {}, {}
        for t in (1, 2, 3):
            g = torch.randn(*shape, generator=gen)
            u = UnitRMS(gamma=gamma).execute(g, state_a, t, (0.9, 0.99), 1e-7)
            ref = gamma * math.sqrt(max(shape)) * Orthogonal().execute(g, state_b, t, (0.9, 0.99), 1e-7)
            assert torch.allclose(u, ref, atol=1e-6)
        # a full-rank gradient: entry RMS gamma, up to Newton-Schulz's approximate unit singular values
        assert 0.6 * gamma < u.pow(2).mean().sqrt().item() < 1.25 * gamma


def test_unit_rms_block_constant_matches_exact_random_orthogonal_updates():
    """The closed form gamma sqrt(max(rows, cols)) gives RMS gamma on every full-rank orthogonal block."""
    gen = torch.Generator().manual_seed(17)
    blocks, rows, cols, gamma = 5, 7, 11, 0.2
    updates = []
    for _ in range(blocks):
        q, _ = torch.linalg.qr(torch.randn(cols, rows, generator=gen))
        updates.append(q.T)
    coefficient = gamma / Orthogonal().full_rank_rms(rows, cols)
    normalised = torch.stack(updates) * coefficient
    assert normalised.square().mean(dim=(-2, -1)).sqrt().tolist() == pytest.approx([gamma] * blocks, rel=1e-6)


def test_block_unit_rms_assignment_refines_moonlight_structurally():
    g = Graph()
    d = g.dim("d", width=1)
    heads = g.dim("heads", width=1)
    head_dim = g.dim("head_dim")
    x = g.input("x", d)
    g.grouped(x, heads, head_dim, "blocks")
    hidden = g.act(g.linear(x, d, "input_matrix"), "relu")
    g.linear(hidden, d, "matrix")
    geometry = param_geometry(g)
    optimizer = PRESETS["block_unit_rms"].optimizer
    assert isinstance(optimizer.transform_for(g.params["blocks"], geometry["blocks"]), UnitRMS)
    assert isinstance(optimizer.transform_for(g.params["matrix"], geometry["matrix"]), UnitRMS)


def test_kimi_k3_block_vs_full_unit_rms_factor():
    """K3's released dimensions make a full-projection maximum fan sqrt(12/7) larger than a head block's."""
    from tests.references import KIMI_K3_PER_HEAD_MUON
    shape = KIMI_K3_PER_HEAD_MUON
    orthogonal = Orthogonal()
    block_rms = orthogonal.full_rank_rms(shape["head_dim"], shape["model_dim"])
    full_rms = orthogonal.full_rank_rms(shape["heads"] * shape["head_dim"], shape["model_dim"])
    factor = block_rms / full_rms
    assert factor == pytest.approx(math.sqrt(12 / 7))


def test_rms_matching_uses_each_stacked_members_shape():
    """A stack is a collection of independent transform domains: each block is orthogonalised and multiplied by
    gamma sqrt(max(rows, cols)), rather than treating the members times rows as one full-matrix fan-out."""
    from tensor_engine.torch_optim import EngineOptimizer

    gen = torch.Generator().manual_seed(4)
    members, rows, cols, gamma = 5, 7, 11, 0.2
    gradient = torch.randn(members, rows, cols, generator=gen)
    weight = torch.nn.Parameter(torch.zeros_like(gradient))
    weight.grad = gradient.clone()
    optimizer = EngineOptimizer([{"optimizer": Chain(UnitRMS(gamma=gamma)), "betas": (0.9, 0.99),
        "params": [weight], "lr": 1.0, "eps": DEFAULT_EPS, "transform": UnitRMS(gamma=gamma),
        "group_ndim": 1, "out_ndim": 1,
    }])
    optimizer.step()

    expected = torch.stack([
        gamma * math.sqrt(max(rows, cols)) * Orthogonal().execute(block, {}, 1, (0.9, 0.99), 1e-7)
        for block in gradient
    ])
    assert torch.allclose(-weight, expected, atol=1e-6)
    flattened_scale = gamma * math.sqrt(max(members * rows, cols))
    assert not torch.allclose(-weight, expected * flattened_scale / (gamma * math.sqrt(max(rows, cols))))


def test_block_unit_rms_graph_groups_execute_each_member_separately():
    """The graph bridge preserves `Param.group_dims`, so the optimizer transforms each member as its own matrix."""
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    from tensor_engine.torch_optim import EngineOptimizer

    graph = Graph()
    members = graph.dim("members", groups=1)
    rows = graph.dim("rows")
    cols = graph.dim("cols")
    graph.loss(graph.grouped(graph.input("x", cols, encoding="dense"), members, rows, "W"), CROSS_ENTROPY)
    optimizer = PRESETS["block_unit_rms"].optimizer
    derivation = derive_for(graph, optimizer)
    rules = parameterize(derivation, optimizer)
    sizes = {"members": 3, "rows": 4, "cols": 5}
    model = GraphModel(graph, derivation, rules, Shape(sizes, {"groups": 1.0}, {}))
    weight = model.params["W__0"]
    gradient = torch.randn(weight.shape, generator=torch.Generator().manual_seed(23))
    weight.grad = gradient.clone()
    groups = param_groups(model, 1.0, 1e-7, optimizer=optimizer, base_betas=(0.9, 0.99))
    group = next(group for group in groups if group["name"] == "W__0")
    before = weight.detach().clone()
    EngineOptimizer(groups).step()

    expected = torch.stack([
        0.2 / Orthogonal().full_rank_rms(sizes["rows"], sizes["cols"])
        * Orthogonal().execute(member, {}, 1, (0.9, 0.99), 1e-7)
        for member in gradient
    ])
    assert group["group_ndim"] == 1
    assert torch.allclose(before - weight, expected, atol=1e-6)
    flattened = 0.2 / Orthogonal().full_rank_rms(sizes["members"] * sizes["rows"], sizes["cols"])
    assert not torch.allclose(before - weight, expected * flattened
                              * Orthogonal().full_rank_rms(sizes["rows"], sizes["cols"]) / 0.2)


def test_rank_one_gradient_rms_by_shape_and_by_actual():
    """A rank-one gradient: by shape the step's RMS is gamma / sqrt(min(n, m)) times the executed Newton-Schulz's
    singular value (claims.ORTHOGONAL_FULL_RANK_RMS at r = 1; the quintic leaves a lone singular value at p^5(1) ~ 0.70,
    `claims.SPECTRAL_ENTRY_SCALE`'s band), by the actual RMS exactly gamma."""
    from tensor_engine.newton_schulz import newton_schulz_polynomial
    gen = torch.Generator().manual_seed(1)
    rows, cols = 64, 256
    g = torch.outer(torch.randn(rows, generator=gen), torch.randn(cols, generator=gen))
    shape = UnitRMS().execute(g, {}, 1, (0.9, 0.99), 1e-7).pow(2).mean().sqrt().item()
    actual = UnitRMS(by="actual").execute(g, {}, 1, (0.9, 0.99), 1e-7).pow(2).mean().sqrt().item()
    assert shape == pytest.approx(0.2 / math.sqrt(rows) * newton_schulz_polynomial(1.0), rel=1e-3)
    assert actual == pytest.approx(0.2, rel=1e-5)


@pytest.mark.parametrize("transform", [UnitRMS(Identity(memory_class="fixed"), by="actual"), Balanced()],
                         ids=["unit_rms_actual", "balanced"])
def test_a_normalised_step_is_exactly_degree_zero_down_to_tiny_gradients(transform):
    """Regression: the step's normalisation has no absolute floor above the dtype's smallest normal, so a gradient
    2^-110 (~1e-33) times smaller gives the identical step (its RMS below 1e-30, its rows' norms on both sides)."""
    gen = torch.Generator().manual_seed(0)
    g = torch.randn(7, 8, generator=gen, dtype=torch.float64) * torch.logspace(-3, 3, 7, dtype=torch.float64)[:, None]
    big, tiny = (transform.execute(g * scale, {}, 1, BETAS, 1e-8) for scale in (1.0, 2.0 ** -110))
    assert torch.equal(big, tiny)


def test_engine_optimizer_momentum_reaches_the_wrapped_transform():
    from tensor_engine.torch_optim import EngineOptimizer
    w = torch.nn.Parameter(torch.randn(4, 3))
    opt = EngineOptimizer([{"optimizer": Chain(UnitRMS()), "betas": (0.9, 0.99), "params": [w], "lr": 0.1, "eps": DEFAULT_EPS,
                           "transform": UnitRMS()}], momentum=0.5)
    assert opt.param_groups[0]["transform"] == UnitRMS(Orthogonal(momentum=0.5))


# ----- Balanced: rules -----------------------------------------------------------------------------------------------

def test_balanced_rules_are_a_position_sum_like_adams():
    """Entries O(1) (claims.BALANCED_UNIT_ROWS), no eps; on more than one term per step the action is a normalised sum
    over positions (`BALANCED_POSITION_SUM`): every matrix's lr is Adam's sign step's, at fixed positions and at
    positions ~ width, with the uses below and above the fans, and with the fixed fan-out above the base width, where
    the readout reads full rank in the limit and its lr is the sign gain's."""
    default = Balanced()
    assert (default.rank, default.cap, default.structure, default.assumes) == (
        "full", None, Structure.SIGN, (BALANCED_POSITION_SUM,))
    assert Balanced(rank="one").assumes == (RANK_ONE_GRADIENT, DENSE_RANK_ONE_FACTOR)
    one_pass = Balanced(rank="one", iterations=1)      # the sign fact is proved for three normalisations or more
    assert (one_pass.structure, one_pass.cap, one_pass.assumes) == (Structure.FLAT, ONE, (RANK_ONE_GRADIENT,))
    assert Balanced(tau=0, iterations=1).one_use_direction is None
    for sizes, uses in (({"in": 32, "hidden": 64, "out": 8}, 16), ({"in": 8, "hidden": 64, "out": 8}, 4096),
                        ({"in": 8, "hidden": 64, "out": 512}, 4096)):
        for pos in (ONE, n):
            graph = with_base_counts(mlp(pos), sizes, uses)
            rules = parameterize(derive_for(graph, BALANCED), BALANCED)
            assert all(r.eps is None for r in rules.values())
            assert lrs(graph, BALANCED) == lrs(graph, ADAM), (sizes, uses, pos)
    graph = with_base_counts(mlp(), {"in": 1024, "hidden": 64, "out": 512}, 4096)     # no input-set cap
    head = param_geometry(graph)["W_out"]
    assert read_rank(head, Balanced()).rank == "full"      # the fans are r in the limit (`calculus.read_rank`)
    assert lrs(graph, BALANCED)["W_out"] == -mono_max(update_gains(head.read_fan_in, head.fan_out, Structure.SIGN,
                                                                   rank=None))


def test_balanced_auto_reads_rank_one_only_for_one_exact_term_without_momentum():
    """"auto" reads "one" at one use per step without momentum (its lag response: G alone), else "full"; unknown base
    counts refuse the reading."""
    geometry = param_geometry(counted(mlp(), 1))["W_h1"]
    several = param_geometry(counted(mlp(), 4))["W_h1"]
    assert Balanced(rank="auto", momentum=0).resolved(geometry).rank == "one"
    for counted_geometry in (geometry, several):
        resolved = Balanced(rank="auto").resolved(counted_geometry)
        assert (resolved.rank, resolved.cap, resolved.structure) == ("full", None, Structure.SIGN)
    assert Balanced(rank="auto", momentum=0).resolved(several).rank == "full"
    with pytest.raises(DerivationError, match="unknown base"):
        Balanced(rank="auto").resolved(param_geometry(mlp())["W_h1"])


def test_balanced_rules_read_their_proved_facts(monkeypatch):
    """The rank-one structure is `step_rank_at_most_gradient_rank` (a rank-one update) or, from three normalisations,
    `rank_one_step_is_sign_outer_product` (aligned, and the first step on a one-use gradient a sign step, its declared
    one-use direction at tau = 0): without a fact the rule does not assume what it proves (the first step is read in
    the uses' width limit, `use_limit.balanced_step`; without both, rank one reads as a position sum)."""
    one = Balanced(rank="one")
    x = Stat(1.0)
    one_use = GradientLaw(16, dense_columns(16, 1, x), 1.0, Stat(0.1), 1.0, True, x)
    assert (one.cap, one.structure, one.assumes) == (ONE, Structure.ALIGNED, (RANK_ONE_GRADIENT, DENSE_RANK_ONE_FACTOR))
    assert Balanced().first_step(one_use, BETAS) == Elementwise().first_step(one_use, BETAS)
    assert Balanced(tau=0).one_use_direction is OneUseDirection.SIGN
    patch_claim(monkeypatch, update_norm_claims, "BALANCED_RANK_ONE_SIGN",
                without_facts(BALANCED_RANK_ONE_SIGN, "rank_one_step_is_sign_outer_product"))
    assert (one.cap, one.structure, one.assumes) == (ONE, Structure.FLAT, (RANK_ONE_GRADIENT,))
    gain, size = use_limit.balanced_step([(1, np.eye(1), np.eye(1))], np.ones(16), np.ones(16), 11, Balanced().tau)
    step = Balanced().first_step(one_use, BETAS)
    assert (step.gain, step.fro) == (pytest.approx(0.1 * gain, rel=1e-12), pytest.approx(size, rel=1e-12))
    assert Balanced(tau=0).one_use_direction is None
    patch_claim(monkeypatch, update_norm_claims, "BALANCED_DIAGONAL",
                without_facts(BALANCED_DIAGONAL, "step_rank_at_most_gradient_rank"))
    assert (one.cap, one.structure, one.assumes) == (None, Structure.SIGN, (RANK_ONE_GRADIENT, BALANCED_POSITION_SUM))
    assert Balanced().cap is None


def test_balanced_reads_its_sign_iterations_from_the_claim(monkeypatch):
    """The sign outer product holds from claim `balanced_rank_one_sign`'s ``sign_iterations`` normalisations on."""
    one = Balanced(rank="one", iterations=3)
    assert BALANCED_RANK_ONE_SIGN.value("sign_iterations") == 3 and one.structure == Structure.ALIGNED
    patch_claim(monkeypatch, update_norm_claims, "BALANCED_RANK_ONE_SIGN",
                with_constants(BALANCED_RANK_ONE_SIGN, sign_iterations=5))
    assert (one.structure, one.assumes) == (Structure.FLAT, (RANK_ONE_GRADIENT,))


@pytest.mark.parametrize("graph", [mlp(), deep_transformer()], ids=["mlp", "deep_transformer"])
def test_balanced_rank_one_coefficients_do_not_depend_on_reaching_the_sign_outer_product(graph):
    """One normalisation leaves sign(a) (b / RMS b)^T, rank one, read flat with cap 1, whose gain fan_in is the aligned
    one (`rules.update_gains`, claims.FLAT_UPDATE_ACTION): every coefficient (multiplier, init std, lr, eps, weight
    decay, betas, exposure) equals the sign outer product's; only what they rest on (`Rule.assumes`) differs."""
    import dataclasses
    rules = {k: parameterize(derive_for(graph, opt), opt)
             for k, opt in ((k, Chain(Balanced(rank="one", iterations=k))) for k in (1, 3))}
    assert Balanced(rank="one", iterations=1).structure == Structure.FLAT
    assert rules[1].keys() == rules[3].keys()
    for name, rule in rules[1].items():
        assert dataclasses.replace(rule, assumes=()) == dataclasses.replace(rules[3][name], assumes=()), name
    assert any(rule.assumes != rules[3][name].assumes for name, rule in rules[1].items())


def test_balanced_settings_validation_and_sides():
    assert Balanced().transposed() == Balanced(side="out") and Balanced(side="out").transposed() == Balanced()
    assert Balanced().vectors() == Elementwise(memory_class="fixed")
    for bad in (dict(iterations=4), dict(side="rows"), dict(rank="many"), dict(rank=Mono.of(width=-1)),
                dict(rank=n), dict(rank=ExactRank(n))):
        with pytest.raises(ValueError):
            Balanced(**bad)


@pytest.mark.parametrize("side", ["in", "out"])
def test_balanced_rank_one_dilution_follows_the_last_normalised_side_and_the_tau_mask(side):
    """`DENSE_RANK_ONE_FACTOR` on the executed step of a rank-one a b^T: a zero of the factor along the last-normalised
    side (b for "in", a for "out") leaves unit RMS (sqrt(n / n_b) sign(a) sign(b)^T), while an entry of the other factor
    below tau x its mean masks a row and dilutes the step's mean square to kept / m."""
    last, other = (torch.tensor([1.0, 2.0, -1.0]), torch.tensor([1.0, -2.0, 0.5, 3.0]))
    last, other = (last, other) if side == "in" else (other, last)

    def step(last, other):
        a, b = (other, last) if side == "in" else (last, other)
        return Balanced.balance(torch.outer(a, b), side=side), torch.outer(torch.sign(a), torch.sign(b))

    sparse = last.clone()
    sparse[1] = 0.0
    out, sign = step(sparse, other)
    assert torch.allclose(out, math.sqrt(last.numel() / (last.numel() - 1)) * sign)
    assert out.pow(2).mean().item() == pytest.approx(1.0)
    tiny = other.clone()
    tiny[1] = 1e-6
    out, sign = step(last, tiny)
    keep = torch.ones_like(other)
    keep[1] = 0.0
    assert torch.allclose(out, sign * (keep[:, None] if side == "in" else keep[None, :]))
    assert out.pow(2).mean().item() == pytest.approx((other.numel() - 1) / other.numel())


# ----- Balanced: execution and its step correlation -------------------------------------------------------------------------

def test_executed_balanced_momentum_is_its_stated_filter():
    """The executed Nesterov EMA is the filter h_0 = 1 - b^2, h_k = b (1 - b) b^k (`Balanced.momentum_filter`): fed an
    impulse, the balanced argument is that filter (checked through a 1 x 1 matrix, where balancing is a sign)."""
    b = 0.8
    filt = Balanced(momentum=b).momentum_filter((0.9, 0.99))
    state, out = {}, []
    for t in range(6):
        g = torch.tensor([[1.0 if t == 0 else 0.0]])
        Balanced(momentum=b, tau=0.0, iterations=1).execute(g, state, t + 1, (0.9, 0.99), 1e-8)
        out.append(b * state["m"].item() + (1 - b) * g.item())
    assert out == pytest.approx([1 - b * b] + [b * (1 - b) * b ** k for k in range(1, 6)])
    assert out == pytest.approx(list(filt(np.arange(6))))


def test_balanced_correlation_map_is_nearly_linear():
    """On Gaussian noise the balancing is a near-scalar normalisation: the stated (linear) map is within ~1e-2 of the
    executed one, measured from its stateless step (`step_correlation.measured_map`)."""
    from tensor_engine.step_correlation import measured_map
    f = measured_map(Balanced(), 32, 48).refine(3e-3)
    for rho in (0.3, 0.6, 0.9):
        assert abs(f(rho) - rho) < 0.02


def test_balanced_on_a_stored_transposed_table_normalises_its_rows():
    """nn.Embedding stores (vocab, d): the engine's (d, vocab) side "out" becomes "in" on the stored rows, so every
    token row has unit RMS, as DeepSeek-V4.1-Flash normalises it."""
    from tensor_engine.torch_bridge import _stored_update_config
    graph = deep_transformer(modern=True)
    geometry = param_geometry(graph)
    config = _stored_update_config(DEEPSEEK_V41, graph.params["embed"], geometry["embed"], "out", transposed=True)
    assert config["transform"] == Balanced(side="in")
    table = torch.randn(50, 16)
    u = config["transform"].execute(table, {}, 1, (0.9, 0.99), 1e-8)
    assert torch.allclose(u.pow(2).mean(dim=1), torch.ones(50), atol=1e-5)


def test_frontier_assignments_derive_and_run():
    """Moonlight and DeepSeek-V4.1-Flash derive by geometry on the test transformer and train a few steps."""
    from tests.test_calculus import _tiny_model, _tiny_setup, _train
    from tensor_engine.torch_model import param_groups
    from tensor_engine.torch_optim import EngineOptimizer
    for assignment in (MOONLIGHT, DEEPSEEK_V41):
        model = _tiny_model(*_tiny_setup(assignment))
        groups = param_groups(model, 1e-2, 1e-8, optimizer=assignment, base_betas=(0.9, 0.99))
        transforms = {group["name"].rsplit("__", 1)[0]: group["transform"] for group in groups}
        deepseek = assignment is DEEPSEEK_V41
        muon = UnitRMS(gamma=0.18 if deepseek else 0.2)
        expected = dict.fromkeys(("W_q", "W_k", "W_v", "W_o", "W_gate", "W_up", "W_down"), muon)
        expected.update(dict.fromkeys(("ln_attn", "q_norm", "k_norm", "ln_mlp", "ln_f"), Elementwise()))
        expected["embed"] = Balanced(side="out") if deepseek else Elementwise()
        expected["unembed"] = Balanced(side="in") if deepseek else Elementwise()
        assert transforms == expected
        before = {k: p.detach().clone() for k, p in model.params.items()}
        _train(model, EngineOptimizer(groups), steps=3)
        assert all(torch.isfinite(p).all() for p in model.params.values())
        assert any(not torch.equal(before[k], p) for k, p in model.params.items())


# ----- PostSecondMoment: NorMuon and AdaMuon -----------------------------------------------------------------------

def _normuon_box(g, state, beta1=0.95, beta2=0.95, eps=1e-8):
    """NorMuon's Algorithm 1 as written (normuon main.tex:279-284), the step per unit eta."""
    from tensor_engine.newton_schulz import orthogonalise
    state["m"] = beta1 * state.get("m", torch.zeros_like(g)) + (1 - beta1) * g                # L:279
    o = orthogonalise(state["m"], eps=eps)                                                      # L:280, NS5
    rows = o.square().mean(dim=1, keepdim=True)                                                 # mean_cols: one per row
    state["v"] = beta2 * state.get("v", torch.zeros_like(rows)) + (1 - beta2) * rows           # L:281
    o = o / (state["v"].sqrt() + eps)                                                           # L:282-283, ExpandRows
    return 0.2 * math.sqrt(o.numel()) / o.norm() * o                                            # L:284


def _adamuon_box(g, state, beta=0.95, eps=1e-8):
    """AdaMuon's algorithm as written (adamuon sec/1.intro.tex:36-40), the step per unit eta."""
    from tensor_engine.newton_schulz import orthogonalise
    state["m"] = beta * state.get("m", torch.zeros_like(g)) + g                                 # L:36
    o = orthogonalise(state["m"].sign(), eps=eps)                                               # L:37
    state["v"] = beta * state.get("v", torch.zeros_like(o)) + (1 - beta) * o * o               # L:38
    o = o / (state["v"].sqrt() + eps)                                                           # L:39
    return 0.2 * math.sqrt(o.numel()) / o.norm() * o                                            # L:40


@pytest.mark.parametrize("chain, box", [(NORMUON, _normuon_box), (ADAMUON, _adamuon_box)], ids=["normuon", "adamuon"])
def test_executed_normuon_and_adamuon_are_the_published_algorithms(chain, box):
    gen = torch.Generator().manual_seed(3)
    transform, ours, paper = chain.transform, {}, {}
    for t in range(1, 6):
        g = torch.randn(24, 40, generator=gen, dtype=torch.double)
        u = transform.execute(g, ours, t, (0.9, 0.99), 1e-8)
        assert torch.allclose(u, box(g, paper), rtol=1e-9, atol=1e-12)
        assert u.square().mean().sqrt().item() == pytest.approx(0.2)


def test_post_moment_rank_one_gradients_give_rank_one_steps():
    """Fresh rank-one gradients a b^T every step: NorMuon's step is a row rescaling of Muon's (Sign(a) (sqrt(n) b)^T up
    to the history in V: rank one), AdaMuon's is the sign outer product exactly (Newton-Schulz of a rank-one Sign(M)
    has entries of one magnitude, so V is a scalar). Without the sign the entrywise V mixes the steps' magnitudes and
    the step is no longer rank one: why the entrywise normaliser's rank cap is exact for Sign-Muon only."""
    gen = torch.Generator().manual_seed(5)
    rows, cols = 16, 24
    inner = Orthogonal(rank="one", momentum=0.0, form="heavy_ball")
    unsigned = PostSecondMoment(inner, "entry")
    states = {name: {} for name in ("normuon", "adamuon", "unsigned")}
    second = lambda m: (lambda s: (s[1] / s[0]).item())(torch.linalg.svdvals(m))
    for t in range(1, 5):
        a, b = torch.randn(rows, 1, generator=gen, dtype=torch.double), torch.randn(1, cols, generator=gen,
                                                                                      dtype=torch.double)
        g = a @ b
        row = PostSecondMoment(inner, "rows").execute(g, states["normuon"], t, (0.9, 0.99), 1e-12)
        signed = PostSecondMoment(SignOrthogonal(rank="one", momentum=0.0, form="heavy_ball"), "entry", beta=None).execute(
            g, states["adamuon"], t, (0.9, 0.99), 1e-12)
        free = unsigned.execute(g, states["unsigned"], t, (0.9, 0.99), 1e-12)
        outer = a.sign() @ b.sign()
        assert second(row) < 1e-9 and torch.equal(row.sign(), outer)
        assert torch.allclose(signed / signed.abs().max(), outer, atol=1e-9)
        if t > 1:
            assert second(free) > 1e-2
    assert PostSecondMoment(Orthogonal(rank="one"), "entry").structure == "aligned"


def _post_moment_sizes(t, rank, sizes, steps=3, replicate=0):
    """(entry RMS, RMS of sqrt(V)) of ``t``'s executed step after ``steps`` fresh full-rank or rank-one gradients."""
    entries, roots = [], []
    for size in sizes:
        gen = torch.Generator().manual_seed(size + 1000 * replicate)
        state = {}
        for step in range(1, steps + 1):
            g = (torch.randn(size, size, generator=gen, dtype=torch.double) if rank == "full" else
                 torch.randn(size, 1, generator=gen, dtype=torch.double)
                 @ torch.randn(1, size, generator=gen, dtype=torch.double))
            u = t.execute(g, state, step, (0.9, 0.99), 1e-30)
        entries.append(u.square().mean().sqrt().item())
        roots.append(state["v"].mean().sqrt().item())
    return entries, roots


def _slope(sizes, ys):
    import numpy as np
    return float(np.polyfit(np.log(sizes), np.log(ys), 1)[0])


FINITE_SIZE_OFFSET = 0.024  # budget: post-moment slopes' measured finite-size offset, underived (findings 2026-11-25)


def test_post_moment_entries_are_order_one_and_its_damped_quantity_is_the_inner_entry_scale():
    """The scaling claims against the executed step at several sizes: the normalised entries are O(1) (within the
    bound sqrt(1 / (1 - beta)), flat over the sizes) for full-rank and rank-one momenta, and sqrt(V), what eps is added
    to, scales like Muon's entries (the engine's eps exponent): n^-1/2 at full rank, n^-1 for a rank-one square
    matrix (momentum 0: M = G stays rank one)."""
    sizes = (32, 64, 128, 256)
    for rank, inner_slope, momentum in (("full", -0.5, 0.95), ("one", -1.0, 0.0)):
        for block, sign in (("rows", False), ("entry", True)):
            t = PostSecondMoment((SignOrthogonal if sign else Orthogonal)(rank=rank, momentum=momentum), block)
            runs = [_post_moment_sizes(t, rank, sizes, replicate=r) for r in range(8)]
            entries, roots = runs[0]
            # null spread over 40 seeds: max/min of the entries <= 1.16 (a rank-one row's mean square fluctuates by
            # sqrt(2 / 32) at the smallest size), the slope's offset from the inner's <= 0.024 (finite size)
            assert max(entries) <= (1 - t.beta) ** -0.5 and max(entries) / min(entries) < 1.25, (rank, block, entries)
            slopes = [_slope(sizes, run[1]) for run in runs]        # independent gradient draws
            x = np.log(sizes)
            weights = np.abs(x - x.mean()) / ((x - x.mean()) ** 2).sum()
            summation = max(sizes) ** 2 * torch.finfo(torch.double).eps      # a sum of n^2 terms (rank one: no spread)
            offset = FINITE_SIZE_OFFSET if rank == "full" else 0.0     # rank one: no spread, the slope is exact
            allowance = offset + bands.mean(slopes, tests=4) + weights.sum() * summation
            assert abs(np.mean(slopes) - inner_slope) < allowance, (rank, block, slopes)
            assert t.entry(Mono.of(gradient=1), n, n) == ONE


@pytest.mark.parametrize("inner", [Orthogonal(), Orthogonal(rank="one"), SignOrthogonal()], ids=str)
def test_post_moment_shared_eps_exceeds_neither_damped_quantity(inner):
    """`SHARED_DAMPING`: on every ray the shared eps is at most the root second moment (the inner's entry
    scale) and at most the inner's damped quantity, and equals the smaller (no smaller guard than needed). The
    gradient of a residual-branch hidden matrix, n^-1 L^-1, makes Muon's ||M||_F the smaller along depth."""
    t = PostSecondMoment(inner, "rows")
    g, fan = Mono.of(width=-1, depth=-1), Mono.of(width=1)
    eps, own, damped = t.eps(g, fan, fan), inner.entry(g, fan, fan), inner.eps(g, fan, fan)
    assert eps.le(own) and eps.le(damped)
    for ray in ({"width": 1}, {"depth": 1}, {"width": 1, "depth": 1}, {"width": 1, "depth": 3}):
        assert eps.at(ray) == min(own.at(ray), damped.at(ray))


def test_sign_muon_reads_its_rank_off_the_gradient_alone():
    """B (`SIGN_TERM_COUNT`): Sign(M) of a fixed count of terms keeps a Theta(1) stable rank, so "auto" is the
    gradient's reading, with or without momentum, one use or four; "full" rests on `FULL_RANK_GRADIENT`, which declared
    counts read (`declared_rank`); a read fixed count above one term (or with momentum) is an `ExactRank` of exponent 0
    at the rank-one cap, resting on `SIGN_TERM_COUNT` alone (a declared one is refused: no count checks it); past step one the reading's crossings are unknown but for one
    term without momentum; a growing count below the fans (dense inputs: no distinct-input cap) is refused."""
    one, several = (param_geometry(counted(mlp(), uses))["W_h1"] for uses in (1, 4))
    assert SignOrthogonal(rank="auto", momentum=0.0).resolved(one).rank == "one"
    assert SignOrthogonal(rank="auto", momentum=0.0).resolved(several).rank == ExactRank(ONE)
    for geometry in (one, several):
        assert SignOrthogonal(rank="auto").resolved(geometry).rank == ExactRank(ONE)
        assert Orthogonal(rank="auto").resolved(geometry).rank == ExactRank(ONE)
        bounds = SignOrthogonal(rank="auto").rank_reading(geometry).bounds
        assert any(crossing.ratio is None and regime == "past step one" for crossing, _, regime in bounds)
    adamuon = ADAMUON.transform_for(counted(mlp(), 4).params["W_h1"], several).inner.inner
    assert (adamuon.rank, adamuon.cap, adamuon.structure) == (ExactRank(ONE), ONE, Structure.ALIGNED)
    assert SIGN_TERM_COUNT in adamuon.assumes and not {RANK_ONE_GRADIENT, FULL_RANK_GRADIENT} & set(adamuon.assumes)
    assert {FULL_RANK_GRADIENT, SIGN_TERM_COUNT, SIGN_SHARED_INPUT} <= set(SignOrthogonal().assumes)
    rank_one = SignOrthogonal(rank="one").assumes
    assert {SIGN_RANK_ONE_STEP, SIGN_TERM_COUNT, RANK_ONE_GRADIENT} <= set(rank_one)
    assert RANK_ONE_GRADIENT not in SignOrthogonal().assumes
    growing = param_geometry(counted(mlp(uses=Mono.of(width=F(1, 2)), encoding="dense")))["W_h1"]    # no input cap
    with pytest.raises(DerivationError, match="keeps no rank cap"):
        SignOrthogonal(rank="auto").resolved(growing)
    for declared in (ExactRank(ONE), ExactRank(Mono.of(width=F(1, 2)))):     # only a read fixed count is checked
        with pytest.raises(ValueError, match=r"Sign\(M\) keeps no rank cap"):
            SignOrthogonal(rank=declared)


SIGN_MUON = ADAMUON.transform.inner.inner       # the executed AdaMuon's Newton-Schulz of Sign(M)


def _terms(n, k, gen, shared=False):
    """k rank-one Gaussian terms delta_l x_l^T of equal weight (``shared``: one x for all)."""
    def vector(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.double)
    x = vector(1, n)
    return [vector(n, 1) @ (x if shared else vector(1, n)) for _ in range(k)]


def _sign(g):
    """The executed Sign(M) of one gradient g from a fresh state (heavy ball: M = g)."""
    return SIGN_MUON.filtered(g, {}, DEFAULT_BETAS)


def _op(m):
    return torch.linalg.matrix_norm(m, 2).item()


def _adamuon_steps(grads):
    """The executed AdaMuon's steps at lr 1, the engine's eps and betas, in the gradients' dtype."""
    p = torch.nn.Parameter(torch.zeros(grads[0].shape, dtype=grads[0].dtype))
    optimizer = EngineOptimizer([{"optimizer": ADAMUON, "params": [p], "transform": ADAMUON.transform, "lr": 1.0, "betas": DEFAULT_BETAS,
                                  "eps": DEFAULT_EPS, "step": "raw"}])
    steps = []
    for g in grads:
        before = p.detach().clone()
        p.grad = g.clone()
        optimizer.step()
        steps.append(before - p.detach())
    return steps


def test_sign_of_k_terms_has_a_kernel_top_singular_value():
    """Check #1 (`SIGN_TERM_COUNT`, T1-T2): sigma_1(Sign(M)) / n of k equal uncorrelated Gaussian terms is within
    3 n^-1/2 of Gamma(k/2) / (sqrt(pi) Gamma((k + 1)/2)), never flat at fixed k; shared inputs give 1. Negative control:
    n terms (a full-rank gradient) give sigma_1 <= 3 sqrt(n), as a random sign matrix's 2 sqrt(n)."""
    gen = torch.Generator().manual_seed(0)
    for size in (256, 1024):
        for k in range(1, 7):
            kernel = math.exp(math.lgamma(k / 2) - math.lgamma((k + 1) / 2)) / math.sqrt(math.pi)
            assert abs(_op(_sign(sum(_terms(size, k, gen)))) / size - kernel) <= 3 / math.sqrt(size), (size, k)
        assert _op(_sign(sum(_terms(size, 3, gen, shared=True)))) / size == pytest.approx(1.0, abs=1e-12)
        assert _op(_sign(torch.randn(size, size, generator=gen, dtype=torch.double))) <= 3 * math.sqrt(size)


def _lifted_modes(steps, k, degrees=2_000_001):
    """R_K(k) = sum over odd l of N(k, l) p_K(|lambda_l(k)|)^2 (`SIGN_TERM_COUNT`, T2/T5): Sign(M)'s normalised kernel
    eigenvalues |lambda_l| = Gamma(k/2) Gamma(l/2) / (pi Gamma((l + k)/2)), multiplicity N(k, l) = C(l + k - 1, k - 1) -
    C(l + k - 3, k - 1), through K Newton-Schulz steps."""
    from scipy.special import comb, gammaln

    from tensor_engine.newton_schulz import newton_schulz_polynomial
    degree = np.arange(1, degrees, 2, dtype=float)
    eigenvalue = np.exp(gammaln(k / 2) + gammaln(degree / 2) - gammaln((degree + k) / 2)) / math.pi
    multiplicity = comb(degree + k - 1, k - 1) - comb(degree + k - 3, k - 1)
    return float(np.sum(multiplicity * newton_schulz_polynomial(eigenvalue, steps) ** 2))


def test_newton_schulz_of_sign_lifts_a_width_independent_number_of_modes():
    """Check #2 (`SIGN_TERM_COUNT`, T5) at K = 2, 3 (K = 5 needs n >> 598): ||NS_K(Sign(M))||_F^2 of k = 2, 3 terms at
    n = 1024 is within 15% of the closed form R_K(k) (14.9, 30.0, 50.0, 152.6), a count independent of n, not n.
    Control: its operator norm stays within the saturated branch's band at every n (the rank, not the operator, is
    what fails)."""
    from tensor_engine.claims import NEWTON_SCHULZ_BAND
    from tensor_engine.newton_schulz import orthogonalise
    band = float(NEWTON_SCHULZ_BAND.value("hi"))
    gen = torch.Generator().manual_seed(0)
    for steps in (2, 3):
        for k in (2, 3):
            q = orthogonalise(_sign(sum(_terms(1024, k, gen))), steps=steps)
            assert q.square().sum().item() == pytest.approx(_lifted_modes(steps, k), rel=0.15), (steps, k)
            for size in (256, 1024):
                assert _op(orthogonalise(_sign(sum(_terms(size, k, gen))), steps=steps)) <= band


def test_adamuon_step_two_keeps_the_sign_pattern_of_two_terms():
    """Check #3 (T4, the k = 2 identity): one use per step, the executed AdaMuon's step two has ||.||_op / ||.||_F in
    [0.60, 0.75] at n = 64, 256, 1024 (2/pi as n grows: a Theta(1) stable rank, against an orthogonal step's n^-1/2),
    and its sign pattern's sigma_1 is Sign(M_2)'s within 2% (the entrywise moment undoes Newton-Schulz). Negative
    control: fresh full-rank gradients give a step two at most 0.3."""
    gen = torch.Generator().manual_seed(0)
    for size in (64, 256, 1024):
        grads = [_terms(size, 1, gen)[0] for _ in range(2)]
        step = _adamuon_steps(grads)[1]
        assert 0.6 <= _op(step) / step.norm().item() <= 0.75, size
        momentum = SIGN_MUON.momentum * grads[0] + grads[1]       # heavy ball: M_2 = mu G_1 + G_2
        assert _op(step.sign()) == pytest.approx(_op(momentum.sign()), rel=0.02)
        full = _adamuon_steps([torch.randn(size, size, generator=gen, dtype=torch.double) for _ in range(2)])[1]
        assert _op(full) / full.norm().item() <= 0.3


def _step_three_ratio(size, seed=0):
    """||step 3||_op / sqrt(n) of the executed AdaMuon on one fresh rank-one gradient per step (0.2 orthogonal, 0.2
    sqrt(n) rank one)."""
    gen = torch.Generator().manual_seed(seed)
    return _op(_adamuon_steps([_terms(size, 1, gen)[0] for _ in range(3)])[2]) / math.sqrt(size)


@pytest.mark.slow
def test_adamuon_step_three_is_flat_only_below_a_width_window():
    """Check #4 (T6): with the shipped K = 5, step three is flat (ratio <= 0.6) at n = 256, 1024 and not at n = 4096
    (>= 0.8: past j*_5(3) = 1378); with K = 2 (R_2(3) = 30 << n) the ratio grows like sqrt(n), doubling from 256 to
    1024. The detector fires at different widths for the two K."""
    from unittest import mock

    from tensor_engine import newton_schulz
    assert max(_step_three_ratio(size) for size in (256, 1024)) <= 0.6
    assert _step_three_ratio(4096) >= 0.8
    shipped = newton_schulz.RULES[newton_schulz.Orthogonaliser.NEWTON_SCHULZ]
    two = replace(shipped, execute=lambda g, eps, quantity: newton_schulz.orthogonalise(g, 2, eps, quantity))
    with mock.patch.dict(newton_schulz.RULES, {newton_schulz.Orthogonaliser.NEWTON_SCHULZ: two}):
        assert _step_three_ratio(1024) / _step_three_ratio(256) == pytest.approx(2.0, rel=0.15)


def test_an_exactly_flat_polar_factor_keeps_a_coherent_sign_pattern():
    """D's counterexample (`ENTRY_MOMENTS_SPREAD` needs an incoherent sign pattern): the exact polar factor P of
    Sign(M) of two terms is flat (||P||_op = 1), yet sgn P agrees with Sign(M) (T4; at >= 99.9% of entries), so an
    entrywise sign-like map of it has sigma_1 / n ~ 2/pi. Control: a Gaussian matrix's polar factor has an incoherent sign pattern (sigma_1 / n
    near 2 n^-1/2)."""
    from tensor_engine.newton_schulz import polar
    gen = torch.Generator().manual_seed(0)
    size = 1024
    sign = _sign(sum(_terms(size, 2, gen)))
    flat = polar(sign)
    assert _op(flat) == pytest.approx(1.0, abs=1e-9)
    assert (flat.sign() == sign).double().mean().item() >= 0.999
    assert _op(flat.sign()) / size > 0.6
    assert _op(polar(torch.randn(size, size, generator=gen, dtype=torch.double)).sign()) / size < 3 / math.sqrt(size)


def test_post_moment_rules_and_settings():
    """Structure and cap follow the block (a diagonal rescaling keeps them; entrywise refuses a rank-capped flat
    inner), the block swaps with the stored orientation, memory is fixed, vectors run Adam, Sign(M) refuses a
    growing rank, and the composites are registered under their names with their assumptions."""
    rank = Mono.of(seq=1)
    assert PostSecondMoment(Orthogonal(rank=rank), "rows").cap == rank
    assert PostSecondMoment(Orthogonal(rank=rank), "rows").structure == "flat"
    with pytest.raises(DerivationError, match="flat update below full rank"):
        PostSecondMoment(Orthogonal(rank=rank), "entry")
    with pytest.raises(ValueError, match="no rank cap"):
        SignOrthogonal(rank=rank)
    with pytest.raises(ValueError, match="one of"):
        PostSecondMoment(block="row")
    with pytest.raises(ValueError, match="one of"):
        PostSecondMoment(block="factored")
    # stored transposed: the logical block, executed on the stored columns (tests/test_attained_step.py)
    assert PostSecondMoment(block="rows").transposed() == PostSecondMoment(block="rows", flipped=True)
    assert PostSecondMoment().memory_class == "fixed" and PostSecondMoment().vectors() == Elementwise(memory_class="fixed")
    with pytest.raises(ValueError, match="incompatible memory"):
        PostSecondMoment(Elementwise())
    assert transform_named("muon_rows_moment_rms") == NORMUON.transform
    assert transform_named("sign_muon_entry_moment_rms") == ADAMUON.transform
    full = PostSecondMoment(SignOrthogonal())
    assert SIGN_TERM_COUNT in full.assumes and ENTRY_MOMENTS_SPREAD in full.assumes
    assert BLOCK_MOMENTS_COMPARABLE in PostSecondMoment(block="rows").assumes
    assert SHARED_DAMPING in NORMUON.transform.assumes
    aligned = PostSecondMoment(Orthogonal(rank="one")).assumes
    assert ENTRY_MOMENTS_SPREAD not in aligned and ENTRY_REWEIGHT_ALIGNED in aligned
    assert SignOrthogonal().below_damping_degree() is None and Orthogonal().below_damping_degree() == 1
    assert PostSecondMoment(SignOrthogonal()).below_damping_degree() is None
    assert PostSecondMoment(Orthogonal()).below_damping_degree() == 1
    assert SignOrthogonal().damping[0].grade.gradient == 0 and not SignOrthogonal().spectral
    assert Orthogonal(form="heavy_ball").momentum_filter(None) == Filter.geometric(1.0, 1.0, 0.95)
    assert Orthogonal(form="ema").momentum_filter(None) == Filter.ema(0.95)


def test_a_full_rank_rms_is_fixed_by_the_shape_only_where_the_transform_says_so():
    """`full_rank_rms` is None where the shape does not fix the RMS: Adam's, its clip, a post-moment-normalised
    step's; `UnitRMS(by="shape")` over those is not executable and its first step refuses."""
    from tensor_engine.step_constants import GradientLaw, Stat
    assert Elementwise().full_rank_rms(8, 8) is None and PostSecondMoment().full_rank_rms(8, 8) is None
    assert Clipped(Elementwise()).full_rank_rms(8, 8) is None
    assert Clipped(Orthogonal()).full_rank_rms(8, 8) == pytest.approx(8 ** -0.5)
    assert UnitRMS(Orthogonal()).executable and UnitRMS(Clipped(Orthogonal())).executable
    assert not UnitRMS(Elementwise()).executable and not UnitRMS(Clipped(Elementwise())).executable
    assert not UnitRMS(PostSecondMoment()).executable and UnitRMS(PostSecondMoment(), by="actual").executable
    law = GradientLaw(rows=4, columns=(), multiplier=1.0, delta=Stat(1.0), uses=1)
    with pytest.raises(DerivationError, match="fixes"):
        UnitRMS(Elementwise()).first_step(law, BETAS)


def test_a_clip_on_sgd_is_refused_where_the_step_rms_grows_and_stated_elsewhere():
    """A8 (docs/research/fuzz_report.md; the optimizer fuzzer's `sgd_clipped`): a clip leaves SGD's batch / duration rule
    alone only while it is inactive. Heavy-ball SGD on slow memory sums ~ D / B lags, so its derived step RMS (update
    over lr) grows along tokens: the clip binds there, refused. On fixed memory it falls along both: SGD's rule, on the
    stated clip premise. A gradient-free inner (Adam) is bounded, so it keeps its rule under the premise."""
    from tensor_engine.sde import Undetermined
    from tensor_engine.update_norms import UPDATE_CLIPPING
    scale = MATCHED_SCALE
    slow = schedule(Identity(), scale)
    rms = slow.update - slow.lr
    assert rms.get("tokens") > 0
    clipped = schedule(Clipped(Identity()), scale)
    assert isinstance(clipped.lr, Undetermined) and f"grows like {rms} along tokens" in clipped.lr.reason
    assert UPDATE_CLIPPING.name in clipped.lr.reason
    fixed = schedule(Identity(memory_class="fixed"), scale)
    assert all((fixed.update - fixed.lr).get(axis) <= 0 for axis in ("batch", "tokens"))
    for inner in (Identity(memory_class="fixed"), Elementwise()):
        unclipped, kept = schedule(inner, scale), schedule(Clipped(inner), scale)
        assert (kept.lr, kept.update) == (unclipped.lr, unclipped.update)
        assert UPDATE_CLIPPING in kept.assumes and UPDATE_CLIPPING not in unclipped.assumes


def test_a_wrapper_over_a_clip_keeps_its_cap_unless_it_renormalises_the_step():
    """A8: the cap is read through a wrapper that leaves the step's RMS alone (`Corrected`), refused
    on `schedule` and in `Chain.lr` exactly as the bare clip, and through one that rescales it by a shape constant or
    a running moment of the clipped steps (`UnitRMS` by shape, `PostSecondMoment`); a wrapper that divides each step's
    RMS out declares none."""
    from tensor_engine.calculus import SGD
    from tensor_engine.filter_transforms import Corrected
    from tensor_engine.errors import DerivationError
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.relative import Relative
    from tensor_engine.sde import Undetermined
    from tensor_engine.update_norms import UPDATE_CLIPPING
    scale = MATCHED_SCALE
    bare = schedule(Clipped(Identity()), scale)
    assert isinstance(bare.lr, Undetermined)
    d = derive_for(mlp(), SGD)
    r = next(r for r in d.params.values() if r.param.is_matrix)
    grown = replace(r, grad=n, grad_peak=None)
    for wrapper in (Corrected(Clipped(Identity())),):
        assert wrapper.clip_premise == UPDATE_CLIPPING
        assert isinstance(schedule(wrapper, scale).lr, Undetermined), wrapper
        with pytest.raises(DerivationError, match="its step RMS grows like .*, so its clip may bind"):
            Chain(wrapper).lr(grown, Mono())
    fixed = Clipped(Identity(memory_class="fixed"))
    for wrapper in (UnitRMS(Clipped(Identity())), PostSecondMoment(fixed)):
        assert wrapper.clip_premise == UPDATE_CLIPPING, wrapper
    for wrapper in (UnitRMS(fixed, by="actual"), Relative(fixed)):
        assert wrapper.clip_premise is None, wrapper
    assert Relative(Clipped(Identity()), normalised=False).clip_premise == UPDATE_CLIPPING


def test_a_graft_exposes_its_norm_parts_clip_premise_not_its_directions():
    """The graft's step has its norm part's Frobenius norm, so that part's clip reaches it (refused in `Chain.lr` where
    the RMS grows); the direction part's size is divided out."""
    from tensor_engine.calculus import Grafted
    from tensor_engine.errors import DerivationError
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.update_norms import UPDATE_CLIPPING
    clipped_norm = Grafted(Clipped(Identity()), Elementwise())
    assert clipped_norm.clip_premise == UPDATE_CLIPPING
    assert Grafted(Identity(), Clipped(Elementwise())).clip_premise is None
    d = derive_for(mlp(), ADAM)
    r = next(r for r in d.params.values() if r.param.is_matrix)
    grown = replace(r, grad=n, grad_peak=None)
    with pytest.raises(DerivationError, match="its step RMS grows like .*, so its clip may bind"):
        Chain(clipped_norm).lr(grown, Mono())


def test_a_clip_on_sgd_is_refused_where_its_width_step_grows():
    """A8 along the derivation's axes: SGD's step is its gradient, so the clip binds where that grows along an axis
    (refused, naming it); where it falls the rule is SGD's. The derivation of an MLP has none growing; one is made by
    raising a parameter's output gradient by the width."""
    from tensor_engine.calculus import SGD
    from tensor_engine.errors import DerivationError
    from tensor_engine.model_zoo.models import mlp
    clipped = Chain(Clipped(Identity()))
    d = derive_for(mlp(), SGD)
    for r in d.params.values():
        assert clipped.lr(r, Mono()) == SGD.lr(r, Mono())
    r = next(r for r in d.params.values() if r.param.is_matrix)
    grown = replace(r, grad=n, grad_peak=None)
    with pytest.raises(DerivationError, match=f"{r.param.name}: transform sgd_clipped: its step RMS grows like .* along width"):
        clipped.lr(grown, Mono())
    assert SGD.lr(grown, Mono()) == grown.mu - n


def test_post_moment_lr_is_adams_at_rank_one_and_sqrt_width_at_full_rank():
    """O(1) entries with Muon's action: at rank one the aligned (muP-Adam) lr, n^-1 on a hidden matrix; at full rank
    the flat action's n^-1/2 (Muon's lr times its entry scale sqrt(n): the published 0.2 sqrt(max) form), which is
    AdaMuon's (its Sign(M) is spread)."""
    graph = mlp()
    assert lrs(graph, NORMUON_ONE)["W_h1"] == lrs(graph, ADAM)["W_h1"] == -n
    full = Chain(UnitRMS(PostSecondMoment(Orthogonal(), "rows"), by="actual"))
    assert lrs(graph, full)["W_h1"] == n * F(-1, 2) == lrs(graph, MUON_RMS)["W_h1"] == lrs(graph, ADAMUON)["W_h1"]
    assert lrs(graph, NORMUON) == lrs(graph, full)        # NorMuon's default rank is "full"


# Finite-size allowance (`validate.off`): hidden widths 64-1024 around one hidden layer, the first-step regimes'
# subleading terms; and the seeds giving every check k se within it (`validate.off`'s power rule)
MOMENTUM_SIZES, MOMENTUM_SEEDS = 0.15, 14
MOMENTUM_BASE, MOMENTUM_RATIOS = {"in": 32, "hidden": 32, "out": 32}, (2, 8, 32)
NORMUON_AUTO = NORMUON.with_settings(rank="auto")


def _momentum_checks(chain, act, **kwargs):
    """The checks at step 4 (one example, one position); the rows measured across a crossover (engine NaN) are
    exactly the derivation's `crossed_along` at the measurement's counts (`validate.at_measurement`), and the damped
    rows across their eps's (`Optimizer.eps_crossovers`, naming the premise) or on an upper-only gradient."""
    from tensor_engine.model_zoo.models import mlp as zoo_mlp
    from tensor_engine.validate import UPPER_ONLY_EPS, at_measurement, conformance, expected_quantities, measured
    checks = conformance(zoo_mlp(act=act), chain, "width", ratios=MOMENTUM_RATIOS, base=MOMENTUM_BASE, batch=1, seq=1,
                         seeds=MOMENTUM_SEEDS, step=4, **kwargs)
    assert measured(checks) == expected_quantities(zoo_mlp(act=act), first_pass=False)     # measured past a step
    crossed = derive_for(at_measurement(zoo_mlp(act=act), MOMENTUM_BASE, {}, batch=1, seq=1), chain).crossed_along(
        "width", MOMENTUM_RATIOS, step=4)
    undetermined = [c for c in checks if c.undetermined is not None]
    assert {(c.quantity, c.name) for c in undetermined if c.quantity != "damped"} == set(crossed)
    # a damped row is open across its eps's crossover (naming its premise) or where an upper-only gradient sizes its eps
    assert all(" under [" in c.undetermined or c.undetermined.startswith(UPPER_ONLY_EPS)
               for c in undetermined if c.quantity == "damped")
    return [c for c in checks if c.undetermined is None]


@pytest.mark.slow
def test_the_momentum_gate_fires_on_a_mutated_lr():
    """The hidden matrix's lr raised by n^1: its per-step change leaves the engine's exponent (on Adam, whose changes
    are determined and conform unmutated; NorMuon's and AdaMuon's at one example per step are all undetermined)."""
    from tensor_engine.validate import fired, off

    def edit(rules):
        rules["W_h1"] = replace(rules["W_h1"], lr=rules["W_h1"].lr + Mono.of(width=1))
        return rules

    assert off(_momentum_checks(ADAM, "sin"), MOMENTUM_SIZES) == []
    checks = _momentum_checks(ADAM, "sin", edit_rules=edit)
    assert any(f.startswith("delta   W_h1 ") for f in fired(checks, MOMENTUM_SIZES))


@pytest.mark.slow
@pytest.mark.parametrize("chain, act", [(NORMUON_AUTO, "relu"), (ADAMUON, "sin"), (ADAMUON, "relu")],
                         ids=["normuon", "adamuon", "adamuon-relu"])
def test_normuon_and_adamuon_conform_after_momentum_has_built_up(chain, act):
    """At step 4 the momentum holds four terms. NorMuon at rank "auto" and AdaMuon (its full rank read off the declared
    counts, `SIGN_TERM_COUNT`) read rank one at the measurement's counts; neither declares a per-lag response, so past
    step one R moves by an unknown factor and the rows resting on the fans' unknown crossing are undetermined (every
    AdaMuon's flat window below an undetermined width included), every other row conforming."""
    from tensor_engine.validate import off
    checks = _momentum_checks(chain, act)
    assert off(checks, MOMENTUM_SIZES) == []


@pytest.mark.parametrize("chain", [NORMUON, ADAMUON], ids=lambda c: c.name)
def test_normuon_and_adamuon_derive_and_execute_on_the_zoo(chain):
    """Derive, parameterize and train through `EngineOptimizer` on the MLP and the transformer: every matrix runs the
    composite at its default rank "full" and vectors run Adam, and each matrix's first step moves it by exactly
    its derived lr times 0.2 RMS (the executed alignment)."""
    from tensor_engine.model_zoo.models import mlp as zoo_mlp
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    from tensor_engine.torch_optim import EngineOptimizer
    from tensor_engine.validate import _inputs, mean_loss
    seq = 8
    for graph, base, depth in ((zoo_mlp(), {"in": 16, "hidden": 32, "out": 8}, {}),
                               (deep_transformer(modern=True),
                                {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}, {"stream": 2})):
        d = derive_for(graph, chain, init_independent_of=("depth",))
        torch.manual_seed(0)
        shape = Shape(base, {"width": 2.0, "depth": 1.0}, depth)
        model = GraphModel(graph, d, parameterize(d, chain), shape)
        groups = param_groups(model, 1e-2, 1e-8 / seq, optimizer=chain,     # eps per position, as `validate.measure`
                              base_betas=(0.9, 0.99))
        for group in groups:
            (p,) = group["params"]
            if p.dim() >= 2:
                assert isinstance(group["transform"], UnitRMS) and group["transform"].inner.inner.rank == "full"
            else:
                assert group["transform"] == Elementwise(memory_class="fixed")
        before = {k: p.detach().clone() for k, p in model.params.items()}
        opt = EngineOptimizer(groups)
        logits, _ = model(None, inputs=_inputs(graph, shape, 4, seq))
        mean_loss(graph, logits, None, 4).backward()
        opt.step()
        for group in groups:
            (p,) = group["params"]
            if p.dim() >= 2 and p.grad is not None and p.grad.abs().max() > 0:
                key = next(k for k, q in model.params.items() if q is p)
                step = (p.detach() - before[key]).square().mean().sqrt().item()
                assert step == pytest.approx(0.2 * group["lr"], rel=1e-4), key


# ----- QK-Clip -------------------------------------------------------------------------------------------------------

def _clip_model(qk_norm=False, width=2.0, blocks=2):
    from tensor_engine.torch_model import GraphModel, Shape
    graph = deep_transformer(modern=True, qk_norm=qk_norm)
    d = derive_for(graph, MUON, init_independent_of=("depth",))
    torch.manual_seed(0)
    base = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    return graph, GraphModel(graph, d, parameterize(d, MUON), Shape(base, {"width": width, "depth": 1.0}, {"stream": blocks}))


def test_clip_plan_is_read_from_the_graph():
    """Without QK-norm the score's operands are scaled by W_q and W_k, per head (they carry the heads dim): sqrt(eta)
    each. With QK-norm the norms' gains scale them, shared by the heads: each takes sqrt(min over heads of eta). A side
    behind a norm without gain cannot be scaled: the other side takes all of eta."""
    from tensor_engine.score_clip import clip_plan
    for qk_norm, expected in ((False, {("W_q", 0.5, True), ("W_k", 0.5, True)}),
                              (True, {("q_norm", 0.5, False), ("k_norm", 0.5, False)})):
        graph = deep_transformer(modern=True, qk_norm=qk_norm)
        (op,) = [op for op in graph.ops if op.kind == "contract"]
        assert {(name, share, per) for name, _, share, per in clip_plan(graph, op).entries} == expected
    g = Graph()
    d, hd = g.dim("d_model", width=1), g.dim("head_dim")
    heads = g.dim("heads", width=1)
    x = g.norm(g.linear(g.input("tokens", g.dim("vocab")), d, "embed"), "ln", gain=False)
    q = g.linear(x, (heads, hd), "W_q")
    k = g.norm(g.linear(x, (heads, hd), "W_k"), "k_unit", over=(hd,), gain=False)
    s = g.contract(q, k, over=hd, name="cosine", scale=ONE)
    g.loss(g.linear(g.reshape(g.attend(g.softmax(s, "p"), q, "o"), (d,), "m"), g.dims["vocab"], "head"))
    (op,) = [op for op in g.ops if op.kind == "contract"]
    assert [(name, share, per) for name, _, share, per in clip_plan(g, op).entries] == [("W_q", 1.0, True)]


def test_a_score_whose_dims_repeat_is_not_clipped_per_coordinate():
    """A score over (heads, heads): `_broadcast` maps a score dim to the parameter's axis by name, which a repeated
    dim leaves undetermined, so each side takes the smallest eta over the heads instead."""
    from tensor_engine.score_clip import clip_plan
    g = Graph()
    heads, hd = g.dim("heads", base_size=2), g.dim("head_dim")
    x = g.input("x", g.dim("source"), encoding="dense")
    q, k = (g.linear(x, (heads, heads, hd), f"W_{m}") for m in "qk")
    g.loss(g.contract(q, k, over=hd, name="score", scale=ONE))
    (op,) = [op for op in g.ops if op.kind == "contract"]
    assert [(name, share, per) for name, _, share, per in clip_plan(g, op).entries] == [("W_q", 0.5, False),
                                                                                        ("W_k", 0.5, False)]


def _concatenated_score(*, one_sided=False, counts=(2, 2), retained=False, positions=False,
                        incompatible=False, unscalable=False, shared_parts=False):
    """A small contraction exposing concat structure without relying on a traced model."""
    g = Graph()
    source = g.dim("source")
    first, second = g.dim("first"), g.dim("second")
    if incompatible:
        second_key = g.dim("second_key")
    else:
        second_key = second
    combined = g.dim("combined")
    x = g.input("x", source, encoding="dense")

    def parts(side, number):
        dims = [first, second_key if side == "k" else second]
        if shared_parts:
            value = g.linear(x, first, f"W_{side}")
            return [value] * number
        values = []
        for index in range(number):
            dim = dims[index]
            value = g.linear(x, dim, f"W_{side}{index}")
            values.append(g.norm(value, f"unit_{side}{index}", gain=False) if unscalable
                          and index == 1 else value)
        return values

    q_parts, k_parts = parts("q", counts[0]), parts("k", counts[1])
    if retained:
        q_parts = [g.reshape(value, (first, first), f"qr{i}") for i, value in enumerate(q_parts)]
        k_parts = [g.reshape(value, (first, first), f"kr{i}") for i, value in enumerate(k_parts)]
        q = g.concat(q_parts, (combined, first), "q")
        k = g.concat(k_parts, (combined, first), "k")
        over = first
    elif positions:
        q_parts = [g.linear(x, first, f"W_q_position{i}") for i in range(counts[0])]
        k_parts = [g.linear(x, first, f"W_k_position{i}") for i in range(counts[1])]
        q = g.concat(q_parts, (first,), "q", along="positions")
        k = g.concat(k_parts, (first,), "k", along="positions")
        over = first
    else:
        q = g.concat(q_parts, (combined,), "q")
        k = g.linear(x, combined, "W_k_whole") if one_sided else g.concat(k_parts, (combined,), "k")
        over = combined
    score = g.contract(q, k, over=over, name="score", scale=ONE)
    g.loss(score)
    return g, score.producer


def test_score_clip_decomposes_only_paired_contracted_feature_concats():
    """Position and retained-axis concats are not additive contraction decompositions."""
    from tensor_engine.score_clip import clip_plan

    for options in ({"positions": True}, {"retained": True}):
        graph, score = _concatenated_score(**options)
        assert clip_plan(graph, score).entries == ()

    graph, score = _concatenated_score(one_sided=True)
    with pytest.raises(DerivationError, match="score: contracted feature concatenations must occur on both score operands"):
        clip_plan(graph, score)


def test_score_clip_rejects_invalid_component_decompositions():
    from tensor_engine.score_clip import clip_plan

    graph, score = _concatenated_score(counts=(2, 1))
    with pytest.raises(DerivationError, match="score: cannot pair concatenated score operands"):
        clip_plan(graph, score)

    graph, score = _concatenated_score(incompatible=True)
    with pytest.raises(DerivationError, match="score: concatenated score component contracted shapes do not match"):
        clip_plan(graph, score)

    graph, score = _concatenated_score(unscalable=True)
    with pytest.raises(DerivationError, match="score: no parameter scales score component"):
        clip_plan(graph, score)


def test_score_clip_coalesces_shared_component_parameters_and_clips_exactly():
    """A whole projection feeding two equal components is scaled once, not once per component."""
    from tensor_engine.score_clip import ScoreClip, clip_plan
    from tensor_engine.torch_model import GraphModel, Shape

    torch.manual_seed(0)       # the model's init draws from the global generator
    graph, score = _concatenated_score(shared_parts=True)
    plan = clip_plan(graph, score)
    assert [(name, share) for name, _, share, _ in plan.entries] == [("W_q", 0.5), ("W_k", 0.5)]
    derivation = derive_for(graph, ADAM)
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM),
                       Shape({"source": 3, "heads": 1, "first": 2, "second": 2, "combined": 4}, {}, {}))
    values = torch.randn(2, 5, 3, generator=torch.Generator().manual_seed(18))
    before = model(None, inputs={"x": values}, record=True)[1]["score"][0]
    tau = 0.6 * before.abs().max().item()
    clip = ScoreClip(model, tau=tau)
    model(None, inputs={"x": values})
    assert clip.apply() == {"score": 1}
    after = model(None, inputs={"x": values}, record=True)[1]["score"][0]
    # exact up to float32 rounding of the rescaled weights' sums, whose error scales with the score scale, not entrywise
    assert torch.allclose(after, before * (tau / before.abs().max()), rtol=0, atol=8 * torch.finfo(torch.float32).eps * tau)


def test_score_clip_rejects_conflicting_shared_component_actions():
    """One projection cannot take both a half-share and a full-share from distinct score components."""
    from tensor_engine.score_clip import clip_plan

    graph = Graph()
    source, heads = graph.dim("source"), graph.dim("heads")
    feature, combined = graph.dim("feature"), graph.dim("combined")
    x = graph.input("x", source, encoding="dense")
    shared_q = graph.linear(x, (heads, feature), "W_q")
    q_parts = [graph.rope(shared_q, f"q_part_{index}", over=feature) for index in range(2)]
    per_head_k = graph.linear(x, (heads, feature), "W_k_nope")
    shared_k = graph.expand(graph.linear(x, feature, "W_k_rope"), (heads, feature), "shared_k", new=(0,))
    q = graph.concat(q_parts, (heads, combined), "q")
    k = graph.concat([per_head_k, shared_k], (heads, combined), "k")
    score = graph.contract(q, k, over=combined, name="score", scale=ONE)
    graph.loss(score)

    with pytest.raises(DerivationError, match="score: score components overlap at parameter W_q"):
        clip_plan(graph, score.producer)


def test_score_clip_uses_each_primitives_coordinate_route():
    """Regrouping and a rotation retain head-row scales; a permuting reshape rejects them and clips globally."""
    from tensor_engine.score_clip import ScoreClip
    from tensor_engine.torch_model import GraphModel, Shape

    def make(permuted):
        g = Graph()
        source, heads, feature = g.dim("source"), g.dim("heads"), g.dim("feature")
        flat = g.dim("flat")
        x = g.input("x", source, encoding="dense")
        operands = []
        for side in "qk":
            value = g.linear(x, flat, f"W_{side}")
            value = g.reshape(value, (heads, feature), f"{side}_heads")
            if permuted:
                value = g.reshape(value, (heads, feature), f"{side}_permuted", order=(0, 1, 3, 2))
            operands.append(g.rope(value, f"{side}_rope", over=feature))
        score = g.contract(*operands, over=feature, name="score", scale=ONE)
        g.loss(score)
        derivation = derive_for(g, ADAM)
        shape = Shape({"source": 3, "heads": 2, "feature": 2, "flat": 4}, {}, {})
        return score.producer, GraphModel(g, derivation, parameterize(derivation, ADAM), shape)

    inputs = torch.randn(3, 5, 3, generator=torch.Generator().manual_seed(14))
    for permuted in (False, True):
        score, model = make(permuted)
        params = {name: model.params[f"{name}__0"] for name in ("W_q", "W_k")}
        with torch.no_grad():
            for param in params.values():
                param[2:].mul_(3.0)
        before_params = {name: param.detach().clone() for name, param in params.items()}
        before = model(None, inputs={"x": inputs}, record=True)[1]["score"][0].abs().amax(dim=(0, 1, 2))
        tau = float(before.min() * 0.6)
        factors = tau / before
        assert factors[0] != factors[1] and (factors < 1).all()

        clip = ScoreClip(model, tau=tau)
        model(None, inputs={"x": inputs})
        assert clip.apply() == {"score": 2}
        after = model(None, inputs={"x": inputs}, record=True)[1]["score"][0].abs().amax(dim=(0, 1, 2))
        assert (after <= tau * (1 + 1e-5)).all()
        for name, param in params.items():
            ratio = param / before_params[name]
            if permuted:
                assert torch.allclose(ratio, torch.full_like(ratio, factors.min().sqrt()))
            else:
                expected = factors.sqrt().repeat_interleave(2).reshape(4, 1)
                assert torch.allclose(ratio, expected)


@pytest.mark.parametrize("transform", [("interpolate", (2, 3)), ("pad", (1, 0), 0)])
def test_score_clip_retains_rows_through_homogeneous_spatial_transform(transform):
    """Nearest resize and zero padding preserve each feature row's independent scale."""
    from tensor_engine.score_clip import clip_plan

    g = Graph()
    source, heads, feature = g.dim("source"), g.dim("heads"), g.dim("feature")
    x = g.input("x", source, encoding="dense")
    operands = []
    for side in "qk":
        value = g.linear(x, (heads, feature), f"W_{side}")
        operands.append(g.spatial_transform(value, f"{side}_spatial", transform))
    score = g.contract(*operands, over=feature, name="score", scale=ONE)
    g.loss(score)

    assert [(name, share, per) for name, _, share, per in clip_plan(g, score.producer).entries] == [
        ("W_q", 0.5, True), ("W_k", 0.5, True)]


def _scores(model, tokens):
    with torch.no_grad():
        _, rec = model(tokens, record=True)
    return torch.stack([x.abs().amax(dim=(0, 1, 2)) for x in rec["scores"]])       # (layers, heads)


@pytest.mark.parametrize("feeder, expected", [
    ("relu", [("W_k", 1.0, True)]),
    ("shortconv", [("q_conv", 0.5, True), ("W_k", 0.5, True)]),
    ("relu both", [("W_q", 0.5, False), ("W_k", 0.5, False)]),
])
def test_score_clip_walks_through_a_positively_homogeneous_activation_and_a_short_convolution(feeder, expected):
    """relu(c x) = c relu(x) and a depthwise convolution is linear in its taps: the walk passes the activation to the
    projection (which cannot be scaled per head: an activation does not retain row scales, so the key takes all of eta, or
    both sqrt of the smallest eta) and stops at the taps (per head: they carry the heads), and the clipped scores
    are exact (the larger head at tau, the other unchanged) or at most tau."""
    from tensor_engine.score_clip import ScoreClip, clip_plan
    from tensor_engine.torch_model import GraphModel, Shape
    g = Graph()
    source, heads, feature, kernel = g.dim("source"), g.dim("heads"), g.dim("feature"), g.dim("kernel")
    x = g.input("x", source, encoding="dense")
    q, k = (g.linear(x, (heads, feature), f"W_{side}") for side in "qk")
    q = g.shortconv(q, kernel, "q_conv") if feeder == "shortconv" else g.act(q, "relu", name="q_act")
    k = g.act(k, "relu", name="k_act") if feeder == "relu both" else k
    score = g.contract(q, k, over=feature, name="score", scale=ONE)
    g.loss(score)
    derivation = derive_for(g, ADAM)
    torch.manual_seed(0)
    model = GraphModel(g, derivation, parameterize(derivation, ADAM),
                       Shape({"source": 3, "heads": 2, "feature": 4, "kernel": 3}, {}, {}))
    assert [(name, share, per) for name, _, share, per in clip_plan(g, score.producer).entries] == expected

    inputs = torch.randn(3, 5, 3, generator=torch.Generator().manual_seed(14))

    def largest():
        return model(None, inputs={"x": inputs}, record=True)[1]["score"][0].abs().amax(dim=(0, 1, 2))

    with torch.no_grad():
        model.params["W_q__0"][1].mul_(10.0)          # the second head's scores grow
    before = largest()
    assert before[1] > before[0]
    tau = float((before[0] * before[1]).sqrt())
    clip = ScoreClip(model, tau=tau)
    model(None, inputs={"x": inputs})
    assert clip.apply() == {"score": 1}
    after = largest()
    assert (after <= tau * (1 + 1e-5)).all()
    if feeder != "relu both":                           # per head: exact, and the other head is untouched
        assert torch.allclose(after, torch.stack([before[0], before[0].new_tensor(tau)]), rtol=1e-5)
    else:                                               # shared by the heads: the larger one at tau, the other shrinks too
        assert torch.allclose(after[1], before[1].new_tensor(tau), rtol=1e-5) and after[0] < before[0]


def test_clip_bounds_every_head_exactly_and_leaves_the_others():
    """After a training forward, the clip makes each head's largest score exactly tau where it exceeded tau
    (claims.QK_CLIP) and leaves the other heads' scores unchanged: it fires per head, not all at once. One block: a
    later block's scores also move with the earlier blocks' clipped attention (its inputs change)."""
    from tensor_engine.score_clip import ScoreClip
    for qk_norm in (False, True):
        _, model = _clip_model(qk_norm, blocks=1)
        tokens = torch.randint(0, 32, (4, 16), generator=torch.Generator().manual_seed(3))
        before = _scores(model, tokens)
        tau = before.flatten().sort().values[before.numel() // 2].item()     # about half the heads above tau
        clip = ScoreClip(model, tau=tau)
        model(tokens)                                                        # a training forward records the maxima
        clipped = clip.apply()["scores"]
        assert model.output_max == {}                                         # used once
        after = _scores(model, tokens)
        above = before > tau
        assert 0 < clipped == int(above.sum()) < before.numel()
        assert (after <= tau * (1 + 1e-5)).all()
        if not qk_norm:                                   # per head: exact, and untouched heads keep their scores
            assert torch.allclose(after[above], torch.full_like(after[above], tau), rtol=1e-5)
            assert torch.allclose(after[~above], before[~above])


def test_engine_optimizer_applies_the_clip_after_each_step():
    from tensor_engine.score_clip import ScoreClip
    from tensor_engine.torch_model import loss_fn, param_groups
    from tensor_engine.torch_optim import EngineOptimizer
    _, model = _clip_model()
    tokens = torch.randint(0, 32, (4, 16), generator=torch.Generator().manual_seed(5))
    tau = 0.8 * _scores(model, tokens).max().item()
    clip = ScoreClip(model, tau=tau)
    opt = EngineOptimizer(param_groups(model, 1e-2, 1e-8, optimizer=MUON, base_betas=(0.9, 0.99)), score_clip=clip)
    for _ in range(3):
        opt.zero_grad()
        loss_fn(model(tokens)[0], tokens).backward()
        opt.step()
    assert len(clip.history) == 3 and clip.history[0].get("scores", 0) > 0


def _attention(scale):
    """One attention block whose head_dim grows with width (the case where the score's scale matters)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, hd = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln", gain=False)
    q, k, v = (g.linear(a, (heads, hd), f"W_{c}") for c in "qkv")
    s = g.contract(q, k, over=hd, name="scores", scale=scale, free_axes=("width",))
    y = g.linear(g.reshape(g.attend(g.softmax(s, "probs"), v, "attn"), (d,), "merge"), d, "W_o")
    g.loss(g.linear(g.norm(g.add(h, y, "res"), "lnf", gain=False), vocab, "unembed"))
    return g


def test_clip_under_engine_rules_binds_by_a_constant_and_is_the_score_multiplier_otherwise():
    """Engine-derived rules keep the scores O(1): the clip's factor has exponent 0 (it binds by a constant at most).
    Standard parameterisation (init fan_in^-1/2, score scale head_dim^-1/2) with Muon at a width-independent lr: the
    scores grow as n^1/2 once q and k align, and the clip's factor is n^-1/2: with it the score scale is n^-1, the
    multiplier the engine derives (muP's 1/head_dim attention)."""
    from tensor_engine.rules import ParamScales
    from tensor_engine.solve import _for, evaluate
    d = derive_for(_attention(None), MUON)
    assert d.factors["scores"] == -n and score_clip_factors(d) == {"scores": ONE}
    assert score_clip_factors(derive_for(deep_transformer(modern=True), MUON, init_independent_of=("depth",))) == \
        {"scores": ONE}
    sp = _attention(n * F(-1, 2))
    scales = {name: ParamScales(p.fan_in * F(-1, 2), MUON.transform.entry(ONE, p.fan_in, p.fan_out),
                                MUON.transform.entry(ONE, p.fan_in, p.fan_out)) for name, p in sp.params.items()}
    e = evaluate(sp, scales, _for(sp, MUON, Assumptions()))
    assert e.trained("scores") == n * F(1, 2) and any("scores changes" in i for i in e.issues)
    factor = score_clip_factors(e)["scores"]
    assert factor == n * F(-1, 2) and n * F(-1, 2) + factor == d.factors["scores"]
    clipped = _attention(n * F(-1, 2) + factor)
    e2 = evaluate(clipped, scales, _for(clipped, MUON, Assumptions()))
    assert e2.trained("scores") == ONE and not any("scores changes" in i for i in e2.issues)
    assert clip_factor(Mono.of(width=-1)) == ONE
    from tensor_engine.score_clip import ScoreClip
    assert ScoreClip.assumes == (CLIP_AS_MULTIPLIER,)


def test_clip_factors_are_empty_without_a_score():
    assert score_clip_factors(derive_for(mlp(), MUON)) == {}


# d_model 32-256 at two heads: a pre-norm block's subleading terms (norms, softmax rows); and the seeds giving every
# check k se within it (`validate.off`'s power rule)
DEEPSEEK_SIZES, DEEPSEEK_SEEDS = 0.3, 24


def _deepseek_checks(optimizer):
    from tensor_engine.validate import conformance, expected_quantities, measured
    base = {"vocab": 512, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}
    checks = conformance(deep_transformer(modern=True), optimizer, "width", ratios=(1, 2, 4, 8), base=base,
                         base_depth={"stream": 2}, batch=1, seq=4, seeds=DEEPSEEK_SEEDS, gradient_scale="init")
    assert measured(checks) == expected_quantities(deep_transformer(modern=True), first_step=True)
    return checks


@pytest.mark.slow
def test_deepseek_v41_assignment_conforms_on_the_transformer():
    """Width slopes under RMS-matched Muon with balanced lookup columns and class rows conform on every tensor, the
    first-step rows included (RMS-matched Muon's shape factor reads its inner rank, which its first step runs at the
    rows per step: `validate.first_update`, `validate._first_gain`)."""
    from tensor_engine.validate import off
    assert off(_deepseek_checks(DEEPSEEK_V41), DEEPSEEK_SIZES) == []


@pytest.mark.slow
def test_bare_unit_rms_is_off_on_the_embedding_and_head():
    """The gate fires on bare `Chain(UnitRMS())`: its published shape factor sqrt(max(d, vocab)) is sqrt(vocab), a
    constant, while d_model < vocab, so the embedding's and head's changes are off by about -1/2 (the engine's
    -max(fans)/2 holds once the width exceeds the vocabulary)."""
    from tensor_engine.validate import fired
    assert any(f.startswith("delta   embed ") for f in fired(_deepseek_checks(Chain(UnitRMS())), DEEPSEEK_SIZES))


def test_post_second_moment_is_not_spectral_and_its_action_reads_the_inners_map():
    """D Q is not U f(S) V^T, and its action ratio is not the inner's: it is read in the uses' width limit over the
    inner's singular-value map (`use_limit.normalised_action`)."""
    t = PostSecondMoment(Orthogonal(), "rows")
    assert Orthogonal().spectral and not t.spectral
    x = Stat(1.0)
    law = GradientLaw(16, dense_columns(24, 4, x), 1.0, Stat(0.1), 4.0, True, x)
    limit = use_limit.normalised_action([(4, np.eye(1), np.eye(1))], np.ones(16), np.ones(24), "rows",
                                        Orthogonal().singular_map())
    assert t.action_ratio(law, BETAS) == pytest.approx(limit, rel=1e-12)
    assert limit != pytest.approx(Orthogonal().action_ratio(law, BETAS))


def test_a_shared_beta_over_a_filter_of_two_tails_refuses_at_construction():
    """`PostSecondMoment(beta=None)` reads the inner filter's one geometric ratio: AdEMAMix's two EMAs have two, so the
    pair is refused when built (the fuzzer's chain sweep drew it as executable, and execution refused it)."""
    from tensor_engine.filter_transforms import AdEMAMix
    with pytest.raises(DerivationError, match="at most one geometric tail"):
        PostSecondMoment(AdEMAMix(), "entry", beta=None)
    PostSecondMoment(Elementwise(), "entry", beta=None)        # one tail: built


# ----- normalisation in the extremes of the dtype's range ------------------------------------------------------------

EXTREME_ENTRIES = [(torch.float32, 1e-30), (torch.float32, 1e-40), (torch.float32, 1e30), (torch.float16, 1e-7),
                   (torch.bfloat16, 1e-30)]


@pytest.mark.parametrize("side", ["in", "out"])
@pytest.mark.parametrize("iterations", [1, 11])
def test_large_fp16_line_norms_and_balanced_steps_stay_in_range(side, iterations):
    """A line of 65536 ones has norm 256 although summing its squares in fp16 overflows."""
    from tensor_engine.calculus import scaled_l2

    g = torch.ones((2, 65536) if side == "in" else (65536, 2), dtype=torch.float16)
    dim = 1 if side == "in" else 0
    assert torch.isinf(g.square().sum(dim=dim)).all()
    unit, norm = scaled_l2(g, dim)
    assert unit.dtype == norm.dtype == g.dtype
    assert torch.equal(norm, torch.full_like(norm, 256))
    assert torch.equal(unit, g / 256)
    rms_unit, rms = scaled_l2(g, dim, mean=True)
    assert rms_unit.dtype == rms.dtype == g.dtype
    assert torch.equal(rms_unit, g) and torch.equal(rms, torch.ones_like(rms))
    step = Balanced.balance(g, iterations=iterations, side=side)
    assert step.dtype == g.dtype and torch.isfinite(step).all()
    torch.testing.assert_close(step, g, rtol=torch.finfo(g.dtype).eps, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_unit_rms_actual_normalises_tiny_inputs_and_their_halves(dtype):
    """Squaring 1e-30 underflows in both dtypes; max scaling still gives the requested RMS and degree zero."""
    transform = UnitRMS(Identity(memory_class="fixed"), by="actual", gamma=0.2)
    g = torch.full((8, 6), 1e-30, dtype=dtype)
    assert not g.square().any()
    step = transform.execute(g, {}, 1, BETAS, 1e-8)
    half_step = transform.execute(g / 2, {}, 1, BETAS, 1e-8)
    assert step.dtype == dtype
    assert torch.equal(step, torch.full_like(g, transform.gamma))
    assert step.double().square().mean().sqrt().item() == pytest.approx(transform.gamma, rel=torch.finfo(dtype).eps)
    assert torch.equal(step, half_step)


@pytest.mark.parametrize("dtype, entry", EXTREME_ENTRIES)
def test_unit_rms_actual_hits_its_rms_and_stays_degree_zero_at_any_magnitude(dtype, entry):
    transform = UnitRMS(Identity(memory_class="fixed"), by="actual", gamma=0.2)
    g = torch.full((8, 6), entry, dtype=dtype) * torch.linspace(1, 2, 6).to(dtype)
    step = transform.execute(g, {}, 1, (0.9, 0.99), 1e-8)
    assert step.pow(2).double().mean().sqrt().item() == pytest.approx(0.2, rel=1e-3)
    assert torch.equal(step, transform.execute(g * 2, {}, 1, (0.9, 0.99), 1e-8))


def test_unit_rms_actual_preserves_mixed_fp16_energy_before_squaring():
    """The small entries shift the rounded leading output from 512 to 511 even though their fp16 squares vanish."""
    transform = UnitRMS(Identity(memory_class="fixed"), by="actual", gamma=1)
    g = torch.full((512, 512), 2 ** -13, dtype=torch.float16)
    g[0, 0] = 1
    assert g[0, 1].square() == 0
    step = transform.execute(g, {}, 1, (0, 0), 0)
    assert step.dtype == g.dtype and torch.isfinite(step).all()
    rms = math.sqrt((1 + (g.numel() - 1) * 2 ** -26) / g.numel())
    expected_top = torch.tensor(1 / rms, dtype=g.dtype)
    expected_small = torch.tensor(2 ** -13 / rms, dtype=g.dtype)
    assert torch.equal(step[0, 0], expected_top)
    assert torch.equal(step[0, 1:], expected_small.expand_as(step[0, 1:]))
    assert torch.equal(step[1:], expected_small.expand_as(step[1:]))
    assert torch.equal(step, transform.execute(g / 2, {}, 1, (0, 0), 0))


@pytest.mark.parametrize("dtype, entry", EXTREME_ENTRIES)
def test_balanced_and_clip_survive_any_magnitude(dtype, entry):
    g = torch.full((8, 6), entry, dtype=dtype) * torch.linspace(1, 2, 6).to(dtype)
    balanced = Balanced.balance(g)
    assert torch.isfinite(balanced).all()
    assert torch.equal(balanced, Balanced.balance(g * 2))
    clipped = Clipped(Identity(memory_class="fixed")).execute(g, {}, 1, (0.9, 0.99), 1e-8)
    assert torch.isfinite(clipped).all() and clipped.abs().max() > 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_normalisations_map_a_zero_gradient_to_a_zero_step(dtype):
    g = torch.zeros(4, 4, dtype=dtype)
    for transform in (UnitRMS(Identity(memory_class="fixed"), by="actual"), Clipped(Identity(memory_class="fixed"))):
        assert not transform.execute(g, {}, 1, (0.9, 0.99), 1e-8).any()
    assert not Balanced.balance(g).any()
