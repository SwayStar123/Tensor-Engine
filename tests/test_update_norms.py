"""The frontier models' update normalisations as optimizer-calculus transforms (`tensor_engine/update_norms.py`):
update-RMS matching (`UnitRMS`), the Sinkhorn-balanced update (`Balanced`), and QK-Clip (`score_clip.ScoreClip`,
`update_norms.clip_factor`): their rules, their execution against the closed forms, and the engine's view of them.

"""
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import Mono, derive_for, parameterize
from tensor_engine.assumptions import USES_RANK, Assumptions, Structure
from tensor_engine.calculus import ADAM, MUON, Chain, Elementwise, Orthogonal, executed_transforms, transform_named
from tensor_engine.claims import update_norms as update_norm_claims
from tensor_engine.claims.update_norms import BALANCED_DIAGONAL, BALANCED_RANK_ONE_SIGN
from tensor_engine.geometry import DEEPSEEK_V41, MOONLIGHT, PRESETS
from tensor_engine.graph import Graph
from tensor_engine.param_geometry import param_geometry
from tensor_engine.step_constants import GradientLaw, Stat, dense_columns
from tests.patching import patch_claim, without_facts
from tensor_engine.update_norms import (BALANCED_FLAT_SPECTRUM, CLIP_AS_MULTIPLIER, DENSE_RANK_ONE_FACTOR, Balanced,
                                        UnitRMS, clip_factor, score_clip_factors)

from tensor_engine.model_zoo.models import deep_transformer

F = Fraction
n = Mono.of(width=1)
ONE = Mono()
MUON_RMS = Chain(UnitRMS())
BALANCED = Chain(Balanced())


def mlp(positions=ONE, uses=None):
    """Fixed input -> two hidden layers (width) -> fixed output with declared hard uses and P_eff."""
    g = Graph(uses=positions if uses is None else uses, positions=positions)
    d_in, h, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    x = g.act(g.linear(g.input("x", d_in), h, "W_in"), "relu", name="h0")
    x = g.act(g.linear(x, h, "W_h1"), "relu", name="h1")
    g.loss(g.linear(x, d_out, "W_out"))
    return g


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
    assert not UnitRMS(Elementwise()).executable and UnitRMS(Elementwise(), by="actual").executable
    with pytest.raises(ValueError, match="by="):
        UnitRMS(by="frobenius")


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
    optimizer = EngineOptimizer([{
        "params": [weight], "lr": 1.0, "transform": UnitRMS(gamma=gamma),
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
    graph.loss(graph.grouped(graph.input("x", cols, encoding="dense"), members, rows, "W"))
    optimizer = PRESETS["block_unit_rms"].optimizer
    derivation = derive_for(graph, optimizer)
    rules = parameterize(derivation, optimizer)
    sizes = {"members": 3, "rows": 4, "cols": 5}
    model = GraphModel(graph, derivation, rules, Shape(sizes, {"groups": 1.0}, {}))
    weight = model.params["W__0"]
    gradient = torch.randn(weight.shape, generator=torch.Generator().manual_seed(23))
    weight.grad = gradient.clone()
    groups = param_groups(model, 1.0, 1e-7, optimizer=optimizer)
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


def test_engine_optimizer_momentum_reaches_the_wrapped_transform():
    from tensor_engine.torch_optim import EngineOptimizer
    w = torch.nn.Parameter(torch.randn(4, 3))
    opt = EngineOptimizer([{"params": [w], "lr": 0.1, "transform": UnitRMS()}], momentum=0.5)
    assert opt.param_groups[0]["transform"] == UnitRMS(Orthogonal(momentum=0.5))


# ----- Balanced: rules -----------------------------------------------------------------------------------------------

def test_balanced_rules_flat_with_hard_uses_as_rank_cap():
    """Entries O(1) (claims.BALANCED_UNIT_ROWS), no eps, action 'flat' with cap R = hard uses per step
    (claims.BALANCED_DIAGONAL): with O(1) uses it is aligned (lr as Adam's); with uses ~ width the hidden
    matrix is diluted to fan_in - min(fans)/2 (as Adam's sign), but a matrix with a fixed fan is not diluted at all
    (the readout keeps n^-1 where Adam's sign drops to n^-1/2)."""
    assert Balanced().cap == USES_RANK and BALANCED_FLAT_SPECTRUM in Balanced().assumes
    assert Balanced(rank="one").assumes == (DENSE_RANK_ONE_FACTOR,) and Balanced(rank="full").cap is None
    one_pass = Balanced(rank="one", iterations=1)      # the sign fact is proved for three normalisations or more
    assert one_pass.structure == Structure.FLAT and one_pass.assumes == (BALANCED_FLAT_SPECTRUM,)
    for pos in (ONE, n):
        graph = mlp(pos)
        rules = parameterize(derive_for(graph, BALANCED), BALANCED)
        assert all(r.eps is None for r in rules.values())
        b, adam = lrs(graph, BALANCED), lrs(graph, ADAM)
        assert b["W_in"] == ONE and b["W_out"] == -n
        assert b["W_h1"] == adam["W_h1"]
    assert lrs(mlp(n), ADAM)["W_out"] == n * F(-1, 2)
    # The hard use count is the same cap as an explicit rank, while a different P_eff does not affect it.
    assert lrs(mlp(n), BALANCED) == lrs(mlp(n), Chain(Balanced(rank=n)))
    assert lrs(mlp(positions=n * 2, uses=n), BALANCED) == lrs(mlp(n), BALANCED)
    assert lrs(mlp(), BALANCED) == lrs(mlp(), Chain(Balanced(rank="one")))


def test_balanced_rules_read_their_proved_facts(monkeypatch):
    """The rank cap is `step_rank_at_most_gradient_rank`; the rank-one aligned structure with its exact flat spectrum,
    and the first step on a one-use gradient (a sign step), are `rank_one_step_is_sign_outer_product`: without a fact
    the rule does not assume what it proves."""
    graph, one = mlp(), Balanced(rank="one")
    x = Stat(1.0)
    one_use = GradientLaw(16, dense_columns(16, 1, x), 1.0, Stat(0.1), 1.0, True, x)
    assert (Balanced(rank=n).cap, one.cap, one.structure) == (n, ONE, Structure.ALIGNED)
    assert one.assumes == (DENSE_RANK_ONE_FACTOR,)
    assert Balanced().first_step(one_use) == Elementwise().first_step(one_use)
    capped = lrs(graph, BALANCED)
    patch_claim(monkeypatch, update_norm_claims, "BALANCED_RANK_ONE_SIGN",
                without_facts(BALANCED_RANK_ONE_SIGN, "rank_one_step_is_sign_outer_product"))
    assert (one.cap, one.structure, one.assumes) == (ONE, Structure.FLAT, (BALANCED_FLAT_SPECTRUM,))
    with pytest.raises(NotImplementedError, match="balanced_rank_one_sign"):
        Balanced().first_step(one_use)
    patch_claim(monkeypatch, update_norm_claims, "BALANCED_DIAGONAL",
                without_facts(BALANCED_DIAGONAL, "step_rank_at_most_gradient_rank"))
    assert Balanced(rank=n).cap is None and one.cap is None and Balanced().cap is None
    assert lrs(graph, BALANCED) != capped


def test_balanced_settings_validation_and_sides():
    assert Balanced().transposed() == Balanced(side="out") and Balanced(side="out").transposed() == Balanced()
    assert Balanced().vectors() == Elementwise(memory_class="fixed")
    for bad in (dict(iterations=4), dict(side="rows"), dict(rank="many"), dict(rank=Mono.of(width=-1))):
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


# ----- Balanced: execution and its walk pieces -------------------------------------------------------------------------

def test_executed_balanced_momentum_is_its_stated_filter():
    """The executed Nesterov EMA is the filter h_0 = 1 - b^2, h_k = b (1 - b) b^k (`Balanced.momentum_filter`): fed an
    impulse, the balanced argument is that filter (checked through a 1 x 1 matrix, where balancing is a sign)."""
    b = 0.8
    a, c, r = Balanced(momentum=b).momentum_filter((0.9, 0.99))
    state, out = {}, []
    for t in range(6):
        g = torch.tensor([[1.0 if t == 0 else 0.0]])
        Balanced(momentum=b, tau=0.0, iterations=1).execute(g, state, t + 1, (0.9, 0.99), 1e-8)
        out.append(b * state["m"].item() + (1 - b) * g.item())
    assert out[0] == pytest.approx(a) and all(out[k] == pytest.approx(c * r ** k) for k in range(1, 6))


def test_balanced_correlation_map_is_nearly_linear_and_measured_exactly_by_the_null():
    """On Gaussian noise the balancing is a near-scalar normalisation: the stated (linear) map is within ~1e-2 of the
    executed one, and the confinement null measures the executed map itself (`null_map_sampler`)."""
    from tensor_engine.sampled_map import SampledMap
    t = Balanced()
    f = SampledMap(t.null_map_sampler(), 32, 48, t.correlation_map(32, 48)).refine(3e-3)
    for rho in (0.3, 0.6, 0.9):
        assert abs(f(rho) - rho) < 0.02


def test_balanced_on_a_stored_transposed_table_normalises_its_rows():
    """nn.Embedding stores (vocab, d): the engine's (d, vocab) side "out" becomes "in" on the stored rows, so every
    token row has unit RMS, as DeepSeek-V4.1-Flash normalises it."""
    from tensor_engine.torch_bridge import _stored_update_config
    from tensor_engine.param_geometry import param_geometry
    graph = deep_transformer(modern=True)
    geometry = param_geometry(graph)
    config = _stored_update_config(DEEPSEEK_V41, graph.params["embed"], geometry["embed"], "out", transposed=True)
    assert config["transform"] == Balanced(side="in")
    table = torch.randn(50, 16)
    u = config["transform"].execute(table, {}, 1, (0.9, 0.99), 1e-8)
    assert torch.allclose(u.pow(2).mean(dim=1), torch.ones(50), atol=1e-5)


def test_frontier_assignments_derive_and_run():
    """Moonlight (RMS-matched Muon hidden, AdamW elsewhere) and DeepSeek-V4.1-Flash (RMS-matched Muon 0.18 hidden,
    balanced embedding and head) derive on the test transformer and train a few steps."""
    from tests.test_calculus import _tiny_model, _train
    from tensor_engine.torch_model import param_groups
    from tensor_engine.torch_optim import EngineOptimizer
    for assignment in (MOONLIGHT, DEEPSEEK_V41):
        graph, model = _tiny_model(assignment)
        groups = param_groups(model, 1e-2, 1e-8, optimizer=assignment)
        names = {g["name"].rsplit("__", 1)[0]: g["transform"] for g in groups}
        assert names["W_q__0".rsplit("__", 1)[0]].name == "muon_rms"
        if assignment is DEEPSEEK_V41:
            assert names["embed"] == Balanced(side="out") and names["unembed"] == Balanced(side="in")
        before = {k: p.detach().clone() for k, p in model.params.items()}
        _train(model, EngineOptimizer(groups), steps=3)
        assert all(torch.isfinite(p).all() for p in model.params.values())
        assert any(not torch.equal(before[k], p) for k, p in model.params.items())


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


def _concatenated_score(*, one_sided=False, counts=(2, 2), retained=False, positions=False,
                        incompatible=False, unscalable=False, shared_parts=False):
    """A small contraction exposing concat structure without relying on a traced model."""
    g = Graph()
    source, heads = g.dim("source"), g.dim("heads")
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
    with pytest.raises(ValueError, match="score: contracted feature concatenations must occur on both score operands"):
        clip_plan(graph, score)


def test_score_clip_rejects_invalid_component_decompositions():
    from tensor_engine.score_clip import clip_plan

    graph, score = _concatenated_score(counts=(2, 1))
    with pytest.raises(ValueError, match="score: cannot pair concatenated score operands"):
        clip_plan(graph, score)

    graph, score = _concatenated_score(incompatible=True)
    with pytest.raises(ValueError, match="score: concatenated score component contracted shapes do not match"):
        clip_plan(graph, score)

    graph, score = _concatenated_score(unscalable=True)
    with pytest.raises(ValueError, match="score: no parameter scales score component"):
        clip_plan(graph, score)


def test_score_clip_coalesces_shared_component_parameters_and_clips_exactly():
    """A whole projection feeding two equal components is scaled once, not once per component."""
    from tensor_engine.score_clip import ScoreClip, clip_plan
    from tensor_engine.torch_model import GraphModel, Shape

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
    assert torch.allclose(after, before * (tau / before.abs().max()), rtol=1e-5, atol=1e-8)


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
    shared_k = graph.expand(graph.linear(x, feature, "W_k_rope"), (heads, feature), "shared_k")
    q = graph.concat(q_parts, (heads, combined), "q")
    k = graph.concat([per_head_k, shared_k], (heads, combined), "k")
    score = graph.contract(q, k, over=combined, name="score", scale=ONE)
    graph.loss(score)

    with pytest.raises(ValueError, match="score: score components overlap at parameter W_q"):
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
    opt = EngineOptimizer(param_groups(model, 1e-2, 1e-8, optimizer=MUON), score_clip=clip)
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


def test_homogeneous_declarations_hold_on_the_executed_ops():
    """`Primitive.homogeneous` (what the clip walks): scaling a declared input or the parameter by c scales the executed
    op's output by c, on every op of the test transformer (with and without QK-norm)."""
    from tensor_engine.primitives import of
    for qk_norm in (False, True):
        graph, model = _clip_model(qk_norm, blocks=1)
        with torch.no_grad():
            _, rec = model(torch.randint(0, 32, (2, 8), generator=torch.Generator().manual_seed(0)), record=True)
            checked = set()
            for op in graph.ops:
                declared = of(op).homogeneous(op)
                if not declared or any(t.name not in rec for t in op.inputs):
                    continue
                xs = [rec[t.name][0] for t in op.inputs]
                w = None if op.param is None else model.params[model.key(op.param.name, 0)] * model.use_multiplier(op)
                out = of(op).run(op, xs, w, model.ctx)
                for where in declared:
                    c = 1.7
                    if where == "param":
                        scaled = of(op).run(op, xs, w * c, model.ctx)
                    else:
                        scaled = of(op).run(op, [x * c if i == where else x for i, x in enumerate(xs)], w, model.ctx)
                    assert torch.allclose(scaled, c * out, rtol=1e-4, atol=1e-6), (op.kind, where)
                    checked.add(op.kind)
        assert {"linear", "contract", "attend", "reshape", "mul", "norm", "rope"} <= checked


def test_deepseek_v41_assignment_conforms_on_the_transformer():
    """Measured vs engine slopes along width for RMS-matched Muon (hidden) + balanced embedding / head: within 0.3 on
    every tensor (bare `Chain(UnitRMS())` on the embedding and head is off by up to -0.5 here: their published shape
    factor sqrt(max(d, vocab)) is sqrt(vocab), a constant, while d_model < vocab; the engine's -max(fans)/2 holds
    once the width exceeds the vocabulary)."""
    from tensor_engine.validate import conformance, expected_quantities, measured
    base = {"vocab": 512, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}
    checks = conformance(deep_transformer(modern=True), DEEPSEEK_V41, "width", ratios=(1, 2, 4, 8), base=base,
                         base_depth={"stream": 2}, batch=1, seq=4, seeds=3, gradient_scale="init")
    assert measured(checks) == expected_quantities(deep_transformer(modern=True))
    assert [str(c) for c in checks if c.exceeds(0.3)] == []
