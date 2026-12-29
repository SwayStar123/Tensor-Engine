"""HDiT: an exotic architecture through the frontend (width) and as a multi-stack depth graph."""
from fractions import Fraction
from functools import partial
from unittest.mock import patch

import pytest
import torch

from tensor_engine import ADAM, Envelope, Mono, derive, index_maps, parameterize, rule_memo, solve
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.assumptions import BUILT_READ_COHERENCE, Checked
from tensor_engine.exponents import mono_max, mono_min
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import trace

from tensor_engine.model_zoo.hdit import HDiT
from tensor_engine.model_zoo.models import hdit_graph
from tests.cached import copied


n = lambda p: Mono.of(width=p)  # noqa: E731
DEPTHS = ("depth_outer", "depth_mid")
IMAGE = 16
LAYOUTS = {"x": "BCHW", "c_noise": "BF"}
build_hdit = partial(HDiT, image=IMAGE)


def images(_model):
    """One 16×16 image and its noise level, giving 8×8 outer and 4×4 middle token grids."""
    return torch.randn(1, 3, IMAGE, IMAGE), torch.randn(1, 1)


@pytest.fixture(scope="module")
def hdit_derivation():
    """The HDiT graph's derivation (alpha = 1 in both stacks); the tests only read it."""
    return derive(hdit_graph(), init_independent_of=DEPTHS, optimizer=ADAM)


@pytest.fixture(scope="module")
def hdit_half_derivation():
    """The same with alpha = 1/2 in both stacks (each stack's branch scale imposed as depth^-1/2)."""
    return derive(hdit_graph(Mono.of(depth_outer="-1/2"), Mono.of(depth_mid="-1/2")), init_independent_of=DEPTHS,
                  optimizer=ADAM)


def random_gates(width):
    """HDiT with its AdaRMSNorm linears and its readout drawn N(0, 1 / fan_in) instead of zero."""
    model = build_hdit(width)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.linear.weight") or name == "patch_out.proj.weight":
                torch.nn.init.normal_(p, std=p.shape[1] ** -0.5)
    return model


@copied
def declared_stacks(build=build_hdit):
    """HDiT (``build(width)``) traced with its stacks declared, its derivation and rules; the tests only read them."""
    # check=False: missing executable rule for HDiT's sliced-feature physical reshape (todo P0.10.1).
    t = trace(build, images, (32, 64), LAYOUTS,
              stacks={"down": "depth_outer", "up": "depth_outer", "mid": "depth_mid"}, check=False)
    d = derive(t.graph, optimizer=ADAM)
    return t, d, parameterize(d, ADAM)


# P155: per-block inverse depth, and the independent depth sum's loss against a coherent sum.
INV_DEPTH = [Mono.of(**{axis: -1}) for axis in DEPTHS]
OUTER_CLT = INV_DEPTH[0] / 2
MAPPING = ("time_in.weight", "mapping_in.weight", "mapping.norm.weight", "mapping.up_proj.weight",
           "mapping.down_proj.weight")


def _check_gate_gradients(build, random):
    """The smallest gradient reading sizes eps. Keep the two endpoint gradients and the placed-only reading
    separate: the last norm gain's gate reads can be unplaced, so its full gradient is not an eps floor."""
    traced, d, _ = declared_stacks(build)
    with rule_memo.scope():
        at_init = solve._at_other_scale(d)

    def check(name, trained, initial, placed=None):
        step, start = d.params[name], at_init.params[name]
        assert (step.grad, start.grad) == (trained, initial), name
        assert (start.unproven, start.proven_grad) == (placed is not None, placed), name
        assert step.eps_gradient == (initial if placed is None else placed), name

    # P155's width sum is unchanged. For uncertain positions _backward_sweep takes the smaller of the direct
    # signal and the branch-only signal: sqrt(L_outer) copies times 1/L_outer at init, L_outer in training.
    # Upstream of the shared conditioning read the branch-only signal also loses the block sum.
    mapping = n(-1) + mono_max(INV_DEPTH)
    for name in MAPPING:
        check(name, mapping, mapping + OUTER_CLT)
    check("split.fac", Mono(), OUTER_CLT + (n("-1/2") if random else Mono()))
    # A built gate sums coherently over its blocks; a random gate loses sqrt(L) in each stack's sum.
    gate = n(-1) + OUTER_CLT
    check("mapping_out.weight", n(-1), gate if random else n(-1),
          gate + mono_max([inv / 2 for inv in INV_DEPTH]) if random else gate)
    if not random:
        assert BUILT_READ_COHERENCE in d.stated
        assert not dict(d.assumptions.broadcast_means)["lerp"].training_only

    # Restore P155's all-read premise only as a control. Same trace, same gates and coherence policy.
    reads = solve.position_reads

    def all_read(graph):
        return tuple({k: v if v.exact else index_maps.ALL for k, v in table.items()} for table in reads(graph))

    with patch.object(solve, "position_reads", all_read):
        full = derive(traced.graph, optimizer=ADAM)
        with rule_memo.scope():
            initial = solve._at_other_scale(full)
    for name in (*MAPPING, "mapping_out.weight", "split.fac"):
        step = full.params[name]
        assert step.grad == (Mono() if name == "split.fac" else n(-1)), name
        assert step.eps_gradient == initial.params[name].grad, name
        if random:
            assert step.eps_gradient != step.grad and step.eps_gradient.le(step.grad), name
        else:
            assert step.eps_gradient == step.grad, name


def test_hdit_zero_gated_eps_tracks_the_smallest_gradient():
    _check_gate_gradients(build_hdit, False)


def test_hdit_random_gates_keep_the_init_reading():
    _check_gate_gradients(random_gates, True)


def test_hdit_traces_and_gets_consistent_width_rules():
    """Token merge/split, AdaRMSNorm from a mapping network, cosine attention with per-head
    scales, lerp skips, GEGLU, zero-init projections: traced from ordinary PyTorch code.

    Execution rejects sliced-feature reshapes.
    """
    # check=False: missing executable rule for HDiT's sliced-feature physical reshape (todo P0.10.1).
    t = trace(build_hdit, images, (32, 64), LAYOUTS, check=False)
    d = derive(t.graph, optimizer=ADAM)
    r = parameterize(d, ADAM)
    assert d.unresolved == [] and d.lazy() == {}
    for name in ("down.0.attn.qkv_proj.weight", "merge.proj.weight", "split.proj.weight", "mapping.up_proj.weight"):
        assert (r[name].init_std, r[name].lr) == (n("-1/2"), n(-1)), name
    # zero-initialised in HDiT (out/down projections, AdaNorm linears): same lr, init stays 0
    for name in ("mid.0.ff.down_proj.weight", "down.0.attn.out_proj.weight", "down.0.attn.norm.linear.weight"):
        assert (r[name].init_std, r[name].lr) == (None, n(-1)), name
    assert r["patch_in.proj.weight"].lr == Mono()                     # fixed 3x2x2 fan-in
    assert (r["patch_out.proj.weight"].init_std, r["patch_out.proj.weight"].lr) == (None, n(-1))
    assert r["down.0.attn.scale"].lr == Mono() and r["down.0.attn.scale"].eps == n(-1)   # per-head vector
    assert r["split.fac"].lr == Mono()


def test_each_stack_derives_its_own_branch_scale(hdit_derivation):
    d = hdit_derivation
    assert d.unresolved == [] and d.lazy() == {}
    assert d.factors["enc.res_attn"] == d.factors["dec.res_ff"] == Mono.of(depth_outer=-1)
    assert d.factors["mid.res_attn"] == Mono.of(depth_mid=-1)
    r = parameterize(d, ADAM)
    assert r["enc.wq"].eps == Mono.of(width=-1, depth_outer=-1)
    assert r["mid.wq"].eps == Mono.of(width=-1, depth_mid=-1)
    assert r["time_in"].lr == n(-1)                                   # alpha = 1: no depth factor


def test_shared_conditioning_couples_stack_depths(hdit_half_derivation):
    """With alpha = 1/2 stacks, the mapping network's output reaches every block of every stack,
    so its lr must shrink with both depths; each stack's own weights see only their own depth."""
    d = hdit_half_derivation
    r = parameterize(d, ADAM)
    assert d.unresolved == []
    # min over the two stacks, not the conservative product of both depths
    lr = r["time_in"].lr
    assert isinstance(lr, Envelope) and "mu[time_in]" in d.coupled
    assert (d.coupled["mu[time_in]"].kind is Checked.CERTIFIED
            or "sampled-on-budget" in d.coupled["mu[time_in]"].reason)
    for outer, mid in ((16, 4), (4, 16), (9, 9)):
        expected = max(outer, mid) ** -0.5          # the deeper stack binds
        assert abs(lr.value({"width": 1, "depth_outer": outer, "depth_mid": mid}) - expected) < 1e-12
    assert r["enc.wq"].lr == Mono.of(width=-1, depth_outer="-1/2")
    assert r["mid.wq"].lr == Mono.of(width=-1, depth_mid="-1/2")
    assert r["merge"].lr == r["split"].lr == n(-1)


def test_hdit_depth_from_code_gives_each_stack_its_own_axis():
    """From ordinary code with the stacks declared: each stack's zero-initialised output projections
    get lr ~ 1/L of that stack's own depth; nothing else carries a depth factor in its lr."""
    _, d, r = declared_stacks()
    assert d.unresolved == [] and d.lazy() == {}
    for name, axis in (("down.0.attn.out_proj.weight", "depth_outer"), ("up.0.ff.down_proj.weight", "depth_outer"),
                       ("mid.0.ff.down_proj.weight", "depth_mid")):
        assert r[name].lr == n(-1) + Mono.of(**{axis: -1}), name
    for name in ("time_in.weight", "mapping.down_proj.weight", "merge.proj.weight", "split.proj.weight",
                 "down.0.attn.qkv_proj.weight", "mid.0.attn.qkv_proj.weight"):
        assert r[name].lr == n(-1), name


def test_hdit_stacks_found_by_building_two_depths():
    """Building at depth_outer 1 and 2 adds down.1 and up.1 (two stacks on one axis), depth_mid adds mid.1:
    the stacks found are the ones declared above, with the same rules."""
    declared, _, r_declared = declared_stacks()
    # check=False: same missing HDiT sliced-feature physical reshape rule (todo P0.10.1).
    found = trace(build_hdit, images, None, LAYOUTS,
                  axes={"width": (32, 64), "depth_outer": (1, 2), "depth_mid": (1, 2)},
                  check=False)
    assert found.stacks == declared.stacks and found.bases == declared.bases
    r_found = parameterize(derive(found.graph, optimizer=ADAM), ADAM)
    assert r_declared.keys() == r_found.keys()
    for k in r_declared:
        assert (r_found[k].init_std, r_found[k].lr, r_found[k].eps) == \
            (r_declared[k].init_std, r_declared[k].lr, r_declared[k].eps), k


def test_couplings_only_where_a_quantity_feeds_several_stacks(hdit_derivation, hdit_half_derivation):
    from tensor_engine.model_zoo.models import deep_transformer
    ordinary = derive(deep_transformer(branch_scale=Mono.of(depth="-1/2")), init_independent_of=("depth",))
    assert ordinary.coupled == {} and hdit_derivation.coupled == {}
    sampled = hdit_half_derivation.coupled
    assert sampled and all(label.startswith(("mu[time_in]", "mu[map")) for label in sampled)
    assert hdit_half_derivation.joint_optimality_unchecked == []
    # its gradient sums over every block of both stacks (read once per block, `solve._repeated_reads`): L blocks of
    # L^-1/2 each add coherently in training, so the deeper stack dominates (one block's contribution, L^-1/2, made
    # the shallower one dominate before the sum over blocks was counted)
    shared = [r for name, r in hdit_half_derivation.params.items() if name.startswith(("time_in", "map"))]
    expected = mono_max([Mono.of(depth_outer="1/2", width=-1), Mono.of(depth_mid="1/2", width=-1)])
    assert shared and all(r.grad == expected for r in shared)


def test_independent_level_widths_derive_cross_level_rules():
    """width_outer and width_mid as separate axes: merge (outer -> middle) is a readout along the
    outer axis and an input layer along the middle axis, so lr ~ 1/width_outer and, per axis, init ~ 1/width_outer;
    split is the mirror image. Their inits couple the two axes: min(fan_in^-1/2, fan_out^1/2 / fan_in), which on the
    diagonal is the one-width trace's n^-1/2 (above), not the per-axis product's 1/n. Each level's own weights see only
    their own axis."""
    # check=False: missing executable rule for HDiT's sliced-feature physical reshape (todo P0.10.1).
    t = trace(build_hdit, images, None, LAYOUTS,
              axes={"width_outer": (32, 64), "width_mid": (64, 128)}, check=False)
    d = derive(t.graph, optimizer=ADAM)
    r = parameterize(d, ADAM)
    assert d.unresolved == [] and d.lazy() == {} and d.joint_optimality_unchecked == []
    assert sorted(d.coupled) == ["sigma[merge.proj.weight]", "sigma[split.proj.weight]"]
    o = lambda p: Mono.of(width_outer=p)  # noqa: E731
    m = lambda p: Mono.of(width_mid=p)    # noqa: E731
    assert r["merge.proj.weight"].init_std == mono_min([o("-1/2"), o(-1) + m("1/2")])
    assert r["split.proj.weight"].init_std == mono_min([m("-1/2"), m(-1) + o("1/2")])
    assert (r["merge.proj.weight"].lr, r["split.proj.weight"].lr) == (o(-1), m(-1))
    assert r["down.0.attn.qkv_proj.weight"].lr == o(-1) and r["mid.0.attn.qkv_proj.weight"].lr == m(-1)
    assert r["mid.0.attn.norm.linear.weight"].lr == o(-1)       # fan-in: the (outer-width) conditioning


def test_four_axis_mid_stack_is_sized_by_its_trained_stream(monkeypatch):
    """Widths and stack depths on four axes: the middle stack's stream starts at merge's output (w_outer^-1/2 at init
    along w_outer, Theta(1) after merge's first update), so its writers' lr is L_mid^-1 w_mid^-1 on every ray, with no
    w_outer factor. The floated fit overshoots the two-width merge envelope on a mixed depth/width ray."""
    # check=False: missing executable rule for HDiT's sliced-feature physical reshape (todo P0.10.1).
    t = trace(build_hdit, images, None, LAYOUTS,
              axes={"width_outer": (32, 64), "width_mid": (64, 128), "depth_outer": (1, 2), "depth_mid": (1, 2)},
              check=False)
    # Capture the actual rejected trial, not the held retry with different propagation shares.
    evaluate, failed = solve._evaluated, []

    def observe(graph, scales, *args, **kwargs):
        trial = evaluate(graph, scales, *args, **kwargs)
        for violation in trial.violations:
            if violation.tensor == "merge.proj.weight" and violation.quantity == "delta":
                failed.append((scales["merge.proj.weight"].sigma, scales["split.proj.weight"].sigma, violation.excess))
        return trial

    monkeypatch.setattr(solve, "_evaluated", observe)
    d = derive(t.graph, optimizer=ADAM)
    r = parameterize(d, ADAM)
    assert not d.unresolved and not d.violations
    held, = d.joint_optimality_unchecked
    assert held.kind is Checked.HELD and held.owners == ("merge.proj.weight", "split.proj.weight")
    assert "merge.proj.weight changes by O(1) per step (prop)" in held.reason
    for name in ("mid.0.attn.out_proj.weight", "mid.0.ff.down_proj.weight"):
        assert r[name].lr == Mono.of(depth_mid=-1, width_mid=-1), name
    o = lambda p: Mono.of(width_outer=p)  # noqa: E731
    m = lambda p: Mono.of(width_mid=p)    # noqa: E731
    assert (r["merge.proj.weight"].init_std, r["split.proj.weight"].init_std) == (o(-1), m(-1))
    # At (2,1,1,1) the fit gives -1 vs the two-width -3/2. Propagation exceeds its cap by exactly that gap.
    ray = {"width_outer": 2, "width_mid": 1, "depth_mid": 1, "depth_outer": 1}
    merge = mono_min([o("-1/2"), o(-1) + m(1)])
    split = mono_min([m("-1/2"), m(-1) + o("1/2")])
    two_widths = mono_min([o("-1/2"), o(-1) + m("1/2")])
    assert (merge - two_widths).at(ray) == Fraction(1, 2)
    assert (merge, split, Fraction(1, 2)) in [(a, b, excess.at(ray)) for a, b, excess in failed]


def test_hdit_remaining_execution_diagnostic_names_unsupported_reshape():
    # the (B, F) feature slice executes since task 68; what remains is a slice whose kept features are not recorded
    with pytest.raises(FrontendError, match=r"graph check could not run an engine op: slice getitem_11 changes the "
                                            r"number of features \(96 -> 32\): not executed"):
        trace(HDiT, lambda _: (torch.randn(2, 3, 32, 32), torch.randn(2, 1)),
              (32, 64), {"x": "BCHW", "c_noise": "BF"})


def test_hdit_rotary_executes_after_zero_projection_is_perturbed():
    from tensor_engine.model_zoo.hdit import SelfAttentionBlock

    class RotaryProjection(SelfAttentionBlock):
        def forward(self, x):
            return self.out_proj(self.rope(x))

    def build(width):
        block = RotaryProjection(16, 16, 16, 2)
        block.out_proj = torch.nn.Linear(16, width, bias=False)
        with torch.no_grad():
            torch.nn.init.normal_(block.out_proj.weight, std=0.1)
        return block

    traced = trace(build, lambda block: (torch.randn(2, 4, block.d_model),),
                   (32, 64), {"x": "BTF"}, objective=CROSS_ENTROPY)
    assert any(op.kind == "scale" and op.attrs.get("base_factor") == -1 for op in traced.graph.ops)


def test_hdit_attention_remaining_slice_diagnostic_names_op():
    from tensor_engine.model_zoo.hdit import SelfAttentionBlock

    def build(width):
        block = SelfAttentionBlock(width, 16, width, 2)
        with torch.no_grad():
            torch.nn.init.normal_(block.out_proj.weight, std=0.1)
            torch.nn.init.normal_(block.norm.linear.weight, std=0.1)
        return block

    # the count is the input's own features (q, k, v: 96), not a spatial axis folded in
    with pytest.raises(FrontendError,
                       match=r"slice getitem_5 changes the number of features \(96 -> 32\): not executed"):
        trace(build, lambda block: (torch.randn(2, 2, 2, block.d_model), torch.randn(2, block.d_model)),
              (32, 64), {"x": "BHWF", "cond": "BF"}, objective=CROSS_ENTROPY)
