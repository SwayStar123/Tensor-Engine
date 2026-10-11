"""HDiT: an exotic architecture through the frontend (width) and as a multi-stack depth graph."""
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, Envelope, Mono, derive, parameterize
from tensor_engine.frontend import FrontendError, trace

from .hdit import HDiT
from .models import hdit_graph

n = lambda p: Mono.of(width=p)  # noqa: E731
DEPTHS = ("depth_outer", "depth_mid")


def test_batch_position_layer_norm_matches_native_gradients_near_zero_variance():
    from tensor_engine import torch_ops

    x = torch.tensor([[1.000001, -3.00001, 5.0001], [1.000002, -3.00002, 5.0002]],
                     dtype=torch.float64).reshape(2, 3, 1, 1).requires_grad_()
    gain = torch.tensor([.5, 1., 2.], dtype=torch.float64, requires_grad=True)
    actual = torch_ops.norm(x, 1, gain, eps=1e-5, kind="layer", batch_positions=True, feature_axis=1)
    expected = torch.nn.functional.batch_norm(x, None, None, weight=gain, training=True, eps=1e-5)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual_grad = torch.autograd.grad(actual.square().sum(), (x, gain), retain_graph=True)
    expected_grad = torch.autograd.grad(expected.square().sum(), (x, gain))
    for value, reference in zip(actual_grad, expected_grad):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)


def test_functional_spatial_pooling_resolves_fixed_shape_options():
    class Spatial(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, width, 1)
            self.head = torch.nn.Linear(width, 2)

        def forward(self, x):
            x = self.conv(x)
            return self.head(torch.nn.functional.avg_pool2d(x, x.shape[-2:]).flatten(1))

    traced = trace(Spatial, lambda _: (torch.randn(2, 3, 4, 4),), (4, 8), {"x": "BCHW"})
    assert traced.graph.loss_inputs[0].position_sizes == ()


def test_fixed_projection_of_a_scaled_input_keeps_position_free_layout():
    class Projection(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.register_buffer("matrix", torch.ones(1, width))

        def forward(self, x):
            return (2 * x) @ self.matrix

    traced = trace(Projection, lambda _: (torch.randn(2, 1),), (4, 8), {"x": "BF"})
    assert traced.graph.loss_inputs[0].position_sizes == ()
    assert traced.graph.loss_inputs[0].dims[0].size == n(1)


@pytest.mark.parametrize("pool", [torch.nn.MaxPool2d(2), torch.nn.AvgPool2d(2),
                                  torch.nn.AdaptiveAvgPool2d((2, 2)), torch.nn.AdaptiveMaxPool2d((2, 2))])
def test_fixed_spatial_pools_execute_with_spatial_objective_rows(pool):
    class Spatial(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, width, 1)
            self.pool = pool

        def forward(self, x):
            return self.pool(self.conv(x)).movedim(1, -1)

    traced = trace(Spatial, lambda _: (torch.randn(2, 3, 4, 4),), (4, 8), {"x": "BCHW"})
    prediction = traced.graph.loss_inputs[0]
    assert prediction.position_axes == 1 and prediction.position_sizes == (Mono(),)
    assert traced.graph.return_inputs[0].position_axes == 2


@pytest.fixture(scope="module")
def hdit_derivation():
    """The HDiT graph's derivation (alpha = 1 in both stacks); the tests only read it."""
    return derive(hdit_graph(), init_independent_of=DEPTHS)


@pytest.fixture(scope="module")
def hdit_half_derivation():
    """The same with alpha = 1/2 in both stacks (each stack's branch scale imposed as depth^-1/2)."""
    return derive(hdit_graph(Mono.of(depth_outer="-1/2"), Mono.of(depth_mid="-1/2")), init_independent_of=DEPTHS)


@pytest.mark.slow
def test_hdit_traces_and_gets_consistent_width_rules():
    """Token merge/split, AdaRMSNorm from a mapping network, cosine attention with per-head
    scales, lerp skips, GEGLU, zero-init projections: traced from ordinary PyTorch code.

    Full execution still rejects the scalar skip parameter; its diagnostic is tested below.
    """
    t = trace(HDiT, lambda m: (torch.randn(2, 3, 32, 32), torch.randn(2, 1)), (32, 64), {"x": "BCHW", "c_noise": "BF"}, check=False)
    d = derive(t.graph)
    r = parameterize(d, ADAM)
    assert d.issues == [] and d.lazy() == {}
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
    assert d.issues == [] and d.lazy() == {}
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
    assert d.issues == []
    # min over the two stacks, not the (conservative) product of both depths
    lr = r["time_in"].lr
    assert isinstance(lr, Envelope)
    for outer, mid in ((16, 4), (4, 16), (9, 9)):
        expected = max(outer, mid) ** -0.5          # the deeper stack binds
        assert abs(lr.value({"width": 1, "depth_outer": outer, "depth_mid": mid}) - expected) < 1e-12
    assert r["enc.wq"].lr == Mono.of(width=-1, depth_outer="-1/2")
    assert r["mid.wq"].lr == Mono.of(width=-1, depth_mid="-1/2")
    assert r["merge"].lr == r["split"].lr == n(-1)


@pytest.mark.slow
def test_hdit_depth_from_code_gives_each_stack_its_own_axis():
    """From ordinary code with the stacks declared: each stack's zero-initialised output projections
    get lr ~ 1/L of that stack's own depth; nothing else carries a depth factor in its lr."""
    t = trace(HDiT, lambda m: (torch.randn(2, 3, 32, 32), torch.randn(2, 1)), (32, 64), {"x": "BCHW", "c_noise": "BF"},
              stacks={"down": "depth_outer", "up": "depth_outer", "mid": "depth_mid"}, check=False)
    d = derive(t.graph)
    r = parameterize(d, ADAM)
    assert d.issues == [] and d.lazy() == {}
    for name, axis in (("down.0.attn.out_proj.weight", "depth_outer"), ("up.0.ff.down_proj.weight", "depth_outer"),
                       ("mid.0.ff.down_proj.weight", "depth_mid")):
        assert r[name].lr == n(-1) + Mono.of(**{axis: -1}), name
    for name in ("time_in.weight", "mapping.down_proj.weight", "merge.proj.weight", "split.proj.weight",
                 "down.0.attn.qkv_proj.weight", "mid.0.attn.qkv_proj.weight"):
        assert r[name].lr == n(-1), name


@pytest.mark.slow
def test_hdit_stacks_found_by_building_two_depths():
    """Building at depth_outer 1 and 2 adds down.1 and up.1 (two stacks on one axis), depth_mid adds mid.1:
    the stacks found are the ones declared above, with the same rules."""
    images = lambda m: (torch.randn(2, 3, 32, 32), torch.randn(2, 1))  # noqa: E731
    layouts = {"x": "BCHW", "c_noise": "BF"}
    declared = trace(HDiT, images, (32, 64), layouts,
                     stacks={"down": "depth_outer", "up": "depth_outer", "mid": "depth_mid"}, check=False)
    found = trace(lambda width, depth_outer, depth_mid: HDiT(width, depth_outer=depth_outer, depth_mid=depth_mid),
                  images, None, layouts, axes={"width": (32, 64), "depth_outer": (1, 2), "depth_mid": (1, 2)},
                  check=False)
    assert found.stacks == declared.stacks and found.bases == declared.bases
    r_declared, r_found = (parameterize(derive(t.graph), ADAM) for t in (declared, found))
    assert r_declared.keys() == r_found.keys()
    for k in r_declared:
        assert (r_found[k].init_std, r_found[k].lr, r_found[k].eps) == \
            (r_declared[k].init_std, r_declared[k].lr, r_declared[k].eps), k


def test_couplings_only_where_a_quantity_feeds_several_stacks(hdit_derivation, hdit_half_derivation):
    from .models import deep_transformer
    assert derive(deep_transformer(branch_scale=Mono.of(depth="-1/2")), init_independent_of=("depth",)).coupled == []
    assert hdit_derivation.coupled == []
    coupled = hdit_half_derivation.coupled
    assert coupled and all(c.startswith(("mu[time_in]", "mu[map", "grad[time_in]", "grad[map")) for c in coupled)
    # its gradient sums over every block of both stacks (read once per block, `solve._repeated_reads`): L blocks of
    # L^-1/2 each add coherently in training, so the deeper stack dominates (one block's contribution, L^-1/2, made
    # the shallower one dominate before the sum over blocks was counted)
    grads = [c for c in coupled if c.startswith("grad[")]
    assert grads and all("max(depth_outer^(1/2) n^-1, depth_mid^(1/2) n^-1)" in c for c in grads)


@pytest.mark.slow
def test_independent_level_widths_derive_cross_level_rules():
    """width_outer and width_mid as separate axes: merge (outer -> middle) is a readout along the
    outer axis and an input layer along the middle axis, so init and lr ~ 1/width_outer; split is the
    mirror image; each level's own weights see only their own axis; nothing couples."""
    t = trace(HDiT, lambda m: (torch.randn(2, 3, 32, 32), torch.randn(2, 1)), None, {"x": "BCHW", "c_noise": "BF"},
              axes={"width_outer": (32, 64), "width_mid": (64, 128)}, check=False)
    d = derive(t.graph)
    r = parameterize(d, ADAM)
    assert d.issues == [] and d.lazy() == {} and d.coupled == []
    o = lambda p: Mono.of(width_outer=p)  # noqa: E731
    m = lambda p: Mono.of(width_mid=p)    # noqa: E731
    assert (r["merge.proj.weight"].init_std, r["merge.proj.weight"].lr) == (o(-1), o(-1))
    assert (r["split.proj.weight"].init_std, r["split.proj.weight"].lr) == (m(-1), m(-1))
    assert r["down.0.attn.qkv_proj.weight"].lr == o(-1) and r["mid.0.attn.qkv_proj.weight"].lr == m(-1)
    assert r["mid.0.attn.norm.linear.weight"].lr == o(-1)       # fan-in: the (outer-width) conditioning


@pytest.mark.slow
def test_hdit_remaining_execution_diagnostic_names_parameter():
    with pytest.raises(FrontendError, match=r"parameter 'split\.fac' has shapes \[\(1,\)\], but the graph stores \(\)"):
        trace(HDiT, lambda _: (torch.randn(2, 3, 32, 32), torch.randn(2, 1)),
              (32, 64), {"x": "BCHW", "c_noise": "BF"})


@pytest.mark.slow
def test_hdit_rotary_executes_after_zero_projection_is_perturbed():
    from .hdit import SelfAttentionBlock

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
                   (32, 64), {"x": "BTF"})
    assert any(op.kind == "scale" and op.attrs.get("base_factor") == -1 for op in traced.graph.ops)


@pytest.mark.slow
def test_hdit_attention_executes_physical_qkv_slices():
    from .hdit import SelfAttentionBlock

    def build(width):
        block = SelfAttentionBlock(width, 16, width, 2)
        with torch.no_grad():
            torch.nn.init.normal_(block.out_proj.weight, std=0.1)
            torch.nn.init.normal_(block.norm.linear.weight, std=0.1)
        return block

    traced = trace(build, lambda block: (torch.randn(2, 2, 2, block.d_model), torch.randn(2, block.d_model)),
                   (32, 64), {"x": "BHWF", "cond": "BF"})
    selections = {interval for op in traced.graph.ops for interval in op.attrs.get("select", {}).values()}
    assert {(Fraction(0), Fraction(1, 3)), (Fraction(1, 3), Fraction(2, 3)),
            (Fraction(2, 3), Fraction(1))} <= selections
