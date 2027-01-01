"""HDiT: an exotic architecture through the frontend (widths, depth stacks, zero gates) and as a multi-stack depth graph.
`hdit_graph`'s single-width per-stack rules at alpha = 1 are the derivation golden's (`golden/derivation/hdit.txt`)."""
import pickle
from functools import partial

import pytest
import torch

from tensor_engine import ADAM, Envelope, Mono, derive, parameterize, rule_memo, solve
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.assumptions import Checked
from tensor_engine.exponents import mono_max, mono_min
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import trace
from tensor_engine.provenance import memoized, zero_set

from tensor_engine.model_zoo.hdit import HDiT
from tensor_engine.model_zoo.models import hdit_graph
from tests.cached import cache
from tools.behaviour_dump import graph_lines


n = lambda p: Mono.of(width=p)  # noqa: E731
IMAGE = 16
LAYOUTS = {"x": "BCHW", "c_noise": "BF"}
DEPTHS = ("depth_outer", "depth_mid")
STACKS = {"down": "depth_outer", "up": "depth_outer", "mid": "depth_mid"}
build_hdit = partial(HDiT, image=IMAGE)


def images(_model):
    """One 16×16 image and its noise level, giving 8×8 outer and 4×4 middle token grids."""
    return torch.randn(1, 3, IMAGE, IMAGE), torch.randn(1, 1)


def traced(build=build_hdit, **kwargs):
    # check=False: missing executable rule for HDiT's sliced-feature physical reshape (todo P0.10.1).
    widths = None if "axes" in kwargs else (32, 64)
    return trace(build, images, widths, LAYOUTS, check=False, **kwargs)


def derivation_inputs(graph):
    """Everything `derive` reads of a graph: its ops, parameters and losses (`graph_lines`) and the rest of its state."""
    fields = ("counts", "positions", "uses", "batch", "step_batch", "blind_axes", "dims", "unit_tensors", "stated",
              "least_built", "base_uses", "base_depths", "init_laws", "init_constants")
    return (graph_lines(graph), repr(list(graph.params.values())), [repr(o) for o in graph.objectives.values()],
            graph.depth_tied, [pickle.dumps(getattr(graph, f)) for f in fields],
            [t.name for t in graph.return_inputs],
            [(o.stream_input, o.stream_role, repr(o.own_pairs)) for o in graph.ops],
            [(n, repr(t.dims), t.encoding, repr(t.layout), t.origin) for n, t in graph.tensors.items()],
            [(p.name, p.init_use and p.init_use.output.name) for p in graph.params.values()])


def random_gates(width):
    """HDiT with its AdaRMSNorm linears and its readout drawn N(0, 1 / fan_in) instead of zero."""
    model = build_hdit(width)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.linear.weight") or name == "patch_out.proj.weight":
                torch.nn.init.normal_(p, std=p.shape[1] ** -0.5)
    return model


@cache
def declared_stacks(build=build_hdit):
    """HDiT (``build(width)``) traced with its stacks declared, its derivation and rules; the tests only read them."""
    t = traced(build, stacks=STACKS)
    d = derive(t.graph, optimizer=ADAM)
    return t, d, parameterize(d, ADAM)


@cache
def init_reading(build=build_hdit):
    """The init-scale reading eps reads, under `derive_for`'s memo scopes (otherwise recomputed, several minutes)."""
    d = declared_stacks(build)[1]
    with memoized(zero_set(d)), rule_memo.scope():
        return solve._at_other_scale(d)


@pytest.fixture(scope="module")
def declared():
    return declared_stacks()


# P155's confirmed cells: the mapping network, whose gradient reaches it through every block's zero-init AdaRMSNorm
# linear, and split.fac, read out through the zero-init patch_out
P155_CELLS = {"mapping": ("time_in.weight", "mapping_in.weight", "mapping.norm.weight", "mapping.up_proj.weight",
                          "mapping.down_proj.weight", "mapping_out.weight"),
              "split.fac": ("split.fac",)}


@pytest.mark.parametrize("cell", P155_CELLS)
def test_hdit_zero_gated_eps_tracks_the_trained_gradient(cell):
    """Blind test P155: these gradients are exactly zero until the zero-init gate has stepped, and from then on carry
    what the gate was built from, so the depth (mapping) and width (fac) sums add coherently from their first nonzero
    step. Their eps is their trained gradient, which their init reading agrees with (it read the gates as random:
    max(depth_outer, depth_mid)^-1/2 lower for the mapping network, n^-1/2 for fac)."""
    d, at_init = declared_stacks()[1], init_reading()
    for name in P155_CELLS[cell]:
        r = d.params[name]
        assert r.eps_gradient == r.grad == at_init.params[name].grad, name


@pytest.mark.parametrize("cell", P155_CELLS)
def test_hdit_random_gates_keep_the_init_reading(cell):
    """Negative control: with the AdaRMSNorm linears and the readout random, the init reading is the first steps'
    regime, strictly below the trained gradient, and sets eps."""
    d, at_init = declared_stacks(random_gates)[1], init_reading(random_gates)
    for name in P155_CELLS[cell]:
        r = d.params[name]
        assert r.eps_gradient == at_init.params[name].grad != r.grad and r.eps_gradient.le(r.grad), name


def test_hdit_traces_and_each_stack_gets_its_own_depth_rules(declared):
    """Token merge/split, AdaRMSNorm from a mapping network, cosine attention with per-head scales, lerp skips, GEGLU,
    zero-init projections, traced from ordinary PyTorch code: the zero-initialised output projections get lr ~ 1/L of
    their own stack's depth, and nothing else carries a depth factor in its lr."""
    _, d, r = declared
    assert d.unresolved == [] and d.lazy() == {}
    for name in ("down.0.attn.qkv_proj.weight", "merge.proj.weight", "split.proj.weight", "mapping.up_proj.weight",
                 "mid.0.attn.qkv_proj.weight"):
        assert (r[name].init_std, r[name].lr) == (n("-1/2"), n(-1)), name
    # zero-initialised in HDiT (out/down projections, AdaNorm linears): init stays 0
    for name, axis in (("down.0.attn.out_proj.weight", "depth_outer"), ("up.0.ff.down_proj.weight", "depth_outer"),
                       ("mid.0.ff.down_proj.weight", "depth_mid")):
        assert (r[name].init_std, r[name].lr) == (None, n(-1) + Mono.of(**{axis: -1})), name
    assert (r["down.0.attn.norm.linear.weight"].init_std, r["down.0.attn.norm.linear.weight"].lr) == (None, n(-1))
    for name in ("time_in.weight", "mapping.down_proj.weight"):
        assert r[name].lr == n(-1), name
    assert r["patch_in.proj.weight"].lr == Mono()                     # fixed 3x2x2 fan-in
    assert (r["patch_out.proj.weight"].init_std, r["patch_out.proj.weight"].lr) == (None, n(-1))
    scale = r["down.0.attn.scale"]          # per-head vector behind the zero out_proj: its init reading is trained
    assert scale.lr == Mono() and scale.eps == d.params["down.0.attn.scale"].eps_gradient == d.params[
        "down.0.attn.scale"].grad
    assert r["split.fac"].lr == Mono()


def test_hdit_stacks_found_by_building_two_depths(declared):
    """Building at depth_outer 1 and 2 adds down.1 and up.1 (two stacks on one axis), depth_mid adds mid.1: the graph
    found is the declared one, so it derives the declared rules."""
    t, _, _ = declared
    found = traced(axes={"width": (32, 64), "depth_outer": (1, 2), "depth_mid": (1, 2)})
    assert found.stacks == t.stacks and found.bases == t.bases
    assert derivation_inputs(found.graph) == derivation_inputs(t.graph)


def test_independent_level_widths_derive_cross_level_rules():
    """width_outer and width_mid as separate axes: merge (outer -> middle) is a readout along the
    outer axis and an input layer along the middle axis, so lr ~ 1/width_outer and, per axis, init ~ 1/width_outer;
    split is the mirror image. Their inits couple the two axes: min(fan_in^-1/2, fan_out^1/2 / fan_in), which on the
    diagonal is the one-width trace's n^-1/2 (above), not the per-axis product's 1/n. Each level's own weights see only
    their own axis."""
    t = traced(axes={"width_outer": (32, 64), "width_mid": (64, 128)})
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


def test_four_axis_mid_stack_is_sized_by_its_trained_stream():
    """Widths and stack depths on four axes: the middle stack's stream starts at merge's output (w_outer^-1/2 at init
    along w_outer, Theta(1) after merge's first update), so its writers' lr is L_mid^-1 w_mid^-1 on every ray, with no
    w_outer factor; merge's and split's inits are the certified two-width envelopes."""
    t = traced(axes={"width_outer": (32, 64), "width_mid": (64, 128), "depth_outer": (1, 2), "depth_mid": (1, 2)})
    d = derive(t.graph, optimizer=ADAM)
    r = parameterize(d, ADAM)
    assert d.unresolved == [] and d.joint_optimality_unchecked == []
    for name in ("mid.0.attn.out_proj.weight", "mid.0.ff.down_proj.weight"):
        assert r[name].lr == Mono.of(depth_mid=-1, width_mid=-1), name
    o = lambda p: Mono.of(width_outer=p)  # noqa: E731
    m = lambda p: Mono.of(width_mid=p)    # noqa: E731
    assert r["merge.proj.weight"].init_std == mono_min([o("-1/2"), o(-1) + m("1/2")])
    assert r["split.proj.weight"].init_std == mono_min([m("-1/2"), m(-1) + o("1/2")])


def test_shared_conditioning_couples_stack_depths():
    """With alpha = 1/2 stacks, the mapping network's output reaches every block of every stack,
    so its lr must shrink with both depths; each stack's own weights see only their own depth."""
    # alpha = 1/2 in both stacks: each stack's branch scale imposed as depth^-1/2
    d = derive(hdit_graph(Mono.of(depth_outer="-1/2"), Mono.of(depth_mid="-1/2")), init_independent_of=DEPTHS,
               optimizer=ADAM)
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
    assert all(label.startswith(("mu[time_in]", "mu[map")) for label in d.coupled)
    assert d.joint_optimality_unchecked == []
    # its gradient sums over every block of both stacks (read once per block, `solve._repeated_reads`): L blocks of
    # L^-1/2 each add coherently in training, so the deeper stack dominates (one block's contribution, L^-1/2, made
    # the shallower one dominate before the sum over blocks was counted)
    shared = [r for name, r in d.params.items() if name.startswith(("time_in", "map"))]
    expected = mono_max([Mono.of(depth_outer="1/2", width=-1), Mono.of(depth_mid="1/2", width=-1)])
    assert shared and all(r.grad == expected for r in shared)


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
