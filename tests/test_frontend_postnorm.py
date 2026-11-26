"""A post-norm block (``x = LN(x + f(x))`` twice) traces as one residual stream whose norms map it."""
import copy

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, MUON, derive_for, parameterize
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import (_block_calls, _check_graph, _check_stack_edges, _exact_record, _fx_trace,
                                    _stream_leaves, _symbolic_trace, trace)
from tensor_engine.primitives.stream_map import TRANSPORT
from tensor_engine.roles import blocks
from tensor_engine.validate import module_conformance, off, powered_seeds
from tests.test_batch_norm_statistics import Stack as BatchNormStack
from tests.test_module_conformance import MODULE_SIZES

DEPTH_SEEDS = powered_seeds(24)     # the largest `Check.seeds_needed` at these sizes (the decay rows, at 18 seeds)


class Branch(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(width, 2 * width)
        self.down = nn.Linear(2 * width, width)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


class PostNormBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first, self.second = Branch(width), Branch(width)
        self.first_norm, self.second_norm = nn.LayerNorm(width), nn.LayerNorm(width)

    def forward(self, x):
        x = self.first_norm(x + self.first(x))
        return self.second_norm(x + self.second(x))


class PreNormBlock(PostNormBlock):
    def forward(self, x):
        x = x + self.first(self.first_norm(x))
        return x + self.second(self.second_norm(x))


class BranchFirstBlock(PostNormBlock):
    """The branch as the add's first operand, behind a dropout; `torch.add` for the second."""
    def __init__(self, width):
        super().__init__(width)
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        x = self.first_norm(self.drop(self.first(x)) + x)
        return self.second_norm(torch.add(x, self.second(x)))


class PostActivationBlock(PostNormBlock):
    def forward(self, x):
        x = torch.relu(x + self.first(x))
        return torch.relu(x + self.second(x))


class MapFirstBlock(PostNormBlock):
    """The norm on the carried state at the block's start (``z = LN(x); z + f(z)``); a shape read of the stream."""
    def forward(self, x):
        z = self.first_norm(x)
        x = z + self.first(z)
        z = self.second_norm(x).reshape(x.size(0), -1)
        return z + self.second(z)


class PostNorm(nn.Module):
    block = PostNormBlock

    def __init__(self, width=16, depth=1):
        super().__init__()
        self.embed = nn.Linear(8, width)
        self.embed_norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList(self.block(width) for _ in range(depth))
        self.head = nn.Linear(width, 4)

    def forward(self, x):
        x = self.embed_norm(self.embed(x))
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def example(model):
    return (torch.randn(32, 8),)


def stack(block):
    return type("Stack", (PostNorm,), {"block": block})


def traced_with(block):
    """`PostNorm` with ``block``s, its graph checked against the module at depths 1 and 2 (`trace`)."""
    return trace(stack(block), example, None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)})


@pytest.fixture(scope="module")
def traced():
    return traced_with(PostNormBlock)


def updates(traced) -> list[str]:
    (block,) = blocks(traced.graph).values()
    return [op.kind for op in block.updates]


class AffineTailBlock(PostNormBlock):
    """The norm written as ``F.layer_norm`` with the module's gain and bias."""
    def forward(self, x):
        x = self.first_norm(x + self.first(x))
        norm = self.second_norm
        return F.layer_norm(x + self.second(x), norm.normalized_shape, norm.weight, norm.bias)


@pytest.mark.parametrize("block", [BranchFirstBlock, AffineTailBlock])
def test_other_ways_to_write_a_mapped_stream_trace_alike(block):
    assert updates(traced_with(block)) == ["residual", "stream_map", "residual", "stream_map"]


class NegativeGainBlock(PostNormBlock):
    def __init__(self, width):
        super().__init__(width)
        with torch.no_grad():
            self.second_norm.weight.fill_(-1.0)


@pytest.mark.parametrize("block", [PostActivationBlock, NegativeGainBlock])
def test_a_map_outside_the_proved_class_is_refused(block):
    """A rectifier pins no scale and composes with a norm to an expanding map; a negative gain flips the stream in
    every block (its sign read from the traced init, `Graph.init_constants`)."""
    with pytest.raises(FrontendError, match="no map of it `roles.maps_stream` admits"):
        traced_with(block)


def test_a_block_mapping_its_stream_first_traces_as_one_stream():
    traced = traced_with(MapFirstBlock)
    assert updates(traced) == ["stream_map", "residual", "stream_map", "residual"]
    stated = derive_for(traced.graph, ADAM).param_stated
    # the second branch writes after the last map: its writes reach the next block's first through the feedback edge
    assert all(TRANSPORT in stated[f"blocks.0.second.{part}"] for part in ("up.weight", "down.weight"))


class RetractedBlock(nn.Module):
    """nGPT's update written out: an interpolation toward the normalised branch, then the retraction."""
    def __init__(self, width):
        super().__init__()
        self.up, self.down = nn.Linear(width, 2 * width, bias=False), nn.Linear(2 * width, width, bias=False)
        self.step = nn.Parameter(torch.full((width,), 0.05))

    def forward(self, x):
        h = F.normalize(self.down(torch.relu(self.up(x))), dim=-1)
        return F.normalize(x + self.step * (h - x), dim=-1)


class Retracted(nn.Module):
    def __init__(self, width=16, depth=1):
        super().__init__()
        self.embed = nn.Linear(8, width, bias=False)
        self.blocks = nn.ModuleList(RetractedBlock(width) for _ in range(depth))
        self.head = nn.Linear(width, 4, bias=False)

    def forward(self, x):
        x = F.normalize(self.embed(x), dim=-1)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def test_a_trailing_retraction_traces_as_a_residual_and_a_map():
    """The topology only: the interpolation is an ordinary residual with a learned factor in its branch, not the
    normalised residual's rule (`residual.sum_rule`: its depth memory min(L, c^-2) is not claimed here)."""
    traced = trace(Retracted, example, None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)})
    assert updates(traced) == ["residual", "stream_map"]
    assert not any(op.attrs.get("normalized") for op in traced.graph.ops if op.kind == "residual")


class Conditioned(nn.Module):
    """``z = LN(x); z + f(z + cond)``: the add inside the branch reads the stream and an outside value."""
    def __init__(self, width=16, depth=1):
        super().__init__()
        self.embed, self.cond = nn.Linear(8, width), nn.Linear(8, width)
        self.blocks = nn.ModuleList(ConditionedBlock(width) for _ in range(depth))
        self.head = nn.Linear(width, 4)

    def forward(self, x):
        cond, h = self.cond(x), self.embed(x)
        for block in self.blocks:
            h = block(h, cond)
        return self.head(h)


class ConditionedBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm, self.f = nn.LayerNorm(width), Branch(width)

    def forward(self, x, cond):
        z = self.norm(x)
        return z + self.f(z + cond)


def test_the_stream_is_what_the_blocks_output_is_carried_from():
    """Not the conditioning vector the branch adds to it, which is no update of the stream either: it is read once per
    block like any branch input, so its rules are the embedding's."""
    traced = trace(Conditioned, example, None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)})
    (block,) = blocks(traced.graph).values()
    assert block.stream.producer.inputs[0].name == "embed.bias"
    assert updates(traced) == ["stream_map", "residual"]
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    for part in ("weight", "bias"):
        assert (rules[f"cond.{part}"].init_std, rules[f"cond.{part}"].lr) == (
            rules[f"embed.{part}"].init_std, rules[f"embed.{part}"].lr)


def test_a_pre_norm_block_has_no_map():
    assert updates(traced_with(PreNormBlock)) == ["residual", "residual"]


def test_the_branches_get_their_pre_norm_rules(traced):
    """A branch at c = L^-1 moves the post-add norm's divisor by a factor 1 + O(c) (O(c n^-1/2) at init, O(c) once
    aligned with the stream), no exponent: its rules are the pre-norm block's (HyperP's `thm:depth_scaling_fnorm` part
    3, `docs/papers/hyperp.md`, an upper bound with gains and biases left out)."""
    post = parameterize(derive_for(traced.graph, ADAM), ADAM)
    pre_graph = traced_with(PreNormBlock).graph
    pre = parameterize(derive_for(pre_graph, ADAM), ADAM)
    branches = [name for name in pre_graph.params if ".first." in name or ".second." in name]
    assert len(branches) == 8
    for name in branches:
        assert (post[name].init_std, post[name].lr, post[name].eps, post[name].weight_decay) == (
            pre[name].init_std, pre[name].lr, pre[name].eps, pre[name].weight_decay), name


def test_both_adds_update_one_stream_and_the_norms_map_it(traced):
    graph = traced.graph
    (block,) = blocks(graph).values()
    assert updates(traced) == ["residual", "stream_map", "residual", "stream_map"]
    for update in block.updates[1:]:        # each reads the stream where the update before it left it
        assert update.inputs[0] is block.updates[block.updates.index(update) - 1].output
    in_block = {op.param.name for op in block.ops if op.param is not None}
    assert in_block == {name for name in graph.params if name.startswith("blocks.0.")}


@pytest.mark.parametrize("depth", [2, 3])
def test_the_graph_executes_the_module_at_depth(traced, depth):
    """`frontend._check_graph` at ``depth`` blocks: the graph's repeated block is the module's."""
    torch.manual_seed(0)
    model = PostNorm(16, depth)
    with torch.no_grad():
        for p in model.parameters():        # off the init's symmetric point: gains not one, biases not zero
            p.add_(0.3 * torch.randn_like(p))
    inputs = example(model)
    gm = _symbolic_trace(model, inputs)
    _check_graph(traced, model, inputs, gm, _exact_record(gm, inputs), traced.ratios({"width": 16, "depth": depth}))


def test_the_two_branches_and_the_two_maps_get_the_same_rules(traced):
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)

    def coefficients(name):
        r = rules[name]
        return r.init_std, r.lr, r.eps, r.weight_decay

    for part in ("up.weight", "up.bias", "down.weight", "down.bias"):
        assert coefficients(f"blocks.0.first.{part}") == coefficients(f"blocks.0.second.{part}")
    for part in ("weight", "bias"):
        assert coefficients(f"blocks.0.first_norm.{part}") == coefficients(f"blocks.0.second_norm.{part}")
    # a norm outside the stack writes once, one in it at every block: their lrs differ by the stream's depth
    (depth,) = {op.attrs["depth"] for op in traced.graph.ops if op.kind == "stream_map"}
    assert rules["blocks.0.first_norm.weight"].lr + depth == rules["embed_norm.weight"].lr


def test_module_conformance_along_depth(traced):
    """The shipped path on the module itself over 2-8 blocks, every quantity observed (a norm's value before its bias
    too, `Traced.internal_nodes`)."""
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    result = module_conformance(PostNorm, example, traced, derivation, rules, ADAM, ratios={"depth": (2, 4, 8)},
                                seeds=DEPTH_SEEDS)
    assert not result.unobservable
    assert off(result["depth"], MODULE_SIZES) == []


class MixedStream(PostNormBlock):
    """A block ending in its own linear map of the stream: a new coordinate space each block, not a residual stream."""
    def __init__(self, width):
        super().__init__(width)
        self.mix = nn.Linear(width, width)

    def forward(self, x):
        return self.mix(super().forward(x))


DECLARED = [dict(axes={"width": (16, 32)}, stacks={"blocks": "depth"}),       # no deeper build
            dict(axes={"width": (16, 32), "depth": (1, 2)}, check=False)]        # nothing executed


def test_a_block_handing_on_a_linear_map_of_its_stream_is_refused():
    with pytest.raises(FrontendError, match="no map of it `roles.maps_stream` admits"):
        trace(stack(MixedStream), example, None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)})


@pytest.mark.parametrize("kwargs", DECLARED)
def test_it_is_refused_from_the_traced_block_alone(kwargs):
    with pytest.raises(FrontendError, match="no map of it `roles.maps_stream` admits"):
        trace(stack(MixedStream), example, None, {"x": "BF"}, **kwargs)


class BesideBlock(PostNormBlock):
    """Returns a value computed beside the stream, then the stream: the module may feed back either."""
    def forward(self, x, cond):
        return cond.relu(), super().forward(x)


class Beside(PostNorm):
    block = BesideBlock

    def __init__(self, width=16, depth=1):
        super().__init__(width, depth)
        self.cond = nn.Linear(8, width)

    def forward(self, x):
        cond, h = self.cond(x), self.embed_norm(self.embed(x))
        for block in self.blocks:
            h, out = block(h, cond)         # the beside value is fed back, the stream goes to the head
        return self.head(out)


def test_a_value_beside_the_stream_with_its_features_is_refused_from_the_traced_block_alone():
    """Unread in a one-block trace, not computed from the stream: the feedback edge cannot be told from it."""
    with pytest.raises(FrontendError, match="nothing in this trace reads .*where the block's last stream update is"):
        trace(Beside, example, None, {"x": "BF"}, **DECLARED[0])


class EarlyBlock(PostNormBlock):
    """Hands on the stream before its last update, which it returns beside it."""
    def forward(self, x):
        x = self.first_norm(x + self.first(x))
        return x, self.second_norm(x + self.second(x))


class Early(PostNorm):
    block = EarlyBlock

    def forward(self, x):
        x = self.embed_norm(self.embed(x))
        for block in self.blocks:
            x, later = block(x)
        return self.head(x) + self.head(later)


def test_a_block_handing_on_an_earlier_state_of_its_stream_is_refused():
    """The graph's repeated block feeds back its last update (`roles.Block.output`), the module another value; with
    no deeper build to wire the blocks by, the traced block alone shows it."""
    with pytest.raises(FrontendError, match="reads .*first_norm.*where the block's last stream update is "
                                            r"\S*second_norm"):
        trace(Early, example, None, {"x": "BF"}, **DECLARED[0])


class PlainBlock(nn.Module):
    """No residual: nothing is carried through the block."""
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(width, width)

    def forward(self, x):
        return torch.relu(self.fc(x))


def test_a_block_without_a_residual_has_no_stream():
    with pytest.raises(FrontendError, match="no residual add found in stacks"):
        trace(stack(PlainBlock), example, None, {"x": "BF"}, **DECLARED[0])


def test_the_depth_premise_names_its_witness(traced):
    declared = trace(PostNorm, example, None, {"x": "BF"}, axes={"width": (16, 32)}, stacks={"blocks": "depth"})

    def premise(t):
        (found,) = [s for s in t.graph.stated if s.name == "structural depth depth"]
        return found.statement

    assert "executes the depth=2 build" in premise(traced)
    assert "No deeper build was executed" in premise(declared)


class ParallelBlock(PostNormBlock):
    """Both branches read the block's input: ``x + f(x) + g(x)``."""
    def forward(self, x):
        return x + self.first(self.first_norm(x)) + self.second(self.second_norm(x))


def test_parallel_branches_update_one_stream():
    graph = traced_with(ParallelBlock).graph
    assert [op.kind for op in graph.ops if op.kind in ("residual", "stream_map")] == ["residual", "residual"]


class ScaledBlock(PostNormBlock):
    scale = 1.0

    def forward(self, x):
        x = self.first_norm(x + self.first(x))
        return self.second_norm(x + self.scale * self.second(x))


class Growing(PostNorm):
    """Each block scales its second branch by its index, which one traced block does not show."""
    block = ScaledBlock

    def __init__(self, width=16, depth=1):
        super().__init__(width, depth)
        for index, block in enumerate(self.blocks):
            block.scale = index + 1.0


def test_a_stack_that_is_not_its_block_repeated_is_refused_at_the_deeper_build():
    with pytest.raises(FrontendError, match="added blocks do not execute the same operations as the base block"):
        trace(Growing, example, None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)})


class BranchOutBlock(PostNormBlock):
    """Returns its branch's write beside the stream; the write is also read inside the block."""
    def forward(self, x):
        write = self.first(x)
        return write, self.first_norm(x + write)


class BranchOut(PostNorm):
    block = BranchOutBlock

    def forward(self, x):
        h = self.embed_norm(self.embed(x))
        for block in self.blocks:
            h, out = block(h)               # the write is fed back, the stream goes to the head
        return self.head(out)


class TupleBlock(nn.Module):
    """Reads a tuple's first element and returns (z.relu(), z): the next block gets the tuple whole."""
    def __init__(self, width):
        super().__init__()
        self.norm = nn.RMSNorm(width)

    def forward(self, pair):
        x = pair[0]
        z = self.norm(x + torch.relu(x))
        return z.relu(), z


class TupleStack(PostNorm):
    block = TupleBlock

    def forward(self, x):
        pair = (self.embed_norm(self.embed(x)), None)
        for block in self.blocks:
            pair = block(pair)
        return self.head(pair[1])


def test_a_value_beside_the_stream_read_inside_the_block_is_refused():
    with pytest.raises(FrontendError, match="block 0 returns 2 tensors of the stream's shape"):
        trace(BranchOut, example, None, {"x": "BF"}, **DECLARED[0])


def test_a_returned_structure_fed_back_whole_is_refused():
    """The graph would feed back z, the module z.relu(): equal on a positive probe, not on the stream."""
    with pytest.raises(FrontendError, match="block 0 returns 2 tensors of the stream's shape"):
        trace(TupleStack, example, None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)})


def test_a_stack_whose_example_batch_differs_at_the_deeper_build_traces():
    """The edge check reads each block call's own stream: a batch of 4 at the base build and 8 at the deeper one."""
    traced = trace(PostNorm, lambda model: (torch.randn(4 * len(model.blocks), 8),), None, {"x": "BF"},
                   axes={"width": (16, 32), "depth": (1, 2)})
    assert updates(traced) == ["residual", "stream_map", "residual", "stream_map"]


def test_the_edge_check_leaves_buffers_and_mode_as_they_were():
    """`_block_calls` runs a training BatchNorm stack: its running statistics are restored, its mode kept."""
    model = BatchNormStack(16, 2).train()
    before = {name: buffer.clone() for name, buffer in model.named_buffers()}
    calls = _block_calls(model, (torch.randn(8, 16),), {"blocks": ("0", "1")})
    assert [(block, tuple(output.shape)) for block, *_, output in calls["blocks"]] == [("0", (8, 16)), ("1", (8, 16))]
    assert all(torch.equal(buffer, before[name]) for name, buffer in model.named_buffers())
    assert model.training and all(block.training for block in model.blocks)


class CachingBlock(PostNormBlock):
    """On its first call fills a buffer registered as None (a lazy cache), registers another and a submodule."""
    def __init__(self, width):
        super().__init__(width)
        self.width = width
        self.register_buffer("cache", None)

    def forward(self, x):
        if self.cache is None:
            self.cache = torch.ones(self.width)
            self.register_buffer("seen", torch.ones(()))
            self.extra = nn.Identity()
        x = self.first_norm(x + self.first(x))
        return self.second_norm(x + self.second(x))


def assert_unfilled(blocks):
    assert blocks
    assert all(block.cache is None for block in blocks)
    assert all("seen" not in block._buffers for block in blocks)
    assert all("extra" not in block._modules for block in blocks)


def test_tracing_leaves_a_lazy_cache_unfilled(monkeypatch):
    """`trace` and `_fx_trace` (fx.Tracer's path, export unreached) undo the forward's cache, buffer and submodule."""
    monkeypatch.setattr(torch._dynamo, "export", lambda *args, **kwargs: pytest.fail("Dynamo export path"))
    built = []

    def build(width, depth):
        built.append(stack(CachingBlock)(width, depth))
        return built[-1]

    trace(build, example, None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)})
    model = stack(CachingBlock)(16, 2)
    _fx_trace(model, example(model))
    assert_unfilled([block for module in [*built, model] for block in module.blocks])


class StatefulBlock(PostNormBlock):
    """Eagerly counts its calls in a buffer, regrows another, swaps a parameter for a new one and fills a cache."""
    def __init__(self, width):
        super().__init__(width)
        self.register_buffer("count", torch.zeros(()))
        self.register_buffer("history", torch.zeros(2))
        self.register_buffer("cache", None)

    def forward(self, x):
        self.count.add_(1)
        self.history.resize_(3).fill_(1)
        self.first_norm.weight = nn.Parameter(2 * self.first_norm.weight.detach())
        self.cache = torch.ones(())
        x = self.first_norm(x + self.first(x))
        return self.second_norm(x + self.second(x))


def test_the_block_probe_restores_values_shapes_and_identities():
    """The eager probe restores a counted buffer, a resized one and a swapped parameter, and the None cache."""
    model = stack(StatefulBlock)(16, 2)
    blocks = list(model.blocks)
    before = [(block.count, block.history, block.first_norm.weight, block.first_norm.weight.detach().clone())
              for block in blocks]
    _block_calls(model, example(model), {"blocks": ("0", "1")})
    for block, (count, history, weight, value) in zip(blocks, before):
        assert block.count is count and float(count) == 0
        assert block.history is history and torch.equal(history, torch.zeros(2))
        assert block.first_norm.weight is weight and torch.equal(weight, value)
        assert block.cache is None


class LazyBlock(PostNormBlock):
    def __init__(self, width):
        super().__init__(width)
        self.lazy = nn.LazyLinear(width)

    def forward(self, x):
        return super().forward(x + self.lazy(x))


def test_the_block_probe_runs_over_uninitialised_parameters():
    """A lazy parameter has no value to snapshot; the probe materialises it in place, which is not undone."""
    model = stack(LazyBlock)(16, 1)
    lazy = model.blocks[0].lazy
    calls = _block_calls(model, example(model), {"blocks": ("0",)})
    assert [block for block, *_ in calls["blocks"]] == ["0"]
    assert model.blocks[0].lazy is lazy and type(lazy) is nn.Linear and lazy.weight.shape == (16, 16)


def test_the_export_path_undoes_the_forwards_cache():
    """`_fx_trace` forced onto Dynamo's export restores the cache, buffer and submodule as fx's path does."""
    model = stack(CachingBlock)(16, 2)
    _fx_trace(model, example(model), use_export=True)
    assert_unfilled(list(model.blocks))


class LateBlock(PostNormBlock):
    """Registers a buffer on its first call and reads it (fx cannot call a submodule registered mid-trace)."""
    def __init__(self, width):
        super().__init__(width)
        self.width = width

    def forward(self, x):
        if "late" not in self._buffers:
            self.register_buffer("late", torch.full((self.width,), 2.0))
        return super().forward(x * self.late)


class RebindingBlock(LateBlock):
    """Rebinds a registered buffer to a new tensor and reads it."""
    def __init__(self, width):
        super().__init__(width)
        self.register_buffer("scale", torch.ones(width))

    def forward(self, x):
        self.scale = torch.full((self.width,), 3.0)
        return PostNormBlock.forward(self, x * self.scale)


class CacheReadingBlock(LateBlock):
    """Fills a buffer registered as None and reads it."""
    def __init__(self, width):
        super().__init__(width)
        self.register_buffer("cache", None)

    def forward(self, x):
        if self.cache is None:
            self.cache = torch.full((self.width,), 2.0)
        return PostNormBlock.forward(self, x * self.cache)


@pytest.mark.parametrize("block, name, before, made", [(LateBlock, "late", None, 2.0),
                                                       (RebindingBlock, "scale", 1.0, 3.0),
                                                       (CacheReadingBlock, "cache", None, 2.0)])
def test_what_the_traced_forward_makes_and_the_graph_reads_is_the_graph_modules_alone(block, name, before, made,
                                                                                         monkeypatch):
    """fx's path: the module's slot is as it was, the graph module carries the forward's tensor, runs as eager does."""
    monkeypatch.setattr(torch._dynamo, "export", lambda *args, **kwargs: pytest.fail("Dynamo export path"))
    model = stack(block)(16, 1)
    twin, inputs = copy.deepcopy(model), example(model)
    original = model.blocks[0]._buffers.get(name)
    gm = _fx_trace(model, inputs)
    assert model.blocks[0]._buffers.get(name) is original
    assert original is None if before is None else torch.equal(original, torch.full((16,), before))
    assert torch.equal(gm.get_buffer(f"blocks.0.{name}"), torch.full((16,), made))
    assert torch.equal(gm(*inputs), twin(*inputs))


class DriftingBlock(PostNormBlock):
    """`PostNormBlock` whose second branch's gradient is 1 + 1e-7 times the function's (its forward value exact)."""
    def forward(self, x):
        x = self.first_norm(x + self.first(x))
        write = self.second(x)
        return self.second_norm(x + write + 1e-7 * (write - write.detach()))


def test_a_small_gradient_mismatch_at_the_deeper_build_is_refused(traced):
    """The second block's gradients off by 1e-7 relative, far above their roundoff: no roundoff stage absorbs it."""
    torch.manual_seed(0)
    model = PostNorm(16, 2)
    inputs = example(model)
    gm = _symbolic_trace(model, inputs)
    ratios = traced.ratios({"width": 16, "depth": 2})
    _check_graph(traced, model, inputs, gm, _exact_record(gm, inputs), ratios)
    drifting = DriftingBlock(16)
    drifting.load_state_dict(model.blocks[1].state_dict())
    model.blocks[1] = drifting
    with pytest.raises(FrontendError, match="parameter gradient differs"):
        _check_graph(traced, model, inputs, gm, _exact_record(gm, inputs), ratios)


class GatedBlock(PostNormBlock):
    def forward(self, gate, x):
        x = self.first_norm(x + self.first(x))
        return self.second_norm(x + self.second(x) * (1 if gate is None else gate))


class LaterGated(PostNorm):
    """The first block gets no gate (None, which has no argument leaf), later ones a stream-shaped gate before the
    stream: the stream is the first call's leaf 0 and a later call's leaf 1."""
    block = GatedBlock

    def forward(self, x):
        x = self.embed_norm(self.embed(x))
        gate = torch.ones_like(x)
        for index, block in enumerate(self.blocks):
            x = block(None if index == 0 else gate, x)
        return self.head(x)


def test_a_block_called_with_arguments_of_another_structure_is_refused():
    """Where a call receives its stream is read from the first call's argument structure, so another is refused (here
    leaf 0 of the later call is the gate, of the stream's shape: read by position alone it would pass)."""
    model = LaterGated(16, 2)
    inputs = example(model)
    calls = _block_calls(model, inputs, {"blocks": ("0", "1")})
    leaves = _stream_leaves(calls, {"blocks": (32, 16)})
    with pytest.raises(FrontendError, match="block 1 is called with arguments structured otherwise"):
        _check_stack_edges(calls, leaves)


class OneLinearPostNormBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc, self.norm = nn.Linear(width, width, bias=False), nn.LayerNorm(width)

    def forward(self, x):
        return self.norm(x + self.fc(x))


class FuzzedPostNorm(nn.Module):
    """Archfuzz's shrunk post-norm repro: no norm before the stack, one bias-free linear branch per block."""
    def __init__(self, width=16, depth=1):
        super().__init__()
        self.embed = nn.Linear(8, width, bias=False)
        self.blocks = nn.ModuleList(OneLinearPostNormBlock(width) for _ in range(depth))
        self.head = nn.Linear(width, 4, bias=False)

    def forward(self, x):
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def test_the_fuzzed_post_norm_stack_conforms_along_depth_under_muon():
    """Archfuzz's post-norm bucket (findings 2026-11-25): without `stream_map` the norm after the block's last add is
    read once after the stack, its gain keeps lr L^0 and every update row along depth is +0.7 to +0.9 off under Muon."""
    traced = trace(FuzzedPostNorm, example, None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)})
    derivation = derive_for(traced.graph, MUON)
    result = module_conformance(FuzzedPostNorm, example, traced, derivation, parameterize(derivation, MUON), MUON,
                                ratios={"depth": (2, 4, 8)}, seeds=DEPTH_SEEDS)
    assert off(result["depth"], MODULE_SIZES) == []


class SphereBlock(nn.Module):
    """nGPT's step written in plain torch: the stream moves towards the branch's direction, then back onto the sphere."""
    def __init__(self, width):
        super().__init__()
        self.fc, self.rate = nn.Linear(width, width, bias=False), nn.Parameter(torch.full((width,), 0.05))

    def forward(self, x):
        return F.normalize(x + self.rate * (F.normalize(self.fc(x), dim=-1) - x), dim=-1)


def test_the_sphere_stacks_gained_start_is_derived_at_its_maps_scale():
    """Archfuzz's sphere stack: its non-lazy rows hold the start's LayerNorm gain at the sphere's n^-1/2 (no norm
    reading the stream gets a row on its init-map change alone, which was infeasible and dropped them), so the map
    keeps its start's scale (`KEEPS_SCALE`)."""
    graph = trace(stack(SphereBlock), example, None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)}).graph
    derivation = derive_for(graph, ADAM)
    assert derivation.lazy() == {}
    maps = [op for op in graph.ops if op.kind == "stream_map"]
    assert maps and all(derivation.forward[op.output.name] == derivation.forward[graph.stream_of(op.output).name]
                        for op in maps)


class GainlessSphereStack(stack(SphereBlock)):
    """The sphere stack's start without a gain: entries O(1), which no rule can bring onto the sphere."""
    def __init__(self, width=16, depth=1):
        super().__init__(width, depth)
        self.embed_norm = nn.LayerNorm(width, elementwise_affine=False)


def test_a_map_off_its_streams_start_scale_leaves_the_stacks_depth_rows_undetermined():
    """An unnormalised start (entries O(1)) mapped onto the unit sphere (n^-1/2) breaks `KEEPS_SCALE`, a width excess.
    Every layer after the first then differs from it, so the depth reading over 2..8 layers falls like L^-1/2 against
    0: the stack's depth rows rest on the premise and are undetermined, naming it."""
    traced = trace(GainlessSphereStack, example, None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)})
    derivation = derive_for(traced.graph, ADAM)
    result = module_conformance(GainlessSphereStack, example, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                ratios={"depth": (2, 4, 8)}, seeds=DEPTH_SEEDS)
    stream = next(c for c in result["depth"] if c.quantity == "forward" and c.name == "blocks.stream")
    assert "keeps its scale" in stream.undetermined
    assert [f for f in off(result["depth"], MODULE_SIZES) if "keeps its scale" not in f] == []
