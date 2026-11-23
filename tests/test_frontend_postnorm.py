"""A post-norm block (``x = LN(x + f(x))`` twice) traces as one residual stream whose norms map it."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.errors import FrontendError, UnsupportedMeasurementError
from tensor_engine.model_zoo.models import prenorm_mlp_stack
from tensor_engine.frontend import _Builder, _check_graph, _exact_record, _symbolic_trace, trace
from tensor_engine.roles import blocks
from tensor_engine.validate import module_conformance, off, powered_seeds
from tests.test_module_conformance import MODULE_SIZES

DEPTH_SEEDS = powered_seeds(14)     # the power rule's need at these sizes (`Check.seeds_needed`, measured at 8 seeds)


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


@pytest.mark.parametrize("block", [BranchFirstBlock, PostActivationBlock])
def test_other_ways_to_write_a_mapped_stream_trace_alike(block):
    assert updates(traced_with(block)) == ["residual", "stream_map", "residual", "stream_map"]


def test_a_block_mapping_its_stream_first_traces_as_one_stream():
    assert updates(traced_with(MapFirstBlock)) == ["stream_map", "residual", "stream_map", "residual"]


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


def test_a_trailing_retraction_maps_the_stream_and_its_step_gets_the_normalised_residuals_depth_rules():
    traced = trace(Retracted, example, None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)})
    assert updates(traced) == ["residual", "stream_map"]
    step = parameterize(derive_for(traced.graph, ADAM), ADAM)["blocks.0.step"]
    zoo = prenorm_mlp_stack(stream="normalized")
    reference = parameterize(derive_for(zoo, ADAM), ADAM)["step"]
    assert [m.get("depth") for m in (step.init_std, step.lr)] == [m.get("depth") for m in (reference.init_std, reference.lr)]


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
    """The shipped path on the module itself over 2-8 blocks; a norm's value before its bias has no FX node, which is
    refused by name unless allowed."""
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    with pytest.raises(UnsupportedMeasurementError, match="no FX node observes them .*allow_unobservable=True"):
        module_conformance(PostNorm, example, traced, derivation, rules, ADAM, ratios={"depth": (2, 4, 8)}, seeds=1)
    result = module_conformance(PostNorm, example, traced, derivation, rules, ADAM,
                                ratios={"depth": (2, 4, 8)}, seeds=DEPTH_SEEDS, allow_unobservable=True)
    assert {(u.quantity, u.name) for u in result.unobservable if u.axis == "depth"} >= {
        ("forward", "blocks.0.first_norm.weight"), ("forward", "blocks.0.second_norm.weight")}
    assert off(result["depth"], MODULE_SIZES) == []


class MixedStream(PostNormBlock):
    """A block ending in its own linear map of the stream: a new coordinate space each block, not a residual stream."""
    def __init__(self, width):
        super().__init__(width)
        self.mix = nn.Linear(width, width)

    def forward(self, x):
        return self.mix(super().forward(x))


@pytest.mark.parametrize("kwargs", [
    dict(axes={"width": (16, 32), "depth": (1, 2)}),
    dict(axes={"width": (16, 32), "depth": (1, 2)}, check=False),
    dict(axes={"width": (16, 32)}, stacks={"blocks": "depth"}),         # declared: no deeper build
])
def test_a_block_handing_on_something_other_than_its_stream_is_refused(kwargs):
    """Refused from the traced block alone, whatever is executed."""
    with pytest.raises(FrontendError, match="computed from the stack's stream .* but not the stream"):
        trace(stack(MixedStream), example, None, {"x": "BF"}, **kwargs)


def test_the_deeper_build_is_executed_against_the_block_repeated(monkeypatch):
    """The numerical backstop of the structural refusal above, alone: the block's last stream update fed back is not
    the two-block build."""
    monkeypatch.setattr(_Builder, "refuse_other_feedback", lambda self, n: None)
    with pytest.raises(FrontendError, match="at the depth=2 build: the graph's one block repeated does not"):
        trace(stack(MixedStream), example, None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)})


def test_the_depth_premise_names_its_witness(traced):
    declared = trace(PostNorm, example, None, {"x": "BF"}, axes={"width": (16, 32)}, stacks={"blocks": "depth"})

    def premise(t):
        (found,) = [s for s in t.graph.stated if s.name == "structural depth depth"]
        return found.statement

    assert "executes the depth=2 build" in premise(traced)
    assert "No deeper build was executed" in premise(declared)
