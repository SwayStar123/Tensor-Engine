"""Frontend rules for the constructs of a multimodal diffusion transformer (SD3's MMDiT): adaptive-norm modulation by
a per-sample conditioning vector, joint attention over concatenated streams, and the unpatchify. Each is a minimal
module beside the same computation in an already supported spelling, with identical derivations; every trace runs the
graph-equals-model check."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import _check_graph, _exact_record, _symbolic_trace, trace

WIDTHS = (8, 16)
HEADS = 2


def _rules(graph):
    return {name: (rule.multiplier, rule.init_std, rule.lr, rule.eps, rule.weight_decay)
            for name, rule in parameterize(derive_for(graph, ADAM), ADAM).items()}


def _heads(x):
    return x.view(x.shape[0], -1, HEADS, x.shape[-1] // HEADS).transpose(1, 2)


def _tokens(x):
    return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], -1)


class _AdaNorm(nn.Module):
    """adaLN-Zero: ``linear(silu(cond))`` chunked into a shift, a scale and a gate per sample, broadcast over the
    positions around a self-attention; ``spelling`` "offset" writes ``norm(x) * (1 + scale)``, "expanded" its
    expansion ``norm(x) + norm(x) * scale``."""

    def __init__(self, width, spelling):
        super().__init__()
        self.spelling = spelling
        self.embed = nn.Linear(4, width)
        self.cond = nn.Linear(4, width)
        self.modulation = nn.Linear(width, 3 * width)
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width) for _ in range(4))
        self.out = nn.Linear(width, 3)

    def forward(self, x, c):
        h = self.embed(x)
        shift, scale, gate = self.modulation(F.silu(self.cond(c))).chunk(3, dim=1)
        y = self.norm(h)
        if self.spelling == "offset":
            y = y * (1 + scale[:, None]) + shift[:, None]
        else:
            y = y + y * scale[:, None] + shift[:, None]
        a = F.scaled_dot_product_attention(_heads(self.q(y)), _heads(self.k(y)), _heads(self.v(y)))
        return self.out(h + gate.unsqueeze(1) * self.o(_tokens(a)))


CONDITIONED = lambda m: (torch.randn(2, 5, 4), torch.randn(2, 4))  # noqa: E731


def _ada_norm(spelling):
    return trace(lambda width: _AdaNorm(width, spelling), CONDITIONED, WIDTHS, {"x": "BTF", "c": "BF"})


def test_modulation_by_one_plus_scale_derives_as_its_expansion():
    """``norm(x) * (1 + s) + b`` is ``norm(x) + norm(x) * s + b``: an offset of the scale, then the product of two
    activations (`mul`), the per-sample vector broadcast over the positions."""
    offset, expanded = _ada_norm("offset").graph, _ada_norm("expanded").graph
    assert [op.kind for op in offset.ops].count("mul") == [op.kind for op in expanded.ops].count("mul") == 2
    assert _rules(offset) == _rules(expanded)


def test_features_regroup_after_a_broadcast_over_positions():
    """The product with a per-sample vector records the executed (batch, position, feature) layout, the canonical
    one: the head split after it is the plain feature reshape of an unmodulated tensor."""
    graph = _ada_norm("offset").graph
    splits = [op for op in graph.ops if op.kind == "reshape" and len(op.output.dims) == 2 and len(op.inputs[0].dims) == 1]
    assert len(splits) == 3 and not any("physical_shape" in op.attrs or "order" in op.attrs for op in splits)


class _ChannelSplit(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv1d(3, width, 2, stride=2)

    def forward(self, signal):
        y = self.conv(signal)
        return y.view(y.shape[0], 2, -1, y.shape[2])


def test_feature_split_of_a_channel_first_layout_rejects():
    """Only the token order's trailing features regroup in place: a conv output's channels lead its positions."""
    with pytest.raises(FrontendError, match=r"view: reshape changes the features of a tensor whose positions come "
                                            r"from a conv or flatten \(a recorded physical layout \['batch', 'feat', "
                                            r"'pos'\]\); splitting its features needs a redistribution rule"):
        trace(_ChannelSplit, lambda m: (torch.randn(2, 3, 8),), WIDTHS, {"signal": "BCT"})


class _Joint(nn.Module):
    """Joint attention over two streams with their own projections, each written to its own stream; ``spelling``
    "heads" joins the streams' heads along the positions, image first (diffusers' ``JointAttnProcessor2_0``), "tokens"
    joins the tokens, text first, before the head split."""

    def __init__(self, width, spelling):
        super().__init__()
        self.spelling = spelling
        self.embed = nn.ModuleDict({s: nn.Linear(4, width) for s in ("text", "image")})
        self.project = nn.ModuleDict({s: nn.ModuleDict({p: nn.Linear(width, width) for p in "qkvo"})
                                      for s in ("text", "image")})
        self.out = nn.ModuleDict({s: nn.Linear(width, 3) for s in ("text", "image")})

    def forward(self, text, image):
        x = {"text": self.embed["text"](text), "image": self.embed["image"](image)}
        count = {s: x[s].shape[1] for s in x}
        if self.spelling == "heads":
            q, k, v = (torch.cat([_heads(self.project[s][p](x[s])) for s in ("image", "text")], dim=2) for p in "qkv")
            a = _tokens(F.scaled_dot_product_attention(q, k, v))
            parts = {"image": a[:, :count["image"]], "text": a[:, count["image"]:]}
        else:
            q, k, v = (_heads(torch.cat([self.project[s][p](x[s]) for s in ("text", "image")], dim=1)) for p in "qkv")
            a = _tokens(F.scaled_dot_product_attention(q, k, v))
            parts = {"text": a[:, :count["text"]], "image": a[:, count["text"]:]}
        y = {s: x[s] + self.project[s]["o"](parts[s]) for s in x}
        return self.out["image"](y["image"]) + self.out["text"](y["text"]).mean(1, keepdim=True)


STREAMS = lambda m: (torch.randn(2, 3, 4), torch.randn(2, 5, 4))  # noqa: E731


def test_joint_attention_joined_per_head_derives_as_joined_tokens():
    """One softmax over the keys of both streams, the scores of four projection pairs: joining the split heads along
    the positions is joining the tokens before the split, whichever stream leads."""
    graphs = {s: trace(lambda width: _Joint(width, s), STREAMS, WIDTHS, {"text": "BTF", "image": "BTF"}).graph
              for s in ("heads", "tokens")}
    assert all([op.kind for op in graph.ops].count("softmax") == 1 for graph in graphs.values())
    assert _rules(graphs["heads"]) == _rules(graphs["tokens"])


class _Unpatchify(nn.Module):
    """Patch tokens to an image: each token's (p, p, c) features unfolded beside its (h, w) grid; ``spelling`` "einsum"
    moves the channels in front (diffusers' ``nhwpqc->nchpwq``), "ordered" keeps the features' order and permutes the
    channels after the positions are merged."""

    def __init__(self, width, spelling):
        super().__init__()
        self.spelling = spelling
        self.patch = nn.Conv2d(3, width, 2, stride=2)
        self.hidden = nn.Linear(width, width)
        self.out = nn.Linear(width, 2 * 2 * 3)

    def forward(self, image):
        batch, height, width = image.shape[0], image.shape[-2] // 2, image.shape[-1] // 2
        tokens = self.patch(image).flatten(2).transpose(1, 2)
        y = self.out(torch.relu(self.hidden(tokens))).reshape(shape=(batch, height, width, 2, 2, 3))
        if self.spelling == "einsum":
            return torch.einsum("nhwpqc->nchpwq", y).reshape(shape=(batch, 3, height * 2, width * 2))
        return y.permute(0, 1, 3, 2, 4, 5).reshape(batch, height * 2, width * 2, 3).permute(0, 3, 1, 2)


IMAGE = lambda m: (torch.randn(2, 3, 8, 8),)  # noqa: E731


def _unpatchify(spelling):
    return trace(lambda width: _Unpatchify(width, spelling), IMAGE, WIDTHS, {"image": "BCHW"})


def test_unpatchify_moving_channels_first_derives_as_the_ordered_one():
    """A permutation of a recorded layout executes whichever axes it moves, features among them."""
    assert _rules(_unpatchify("einsum").graph) == _rules(_unpatchify("ordered").graph)


@pytest.mark.parametrize("spelling", ["einsum", "ordered"])
def test_unpatchify_executes_at_other_extents(spelling):
    traced = _unpatchify(spelling)
    for height, width in ((4, 12), (6, 2)):
        model, inputs = _Unpatchify(8, spelling), (torch.randn(3, 3, height, width),)
        gm = _symbolic_trace(model, inputs)
        _check_graph(traced, model, inputs, gm, _exact_record(gm, inputs), None)


class _Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.f = nn.Linear(width, width)

    def forward(self, x):
        return x + self.f(torch.relu(x))


class _OwnGetattr(nn.Module):
    """A stack inside a module that overrides ``__getattr__`` (diffusers' ``ModelMixin``): Dynamo reads its children
    through ``__dict__['_modules']``, the path its nodes then record."""

    def __init__(self, width):
        super().__init__()
        self.embed = nn.Linear(4, width)
        self.blocks = nn.ModuleList([_Residual(width)])
        self.out = nn.Linear(width, 3)

    def __getattr__(self, name):
        return super().__getattr__(name)

    def forward(self, x):
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        return self.out(x)


class _Wrapped(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.model = _OwnGetattr(width)

    def forward(self, x):
        return self.model(x)


def test_stack_inside_a_module_with_its_own_getattr():
    traced = trace(_Wrapped, lambda m: (torch.randn(2, 5, 4),), WIDTHS, {"x": "BTF"}, stacks={"model.blocks": "depth"},
                   use_export=True)
    assert [op.kind for op in traced.graph.ops].count("residual") == 1
