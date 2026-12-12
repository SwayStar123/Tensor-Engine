"""AX's shadow path (`tensor_engine.axes`): the frontend's trace beside AX's typed program on a clean model (its planted
wrong binding row: `tests/plants/axes.py`), and the core's index maps against torch's."""
from __future__ import annotations

import operator
import os
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import axes, trace


class Heads(nn.Module):
    """Heads split by a reshape, a crop of the positions, a concat back, scores and a softmax."""

    def __init__(self, width):
        super().__init__()
        self.qk = nn.Linear(width, 2 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        q, k = self.qk(x).chunk(2, dim=-1)
        q = q.view(b, t, 2, d // 2).transpose(1, 2)
        k = k.view(b, t, 2, d // 2).transpose(1, 2)
        k = torch.cat([k[:, :, :1], k[:, :, 1:]], dim=2)
        scores = (q @ k.transpose(-2, -1)).softmax(-1)
        return self.out((scores @ k).transpose(1, 2).reshape(b, t, d))


def _identity_transpose(prog, n, values):
    """A transpose bound as the identity: the planted wrong binding row (`tests/plants/axes.py`)."""
    rank = values[0].dim()
    prog.ix(n.name, n.args[0].name, [f"perm {rank} {' '.join(map(str, range(rank)))}"], values)


def _shadowed(planted: bool = False) -> dict:
    """AX's verdicts on `Heads`' trace, its transpose row wrong if ``planted``."""
    rows = {"transpose": _identity_transpose} if planted else {}
    with mock.patch.dict(os.environ, {"TE_AXES_SHADOW": "1"}), mock.patch.dict(axes.BINDINGS, rows):
        os.environ.pop("TE_AXES_LOG", None)
        return trace(Heads, lambda m: (torch.randn(2, 5, m.out.in_features),), (8, 16), {"x": "BTF"}).axes


def test_the_shadow_types_every_extent_of_a_clean_model_and_agrees_with_execution():
    verdict = _shadowed()
    assert verdict["disagreements"] == [] and verdict["opaque"] == {} and verdict["untyped"] == {}
    assert set(verdict["verdicts"]) <= {"proved", "checked", "leaf"} and verdict["verdicts"]["proved"] > 0


class Images(nn.Module):
    """A convolution stem, one op on the feature map (`mid`, a module or a function), and a 1x1 head."""

    def __init__(self, width, mid):
        super().__init__()
        self.inp, self.out, self.mid = nn.Conv2d(3, width, 3, padding=1), nn.Conv2d(width, width, 1), mid

    def forward(self, x):
        return self.out(self.mid(torch.relu(self.inp(x))))


class Tokens(nn.Module):
    """A linear embedding, one op on the token sequence (`mid`), and a linear head."""

    def __init__(self, width, mid):
        super().__init__()
        self.inp, self.out, self.mid = nn.Linear(6, width), nn.Linear(width, width), mid

    def forward(self, x):
        return self.out(self.mid(self.inp(x)))


class Unfolded(nn.Module):
    """A convolution stem followed by `mid`, an unfold whose output has no head."""

    def __init__(self, width, mid):
        super().__init__()
        self.inp, self.mid = nn.Conv2d(3, width, 3, padding=1), mid

    def forward(self, x):
        return self.mid(self.inp(x))


def _conv(width, **kwargs):
    return nn.Conv2d(width, width, 3, **{"padding": 1, **kwargs})


IMAGE_OPS = {        # the op `Images` applies to a (B, C, H, W) feature map
    "stride": lambda w: _conv(w, stride=2),
    "dilation": lambda w: _conv(w, dilation=2, padding=2),
    "groups": lambda w: _conv(w, groups=2),
    "depthwise": lambda w: _conv(w, groups=w),
    "same": lambda w: _conv(w, padding="same"),
    "reflect": lambda w: _conv(w, padding_mode="reflect"),
    "circular": lambda w: _conv(w, padding_mode="circular"),
    "replicate": lambda w: _conv(w, padding_mode="replicate"),
    "avg_pool": lambda w: lambda h: F.avg_pool2d(h, 2),
    "max_pool_ceil": lambda w: nn.MaxPool2d(3, 2, ceil_mode=True),
    "adaptive_1": lambda w: nn.AdaptiveAvgPool2d((1, 1)),
    "adaptive_3": lambda w: nn.AdaptiveAvgPool2d((3, 3)),
    "upsample": lambda w: nn.Upsample(scale_factor=2),
    "interpolate": lambda w: lambda h: F.interpolate(h, scale_factor=2),
}
TOKEN_OPS = {        # the op `Tokens` applies to a (B, T, W) sequence
    "negative_int": lambda h: h[:, -1][:, None] + h,
    "zeros_like": lambda h: h + torch.zeros_like(h),
    "roll": lambda h: torch.roll(h, 1, 1) + h,
    "negative_slice": lambda h: h[:, -3:],
    "tensor_index": lambda h: h[:, torch.arange(0, 5, 2)],
}
UNFOLD_OPS = {"module": lambda w: nn.Unfold(2), "functional": lambda w: lambda h: F.unfold(h, 2)}


def _clean(model, example, layout):
    with mock.patch.dict(os.environ, {"TE_AXES_SHADOW": "1"}):
        os.environ.pop("TE_AXES_LOG", None)
        return trace(model, example, (8, 16), {"x": layout}).axes


def _traced_prog(model, example, layout):
    """The shadow's `AxisProg` of a trace (captured at `compare`) and the trace's verdict."""
    progs = []
    original = axes.compare

    def spy(prog, *args, **kwargs):
        progs.append(prog)
        return original(prog, *args, **kwargs)

    with mock.patch.dict(os.environ, {"TE_AXES_SHADOW": "1"}), mock.patch("tensor_engine.frontend.compare_axes", spy):
        os.environ.pop("TE_AXES_LOG", None)
        verdict = trace(model, example, (8, 16), {"x": layout}).axes
    return progs[0], verdict


def _assert_typed(prog, typed, name):
    assert name not in prog.opaque
    assert isinstance(typed[name], list) and typed[name] and all(checked for _, _, checked in typed[name]), typed[name]


FIXED_SIZE = {       # ops the frontend refuses on a growing size: fixed here, their functional forms grow in DIRECT_OPS
    "avg_pool", "max_pool_ceil", "adaptive_1", "adaptive_3", "negative_int", "negative_slice", "tensor_index"}


@pytest.mark.parametrize("op", [*IMAGE_OPS, *TOKEN_OPS, *UNFOLD_OPS])
def test_the_shadow_types_the_conv_pool_resample_unfold_and_index_rows(op):
    """Spatial and sequence sizes scale with the width where the frontend allows it, so the rows' extent expressions
    differ between the builds."""
    def image(m):
        h = 8 if op in FIXED_SIZE else m.inp.out_channels
        return (torch.randn(2, 3, h, 2 * h),)

    if op in IMAGE_OPS:
        model, layout, example = lambda w: Images(w, IMAGE_OPS[op](w)), "BCHW", image
    elif op in TOKEN_OPS:
        model, layout = lambda w: Tokens(w, TOKEN_OPS[op]), "BTF"
        example = lambda m: (torch.randn(2, 8 if op in FIXED_SIZE else m.inp.out_features, 6),)  # noqa: E731
    else:
        model, layout, example = lambda w: Unfolded(w, UNFOLD_OPS[op](w)), "BCHW", image
    prog, verdict = _traced_prog(model, example, layout)
    assert verdict["disagreements"] == [] and verdict["opaque"] == {} and verdict["untyped"] == {}
    assert set(verdict["verdicts"]) <= {"proved", "checked", "leaf"} and verdict["verdicts"]["proved"] > 0
    graph = next(iter(prog.groups.values()))[0].graph
    head = next((n for n in graph.nodes if n.target == "out"), None)
    under_test = (head.args[0] if head else next(n for n in graph.nodes if n.op == "output").args[0]).name
    _assert_typed(prog, prog.check()[0], under_test)


@pytest.mark.parametrize("flag", ["0", None])
def test_without_the_flag_the_trace_carries_no_shadow(monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv("TE_AXES_SHADOW", raising=False)
    else:
        monkeypatch.setenv("TE_AXES_SHADOW", flag)
    assert trace(Heads, lambda m: (torch.randn(2, 5, m.out.in_features),), (8, 16), {"x": "BTF"}).axes is None


def _witnessed(shapes, instructions, ids=()):
    """`axes.eval`'s index map on operands holding 1 + their flat index (operand k offset by 1000k; 0 a fill)."""
    operands = [1000 * k + 1 + torch.arange(torch.Size(s).numel()) for k, s in enumerate(shapes)]
    request = " ".join(["axes.eval", str(len(shapes)), *(f"{len(s)} " + " ".join(f"c {e}" for e in s) for s in shapes),
                        str(len(ids)), *map(str, ids), str(len(instructions)), *instructions])
    reply = axes.ask(request).split()
    reads = [(int(k), int(i)) for k, i in (r.split(":") for r in reply[1:] if r != "-1")]
    assert len(reply) - 1 == int(reply[0])
    values = iter(operands[k][i] for k, i in reads)
    return [0 if r == "-1" else int(next(values)) for r in reply[1:]], \
        [(1000 * k + 1 + torch.arange(torch.Size(s).numel())).reshape(s) for k, s in enumerate(shapes)]


WITNESSES = {        # torch op on the operands, its AX instructions, operand shapes, gather ids
    "permute": (lambda x: x.permute(2, 0, 1), ["perm 3 2 0 1"], [(2, 3, 4)], ()),
    "view": (lambda x: x.view(3, 4), ["radix 2 c 3 c 4"], [(2, 6)], ()),
    "expand": (lambda x: x.unsqueeze(1).expand(2, 5, 3), ["bc 1 c 5"], [(2, 3)], ()),
    "slice": (lambda x: x[:, 1:3], ["aff 1 c -1 c -2 1 1 1", "drop 2"], [(2, 5)], ()),
    "pad": (lambda x: torch.nn.functional.pad(x, (1, 2)), ["aff 1 c 1 c 2 1 1 1", "drop 2"], [(2, 3)], ()),
    "unfold": (lambda x: x.unfold(1, 3, 2), ["aff 1 c 0 c 0 2 1 3"], [(2, 7)], ()),
    "dilated": (lambda x: x[:, torch.arange(3)[:, None] * 2 + torch.arange(2)[None] * 3],
                ["aff 1 c 0 c 0 2 3 2"], [(1, 8)], ()),
    "repeat": (lambda x: x.repeat(1, 3), ["mod 1 c 12 0"], [(2, 4)], ()),
    "roll": (lambda x: torch.roll(x, 2, 1), ["mod 1 c 4 2"], [(2, 4)], ()),
    "index_select": (lambda x: x.index_select(1, torch.tensor([3, 0, 3])), ["gat 1 c 3"], [(2, 4)], (3, 0, 3)),
    "cat": (lambda a, b: torch.cat([a, b], 1), ["cat 1"], [(2, 3), (2, 2)], ()),
}


@pytest.mark.parametrize("op", sorted(WITNESSES))
def test_the_core_index_maps_read_what_torch_reads(op):
    """Lean-vs-torch boundary of `Ix.eval` (whose reads `typed_reads` proves in bounds): one case per instruction."""
    run, instructions, shapes, ids = WITNESSES[op]
    got, operands = _witnessed(shapes, instructions, ids)
    assert got == run(*operands).flatten().tolist()


class Fn(nn.Module):
    """A function of the input and two fixed-size weights (a dense and a grouped conv kernel), for `_direct`."""

    def __init__(self, fn):
        super().__init__()
        self.fn, self.w, self.wg = fn, nn.Parameter(torch.randn(2, 2, 3, 3)), nn.Parameter(torch.randn(2, 1, 3, 3))

    def forward(self, x):
        return self.fn(x, self)


class _Recorder(torch.fx.Interpreter):
    """Executes a graph, keeping every node's value."""

    def __init__(self, module):
        super().__init__(module)
        self.record = {}

    def run_node(self, n):
        self.record[n.name] = value = super().run_node(n)
        return value


KINDS = {            # input kind -> (layout, shape at scale k): every extent differs between the builds
    "tok": ("BTF", lambda k: (2, 4 * k, 6)),
    "img": ("BCHW", lambda k: (2, 2, 4 * k, 6 * k)),
    "ids": ("BT", lambda k: (2, 3 * k)),
    "vec": ("T", lambda k: (4 * k,)),
}
J = lambda x: torch.tensor([0, 2])  # noqa: E731


def _direct(fn, kind):
    """AX's program of ``fn`` run at three input scales (one traced graph, executed at each), its check, and the
    executed records."""
    layout, shape = KINDS[kind]
    module = Fn(fn)
    graph = torch.fx.symbolic_trace(module)
    records = []
    for k in (1, 2, 3):
        x = torch.randint(0, 5, shape(k)) if kind == "ids" else torch.randn(*shape(k))
        run = _Recorder(graph)
        run.run(x)
        records.append(run.record)
    nodes = {n.name: n for n in graph.graph.nodes}
    prog = axes.AxisProg(records, {name: (n,) * 3 for name, n in nodes.items()}, {"x": layout},
                         dict(graph.named_modules()), [dict(module.named_parameters())] * 3)
    for n in graph.graph.nodes:
        prog.record(n)
    return prog, prog.check()[0], records, nodes


DIRECT_OPS = {       # name -> (input kind, fn(x, module)): every tensor node of the function must be typed and checked
    "int_and_tensor_index": ("tok", lambda x, m: x[0, :, torch.tensor([0, 2])]),
    "negative_int": ("tok", lambda x, m: x[:, -1]),
    "two_index_tensors": ("tok", lambda x, m: x[torch.tensor([0, 1]), torch.tensor([1, 3])]),
    "mask_index": ("vec", lambda x, m: x[x > 0]),
    "list_index": ("tok", lambda x, m: x[:, [0, 2, 3]]),
    "negative_slice": ("tok", lambda x, m: x[:, -3:]),
    "stepped_slice": ("tok", lambda x, m: x[:, 1::2]),
    "ellipsis_index": ("img", lambda x, m: x[..., 1:, ::2]),
    "flip_method": ("tok", lambda x, m: x.flip(1)),
    "flip_function": ("tok", lambda x, m: torch.flip(x, (0, 1))),
    "roll_flat": ("img", lambda x, m: torch.roll(x[0, 0], 3)),
    "roll_dims": ("tok", lambda x, m: torch.roll(x, (1, 2), (1, 2))),
    "expand_as": ("tok", lambda x, m: x.mean(1, keepdim=True).expand_as(x)),
    "expand_as_tokens": ("ids", lambda x, m: x[:, :1].expand_as(x)),
    "topk_values": ("tok", lambda x, m: x.topk(2, dim=1).values),
    "topk_indices": ("tok", lambda x, m: x.topk(2, dim=1).indices),
    "topk_tuple": ("tok", lambda x, m: x.topk(2)[0] + x.topk(2)[1]),
    "max_values": ("tok", lambda x, m: x.max(dim=1).values),
    "max_indices": ("tok", lambda x, m: x.max(dim=2, keepdim=True).indices),
    "max_function": ("tok", lambda x, m: torch.max(x, 1)[0]),
    "sort_values": ("tok", lambda x, m: x.sort(dim=1).values),
    "sort_indices": ("tok", lambda x, m: torch.sort(x, dim=1)[1]),
    "unbind": ("tok", lambda x, m: x.unbind(1)[0] + x.unbind(1)[1]),
    "unbind_last": ("tok", lambda x, m: x.unbind(-1)[1]),
    "split_size": ("tok", lambda x, m: x.split(2, dim=1)[1]),
    "split_sections": ("tok", lambda x, m: x.split([1, 2, 3], dim=2)[2]),
    "chunk": ("tok", lambda x, m: x.chunk(3, dim=2)[1]),
    "tensor_split": ("tok", lambda x, m: torch.tensor_split(x, 3, dim=1)[1]),
    "size_arithmetic_view": ("tok", lambda x, m: x.view(x.shape[:-1] + (2, -1))),
    "size_arithmetic_reshape": ("tok", lambda x, m: x.reshape(x.size(0) * x.size(1), -1)),
    "size_tuple_view": ("tok", lambda x, m: x.view(x.shape[0], x.shape[1], 3, 2)),
    "one_hot_inferred": ("ids", lambda x, m: F.one_hot(x)),
    "one_hot_classes": ("ids", lambda x, m: F.one_hot(x, 7)),
    "arange": ("tok", lambda x, m: x + torch.arange(x.shape[1])[None, :, None]),
    "arange_stepped": ("tok", lambda x, m: x[:, torch.arange(0, x.shape[1], 2)]),
    "zeros": ("tok", lambda x, m: x + torch.zeros(x.shape)),
    "zeros_sizes": ("tok", lambda x, m: x + torch.zeros((x.size(0), x.size(1), 1))),
    "new_zeros": ("tok", lambda x, m: x.new_zeros(x.shape[0], x.shape[1])),
    "new_ones": ("tok", lambda x, m: x + x.new_ones(x.shape)),
    "new_tensor": ("tok", lambda x, m: x + x.new_tensor([1.0] * 6)),
    "tensor": ("tok", lambda x, m: x * torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
    "cat_empty_part": ("vec", lambda x, m: torch.cat([x, torch.empty(0)])),
    "cat_three": ("tok", lambda x, m: torch.cat([x, x, x[:, :2]], dim=1)),
    "conv2d_stride_dilation": ("img", lambda x, m: F.conv2d(x, m.w, stride=2, dilation=2, padding=2)),
    "conv2d_groups": ("img", lambda x, m: F.conv2d(x, m.wg, padding=1, groups=2)),
    "conv2d_valid": ("img", lambda x, m: F.conv2d(x, m.w)),
    "max_pool_ceil": ("img", lambda x, m: F.max_pool2d(x, 3, 2, ceil_mode=True)),
    "max_pool_padded": ("img", lambda x, m: F.max_pool2d(x, 3, 2, 1)),
    "adaptive_max_pool": ("img", lambda x, m: F.adaptive_max_pool2d(x, (3, 2))),
    "adaptive_avg_pool": ("img", lambda x, m: F.adaptive_avg_pool2d(x, 1)),
    "interpolate_nearest_scale": ("img", lambda x, m: F.interpolate(x, scale_factor=2)),
    "interpolate_nearest_size": ("img", lambda x, m: F.interpolate(x, size=(5, 7))),
    "interpolate_bilinear_scale": ("img", lambda x, m: F.interpolate(x, scale_factor=2, mode="bilinear")),
    "interpolate_bilinear_size": ("img", lambda x, m: F.interpolate(x, size=(5, 7), mode="bilinear")),
    "tensor_unfold": ("tok", lambda x, m: x.unfold(1, 2, 2)),
    "tensor_unfold_overlap": ("tok", lambda x, m: x.unfold(1, 3, 1)),
    "f_unfold": ("img", lambda x, m: F.unfold(x, 2, stride=2)),
    "pad_constant": ("tok", lambda x, m: F.pad(x, (1, 2))),
    "pad_reflect": ("img", lambda x, m: F.pad(x, (1, 2, 2, 1), mode="reflect")),
    "pad_replicate": ("img", lambda x, m: F.pad(x, (1, 2, 2, 1), mode="replicate")),
    "pad_circular": ("img", lambda x, m: F.pad(x, (1, 2, 2, 1), mode="circular")),
    "repeat": ("tok", lambda x, m: x.repeat(1, 2, 3)),
    "repeat_new_axis": ("tok", lambda x, m: x.repeat(2, 1, 1, 1)),
    "reshape": ("tok", lambda x, m: x.reshape(x.shape[0], -1)),
    "view_as": ("tok", lambda x, m: x.reshape(-1).view_as(x)),
    "flatten": ("img", lambda x, m: x.flatten(1)),
    "flatten_middle": ("img", lambda x, m: x.flatten(1, 2)),
    "unflatten": ("tok", lambda x, m: x.unflatten(2, (2, 3))),
    "transpose_T": ("tok", lambda x, m: x[0].T),
    "mT": ("tok", lambda x, m: x.mT),
}


@pytest.mark.parametrize("op", sorted(DIRECT_OPS))
def test_the_direct_rows_type_every_tensor_node_and_check_it_against_every_build(op):
    """Rows the frontend refuses, run straight on an fx graph at three input scales: no tensor node is opaque, each is
    typed, and every axis is checked against the executed shapes."""
    kind, fn = DIRECT_OPS[op]
    prog, typed, records, nodes = _direct(fn, kind)
    tensors = [name for name, value in records[0].items()
               if isinstance(value, torch.Tensor) and nodes[name].op != "output"]
    assert tensors and prog.opaque == {}
    for name in tensors:
        _assert_typed(prog, typed, name)


MIXED_SORTS = {      # advanced indices whose gathered axes join a batch or feature axis with a position axis
    "mask_over_batch_and_positions": ("tok", lambda x, m: x[x > 0]),
    "tensor_int_tensor_over_channels_and_width": ("img", lambda x, m: x[:, torch.tensor([0, 1]), 0, torch.tensor([1])]),
}


@pytest.mark.parametrize("op", sorted(MIXED_SORTS))
def test_a_gather_joining_axes_of_different_sorts_does_not_type(op):
    """The merged gather axis has no sort (`Ix.type`'s `joinSort`), so the core refuses it rather than guess one."""
    kind, fn = MIXED_SORTS[op]
    prog, typed, _, nodes = _direct(fn, kind)
    getitem = next(name for name, n in nodes.items() if n.target is operator.getitem)
    assert getitem not in prog.opaque and typed[getitem] == "TensorEngine.Core.Ix.Ix.gat_does_not_type"


THREE = lambda: torch.tensor([0, 2, 1])  # noqa: E731
PLACEMENT = {        # name -> (input kind, fn, the indexed result's sorts): torch's placement of advanced indices
    "ints_keep_tensors_adjacent": ("img", lambda x, m: x.transpose(1, 2)[:, THREE(), 0, THREE()], ["B", "P"]),
    "none_separates_tensors": ("img", lambda x, m: x[:, :, THREE(), None, THREE()], ["P", "B", "F", "U"]),
    "int_after_a_tensor": ("img", lambda x, m: x[:, torch.tensor([0, 1, 1]), :, 0], ["B", "F", "P"]),
    "zero_dim_tensor_selects": ("img", lambda x, m: x.transpose(1, 2)[:, THREE(), :, torch.tensor(1)],
                                ["B", "P", "F"]),
}


@pytest.mark.parametrize("op", sorted(PLACEMENT))
def test_advanced_indices_land_where_torch_puts_them(op):
    """Index length 3 differs from every other extent, so a misplaced gather axis shows in the sorts."""
    kind, fn, sorts = PLACEMENT[op]
    prog, typed, _, nodes = _direct(fn, kind)
    getitem = [name for name, n in nodes.items() if n.target is operator.getitem][-1]
    _assert_typed(prog, typed, getitem)
    assert [sort for sort, _, _ in typed[getitem]] == sorts


KEYWORD_FORMS = {    # name -> (input kind, keyword form, positional form)
    "flip": ("tok", lambda x, m: x.flip(dims=(1,)), lambda x, m: x.flip(1)),
    "squeeze": ("tok", lambda x, m: x[:1, None].squeeze(dim=1), lambda x, m: x[:1, None].squeeze(1)),
    "unsqueeze": ("tok", lambda x, m: x.unsqueeze(dim=1), lambda x, m: x.unsqueeze(1)),
    "unflatten": ("tok", lambda x, m: x.unflatten(dim=2, sizes=(2, 3)), lambda x, m: x.unflatten(2, (2, 3))),
    "expand": ("tok", lambda x, m: x[:, :1].expand(size=(-1, x.shape[1], -1)),
               lambda x, m: x[:, :1].expand(-1, x.shape[1], -1)),
    "repeat": ("tok", lambda x, m: x.repeat(repeats=(1, 2, 1)), lambda x, m: x.repeat(1, 2, 1)),
    "reshape": ("tok", lambda x, m: x.reshape(shape=(x.shape[0], -1)), lambda x, m: x.reshape(x.shape[0], -1)),
    "view": ("tok", lambda x, m: x.view(size=(x.shape[0], -1)), lambda x, m: x.view(x.shape[0], -1)),
    "zeros": ("tok", lambda x, m: x + torch.zeros(size=(1, 1, 6)), lambda x, m: x + torch.zeros(1, 1, 6)),
}


@pytest.mark.parametrize("op", sorted(KEYWORD_FORMS))
def test_a_keyword_argument_binds_as_its_positional_form(op):
    kind, keyword, positional = KEYWORD_FORMS[op]
    bodies = [_direct(fn, kind)[0].bodies for fn in (keyword, positional)]
    assert bodies[0] == bodies[1]


@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8])
def test_a_zero_dim_mask_index_is_refused_not_crashed_on(dtype):
    prog, *_ = _direct(lambda x, m: x[:, torch.tensor(1, dtype=dtype)], "tok")
    assert set(prog.opaque.values()) == {"a 0-dim mask index"}


class _Objective(nn.Module):
    """A head whose output's mean over every axis is returned: the frontend folds it into the objective."""

    def __init__(self, width):
        super().__init__()
        self.out = nn.Linear(6, width)

    def forward(self, x):
        return self.out(x).mean()


def test_a_reduction_folded_into_the_objective_is_compared_at_its_operand():
    """The folded node's shipped value has its operand's axes, so those are what AX compares."""
    verdict = _clean(_Objective, lambda m: (torch.randn(2, 5, 6),), "BTF")
    assert verdict["disagreements"] == [] and "rank-differs" not in verdict["verdicts"]
    assert set(verdict["verdicts"]) <= {"proved", "checked", "leaf"}


class _Masked(nn.Module):
    """Token ids masked to a fixed support before a lookup: the lookup's ids are a traced node, not an input."""

    def __init__(self, rows):
        super().__init__()
        self.rows = rows
        self.direct, self.embedding = nn.Embedding(rows, 8), nn.Embedding(rows, 8)
        self.out = nn.Linear(8, 11)

    def forward(self, tokens):
        return self.out(self.direct(tokens) + self.embedding(tokens & 6))


def test_a_size_of_a_traced_integer_node_is_compared_at_its_typed_extent():
    """The positions are the masked ids' size, which grows with the swept axis: never the first build's literal."""
    with mock.patch.dict(os.environ, {"TE_AXES_SHADOW": "1"}):
        os.environ.pop("TE_AXES_LOG", None)
        verdict = trace(_Masked, lambda m: (torch.randint(0, 16, (2, m.rows)),), None, {"tokens": "BT"},
                        axes={"rows": (16, 64)}).axes
    assert verdict["disagreements"] == [] and set(verdict["verdicts"]) <= {"proved", "checked", "leaf"}
