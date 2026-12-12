"""AX in shadow mode (todo R10): each traced node bound to index instructions (`Core/Ix.lean`) or a label unification,
its axes typed and every extent checked against execution at every build by the verified core (`Core/AxesApi.lean`,
`axes.check`). Python binds torch ops to instructions and writes the program; no evaluator or typer of extents lives
here. Without the core every extent is `NOT_DERIVED`. `TE_AXES_SHADOW=1` runs it beside the frontend (`_Builder.run`),
`compare` sets its verdicts beside the shipped axis facts (`Traced.axes`)."""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import partial

import torch
from torch import fx, nn

from . import core
from .assumptions import Stated
from .fx_ops import IDENTITY_METHODS, REDUCTIONS as FX_REDUCTIONS, node_argument, op_key, trailing_args
from .graph import Dim


def shadow() -> bool:
    return os.environ.get("TE_AXES_SHADOW") == "1"


EQV_CAP = 1 << 20    # residue classes `Ext.eqv` may enumerate
SCALE_DENOMINATORS = 1 << 16        # largest denominator of a resize scale read as a rational

NOT_DERIVED = Stated("axis extents not derived",
                     "the verified core is not built here, so AX typed and checked no traced extent")
# what `Ext.eqv`'s proofs of the shipped extents rest on (`Proofs/Core/Ext.lean`, `eqv_sound`)
EQV_PREMISES = (Stated("reshapes run", "a reshape runs only where its segments' products agree (each equation is "
                       "certified at every traced build and is a premise beyond them)"),
                Stated("counts are positive", "every extent and count a trace reads is at least 1"),
                Stated("constant counts stay constant", "a count equal at every traced build is that constant beyond "
                       "them: an argument, an input size, a reshape's inferred size, a conv's kernel, and the axes "
                       "of size 1 a squeeze drops, an expand grows, a table keeps as 1 or a cat skips as empty"))

SORTS = {"B": "B", "F": "F", "C": "F", **dict.fromkeys("THWSD", "P")}       # input layout letters
ROLES = {"batch": "B", "pos": "P", "feat": "F"}
# ops whose output is the broadcast of their tensor operands (labels equal from the right)
ENTRYWISE = {"add", "sub", "mul", "truediv", "div", "pow", "where", "masked_fill", "maximum", "minimum", "iadd",
             "imul", "radd", "rmul", "lerp", "ge", "gt", "le", "lt", "eq", "ne", "clamp", "and_", "or_", "xor",
             "logical_and", "logical_or", "floordiv", "floor_divide", "remainder", "fmod", "atan2", "mod", "rsub",
             "rtruediv", "rpow", "isub", "itruediv", "clamp_min", "clamp_max"}
# ops whose output has their first operand's type (other tensor operands are per-channel tables or dtype sources)
SAME_AS_FIRST = IDENTITY_METHODS | {"neg", "abs", "exp", "log", "sqrt", "rsqrt", "sin", "cos", "tanh", "sigmoid",
                                    "silu", "relu", "gelu", "softplus", "erf", "square", "softmax", "log_softmax",
                                    "normalize", "rms_norm", "layer_norm", "dropout", "detach", "reciprocal", "relu6",
                                    "leaky_relu", "elu", "hardtanh", "batch_norm", "group_norm", "instance_norm",
                                    "floor", "ceil", "round", "mish", "hardswish", "logical_not", "invert", "sign",
                                    "triu", "tril", "cumsum", "cumprod", "zeros_like", "ones_like", "full_like",
                                    "empty_like", "rand_like", "randn_like", "index_add", "index_add_", "scatter",
                                    "scatter_", "scatter_add", "scatter_add_", "index_copy", "index_put",
                                    "index_put_", "masked_scatter", "nan_to_num", "long", "int", "half",
                                    "double", "bool", "bfloat16", "copy_", "add_", "mul_", "sub_", "div_",
                                    "masked_fill_", "normal_", "uniform_", "zero_", "fill_", "clamp_", "clip",
                                    "clip_", "tensor_engine.frontend.multiplier"}
ENTRYWISE_MODULES = (nn.RMSNorm, nn.LayerNorm, nn.Dropout, nn.Identity, nn.ReLU, nn.GELU, nn.SiLU, nn.Tanh,
                     nn.Sigmoid, nn.Softmax, nn.ReLU6, nn.LeakyReLU, nn.ELU, nn.Hardtanh, nn.Mish, nn.Hardswish,
                     nn.modules.batchnorm._BatchNorm, nn.GroupNorm, nn.modules.instancenorm._InstanceNorm)
POOL_MODULES = {nn.MaxPool1d: 1, nn.MaxPool2d: 2, nn.MaxPool3d: 3, nn.AvgPool1d: 1, nn.AvgPool2d: 2, nn.AvgPool3d: 3}
ADAPTIVE_MODULES = {nn.AdaptiveAvgPool1d: 1, nn.AdaptiveAvgPool2d: 2, nn.AdaptiveAvgPool3d: 3, nn.AdaptiveMaxPool1d: 1,
                    nn.AdaptiveMaxPool2d: 2, nn.AdaptiveMaxPool3d: 3}
TAPS = {"nearest": 1, "nearest-exact": 1, "linear": 2, "bilinear": 2, "trilinear": 2, "bicubic": 4}  # read per output
REDUCTIONS = FX_REDUCTIONS - {"max", "min"} | {"logsumexp"}     # max/min with a dim return (values, indices)


class Unbound(Exception):
    """A node no binding row types: opaque (fresh atoms, sizes probed)."""


def ext(tree) -> str:
    """An extent tree's protocol tokens (`Core/AxesApi.lean`): an int, a token string, or (op, operands...) with op
    one of + * / % M m (a floor or residue's divisor an int) or s (a slot of a program node)."""
    if isinstance(tree, bool):
        raise TypeError(f"not an extent: {tree!r}")
    if isinstance(tree, int):
        return f"c {tree}"
    if isinstance(tree, str):
        return tree
    kind, *args = tree
    if kind == "s":
        return f"s {args[0]} {args[1]}"
    if kind in "/%":
        return f"{kind} {ext(args[0])} {args[1]}"
    return " ".join([kind, *map(ext, args)])


def ask(text: str) -> str:
    """The core's answer to an `axes.*` request."""
    reply = core.request(text)
    if not reply.startswith("ok "):
        raise core.CoreError(reply)
    return reply[3:]


def sub(a, b):
    return ("+", a, ("*", -1, b))


@dataclass
class AxisProg:
    """One trace's AX program: per node its protocol body and executed shapes, the runtime counts' per-build
    values, and the opaque nodes with their reasons."""
    records: list
    groups: dict
    layouts: dict
    modules: dict
    params: list
    bodies: dict[str, str] = field(default_factory=dict)
    shapes: dict[str, list] = field(default_factory=dict)        # executed shapes of the nodes that are fx tensors
    vars: dict[str, tuple[int, ...]] = field(default_factory=dict)
    scalars: dict[str, object] = field(default_factory=dict)     # int-valued fx node -> its extent tree
    pieces: dict[str, tuple] = field(default_factory=dict)       # split node -> (source, axis, [(lo, hi)])
    tuples: dict[str, str] = field(default_factory=dict)         # tuple-valued node -> its elements' program node
    sizes: dict[str, list] = field(default_factory=dict)         # torch.Size-valued node -> its extent trees
    opaque: dict[str, str] = field(default_factory=dict)
    refused: dict[str, str] = field(default_factory=dict)        # non-tensor node AX does not bind -> the reason

    # ----- recording --------------------------------------------------------------------------------------------
    def record(self, n: fx.Node) -> None:
        """Bind fx node ``n`` to its program node, else make it opaque."""
        values = [record.get(n.name) for record in self.records]
        try:
            self.bind(n, values)
        except Unbound as reason:
            if not isinstance(values[0], torch.Tensor):
                self.refused[n.name] = str(reason)
            else:
                self.opaque[n.name] = str(reason)
                atoms = [f"U {self.var(f'fr:{n.name}:{k}', [v.shape[k] for v in values])}"
                         for k in range(values[0].dim())]
                self.node(n.name, f"in {len(atoms)} {' '.join(atoms)}", values)

    def var(self, name: str, values) -> str:
        self.vars[name] = tuple(int(v) for v in values)
        return f"v {name}"

    def node(self, name: str, body: str, values=None) -> None:
        self.bodies[name] = body
        if values is not None:
            self.shapes[name] = [tuple(v.shape) for v in values]

    def rank(self, arg) -> int:
        if not isinstance(arg, fx.Node) or arg.name not in self.bodies:
            raise Unbound("an operand AX has no type for")
        return self.records[0][arg.name].dim()

    def literal(self, name: str, values) -> object:
        """An int the same in every build as a literal, else a per-build count leaf."""
        return int(values[0]) if len(set(values)) == 1 else self.var(name, values)

    def scalar(self, n, path: tuple, arg) -> object:
        """Argument ``arg`` of ``n`` as an extent tree; ``path`` indexes it in each build's node (`_at`)."""
        if isinstance(arg, fx.Node):
            if arg.name not in self.scalars:
                raise Unbound(f"{arg.name} is no count AX derives ({self.refused.get(arg.name, 'not a count')})")
            return self.scalars[arg.name]
        values = [_at(m, path) for m in self.groups[n.name]]
        if not all(type(v) is int for v in values):
            raise Unbound(f"argument {path} is not an int")
        return self.literal(f"lt:{n.name}:{'.'.join(map(str, path))}", values)

    def bind(self, n: fx.Node, values) -> None:
        v0, key = values[0], op_key(n)
        if n.op == "output":
            return
        if isinstance(v0, torch.Size):
            return self.size_value(n)
        if n.op == "placeholder":
            return self.placeholder(n, values)
        if n.op == "get_attr":
            if not isinstance(v0, torch.Tensor):
                raise Unbound("a non-tensor attribute")
            stem = "pr" if n.target in self.params[0] else "lt"      # a parameter, else data read by value
            return self.declared(n.name, values, f"{stem}:{n.target}", table=True)
        if type(v0) is int:
            self.scalars[n.name] = self.count(n, values)
            return
        if isinstance(v0, (tuple, list)) and key in ("split", "chunk", "tensor_split"):
            return self.split(n, values)
        if isinstance(v0, (tuple, list)) and key in TUPLES:
            return _tuple(self, n, values)
        if key in ("max", "min") and isinstance(v0, torch.Tensor):         # of two tensors, or of all entries
            typed = [a for a in _inputs(n) if a.name in self.bodies]
            return self.entrywise(n, values, typed) if len(typed) > 1 else _reduce(self, n, values)
        if not isinstance(v0, torch.Tensor):
            raise Unbound(f"{key or n.target} gives no tensor")
        if n.op == "call_module":
            return self.module(n, values, self.modules[n.target])
        if key in ENTRYWISE:
            return self.entrywise(n, values, [a for a in _inputs(n) if a.name in self.bodies])
        if key in SAME_AS_FIRST:
            return self.entrywise(n, values, _inputs(n)[:1])        # the first tensor, by position or keyword
        handler = BINDINGS.get(key)
        if handler is None:
            raise Unbound(f"{key or n.target} has no binding row")
        handler(self, n, values)

    # ----- declared axes and counts ---------------------------------------------------------------------------
    def placeholder(self, n, values) -> None:
        layout = self.layouts.get(n.name)
        if not isinstance(values[0], torch.Tensor) or layout is None or len(layout) != values[0].dim():
            raise Unbound("an input without a layout")
        atoms = [f"{SORTS.get(letter, 'U')} {ext(self.literal(f'in:{n.name}:{k}', [v.shape[k] for v in values]))}"
                 for k, letter in enumerate(layout)]
        self.node(n.name, f"in {len(atoms)} {' '.join(atoms)}", values)

    def declared(self, name: str, values, stem: str, table: bool = False) -> None:
        """A module parameter a binding row reads (sort F; per axis its literal size, a leaf where the builds differ)
        or a table read by value (U, a leaf per axis, a literal 1 where it is 1 at every build: its sorts and extents
        are its readers', which unification prefers)."""
        sizes = [[v.shape[k] for v in values] for k in range(values[0].dim())]
        atoms = [f"U {'c 1' if set(size) == {1} else self.var(f'{stem}:{k}', size)}" if table
                 else f"F {ext(self.literal(f'{stem}:{k}', size))}" for k, size in enumerate(sizes)]
        self.node(name, f"in {len(atoms)} {' '.join(atoms)}", values)

    def param(self, name: str) -> str:
        if name not in self.bodies:
            self.declared(name, [build[name] for build in self.params], f"pr:{name}")
        return name

    def count(self, n, values) -> object:
        """An int-valued node: a size read or arithmetic of counts, else a per-build leaf."""
        key = op_key(n)
        source = n.args[0] if key in ("size", "sym_size.int") and len(n.args) == 2 else _shape_of(n.args[0]) \
            if key == "getitem" else None
        if key == "getitem" and isinstance(n.args[0], fx.Node) and n.args[0].name in self.sizes \
                and type(n.args[1]) is int:
            return self.sizes[n.args[0].name][n.args[1]]
        if source is not None and source.name in self.bodies and type(n.args[1]) is int:
            return ("s", source.name, n.args[1] % self.records[0][source.name].dim())
        arithmetic = {"add": "+", "mul": "*", "sub": "-", "floordiv": "/", "mod": "%"}.get(key)
        if arithmetic is not None and len(n.args) == 2:
            try:
                a, b = (self.scalar(n, (k,), arg) for k, arg in enumerate(n.args))
            except Unbound:
                return self.var(f"lt:{n.name}", values)
            if arithmetic == "-":
                return sub(a, b)
            if arithmetic in "/%":
                return (arithmetic, a, b) if type(b) is int and b > 0 else self.var(f"lt:{n.name}", values)
            return (arithmetic, a, b)
        return self.var(f"lt:{n.name}", values)

    def size_value(self, n) -> None:
        """A traced `torch.Size` as extent trees, where every entry is a count AX derives: a tensor's shape, a `Size`
        of counts, a slice or an int of one, or two concatenated."""
        key, args = op_key(n), n.args
        if _shape_of(n) is not None:
            like = _shape_of(n)
            self.sizes[n.name] = [("s", like.name, k) for k in range(self.rank(like))]
        elif key == "Size":
            self.sizes[n.name] = [self.scalar(n, (0, k), a) for k, a in enumerate(args[0])]
        elif not all(a.name in self.sizes for a in args if isinstance(a, fx.Node)):
            raise Unbound("a Size of a Size AX does not derive")
        elif key == "getitem" and isinstance(args[1], slice):
            self.sizes[n.name] = self.sizes[args[0].name][args[1]]
        elif key == "add":
            self.sizes[n.name] = [tree for k, a in enumerate(args) for tree in (
                self.sizes[a.name] if isinstance(a, fx.Node) else
                [self.scalar(n, (k, j), b) for j, b in enumerate(a)])]
        else:
            raise Unbound(f"a Size from {key}")

    def extents(self, n, first: int = 1, count: int | None = None, keyword: str = "size") -> list:
        """``n``'s size arguments from position ``first`` (``count`` of them; varargs, one tuple or a traced
        `torch.Size`), else its ``keyword`` argument, as extent trees, "?" for a -1."""
        rest = list(n.args[first:None if count is None else first + count])
        paths = [(first + k,) for k in range(len(rest))]
        if not rest and keyword in n.kwargs:
            rest, paths = [n.kwargs[keyword]], [(keyword,)]
        if len(rest) == 1 and isinstance(rest[0], fx.Node) and rest[0].name in self.sizes:
            return list(self.sizes[rest[0].name])
        if len(rest) == 1 and isinstance(rest[0], (tuple, list)):
            rest, paths = list(rest[0]), [(*paths[0], k) for k in range(len(rest[0]))]
        return ["?" if type(a) is int and a == -1 else self.scalar(n, path, a) for path, a in zip(paths, rest)]

    # ----- bindings ---------------------------------------------------------------------------------------------
    def ix(self, name: str, source: str, instructions: list[str], values=None) -> None:
        self.node(name, f"ix {source} {len(instructions)} {' '.join(instructions)}", values)

    def ein(self, name: str, operands: list[tuple[str, list[str]]], out: list[str], values=None) -> None:
        """Label equality (stage 1's `Ein`): equal labels unify their atoms; the output keeps its labels' atoms."""
        index = {label: k for k, label in enumerate(dict.fromkeys(
            [label for _, labels in operands for label in labels] + out))}
        parts = [f"{source} {len(labels)} {' '.join(str(index[x]) for x in labels)}" for source, labels in operands]
        self.node(name, f"ein {len(parts)} {' '.join(parts)} {len(out)} {' '.join(str(index[x]) for x in out)}",
                  values)

    def entrywise(self, n, values, operands: list) -> None:
        if not operands:
            raise Unbound("an entrywise op of no typed tensor")
        rank = values[0].dim()
        if any(self.rank(a) > rank for a in operands):
            raise Unbound("an operand of higher rank than the output")
        self.ein(n.name, [(a.name, [f"a{rank - self.rank(a) + k}" for k in range(self.rank(a))]) for a in operands],
                 [f"a{k}" for k in range(rank)], values)

    def linear(self, n, values, x, weight: str) -> None:
        lead = [f"a{k}" for k in range(self.rank(x) - 1)]
        self.ein(n.name, [(x.name, [*lead, "i"]), (weight, ["o", "i"])], [*lead, "o"], values)

    def module(self, n, values, module) -> None:
        x = (_inputs(n) or [None])[0]
        if isinstance(module, ENTRYWISE_MODULES):
            return self.entrywise(n, values, [x])
        if isinstance(module, nn.Linear):
            return self.linear(n, values, x, self.param(f"{n.target}.weight"))
        if isinstance(module, nn.Embedding):
            ids = [f"a{k}" for k in range(self.rank(x))]
            return self.ein(n.name, [(x.name, ids), (self.param(f"{n.target}.weight"), ["v", "d"])], [*ids, "d"],
                            values)
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            return self.conv(n, values, x, self.param(f"{n.target}.weight"), module.kernel_size, module.stride,
                             module.padding, module.dilation, module.groups, module.padding_mode)
        if type(module) in POOL_MODULES:
            spatial = POOL_MODULES[type(module)]
            return self.pool(n, values, x, spatial, module.kernel_size, module.stride, module.padding,
                             getattr(module, "dilation", 1), module.ceil_mode)
        if type(module) in ADAPTIVE_MODULES:
            return self.adaptive(n, values, x, _each(module.output_size, ADAPTIVE_MODULES[type(module)]))
        if isinstance(module, nn.Upsample):
            return self.interpolate(n, values, x, module.size, module.scale_factor, module.mode)
        if isinstance(module, nn.Flatten):
            return self.ix(n.name, x.name, [_flattened(self, x, module.start_dim, module.end_dim)], values)
        if isinstance(module, nn.Unfold):
            return self.im2col(n, values, x, module.kernel_size, module.dilation, module.padding, module.stride)
        raise Unbound(f"module {type(module).__name__} has no binding row")

    def conv(self, n, values, x, weight: str, kernel, stride, padding, dilation, groups: int, mode: str) -> None:
        """Groups split both channel axes (`radix`), each spatial axis is padded (`padded`) and windowed (`aff`), then
        the weight's label equality over groups, channels and taps; the groups merge back into the channels."""
        spatial = len(kernel)
        rank = self.rank(x)
        lead = rank - spatial - 1                   # a batch axis or none
        if lead not in (0, 1) or type(groups) is not int or groups < 1:
            raise Unbound("a conv input with several batch axes or a non-literal group count")
        stride, dilation = _each(stride, spatial), _each(dilation, spatial)
        if not all(type(v) is int for v in (*stride, *dilation, *kernel)):
            raise Unbound("a conv by non-literal strides or dilations")
        pads = _conv_pads(padding, kernel, dilation)
        grouped = groups > 1
        instructions = [_radix([*(("s", x.name, k) for k in range(lead)), groups, ("/", ("s", x.name, lead), groups),
                                *(("s", x.name, k) for k in range(lead + 1, rank))])] if grouped else []
        first = lead + 1 + grouped                  # the first spatial axis
        if mode != "zeros":
            for j, (lo, hi) in enumerate(pads):
                instructions += _padded(first + j, ("s", x.name, lead + 1 + j), lo, hi, mode)
            pads = [(0, 0)] * spatial
        instructions += [f"aff {first + 2 * j} {ext(lo)} {ext(hi)} {s} {d} {k}"
                         for j, ((lo, hi), s, d, k) in enumerate(zip(pads, stride, dilation, kernel))]
        self.ix(f"{n.name}#windows", x.name, instructions)
        if grouped:
            self.ix(f"{n.name}#weight", weight, [_radix([groups, ("/", ("s", weight, 0), groups),
                                                         *(("s", weight, k) for k in range(1, spatial + 2))])])
            weight = f"{n.name}#weight"
        batch, group = ["b"] * lead, ["g"] * grouped
        taps = [f"t{j}" for j in range(spatial)]
        grid = [label for j in range(spatial) for label in (f"e{j}", f"t{j}")]
        out = f"{n.name}#groups" if grouped else n.name
        self.ein(out, [(f"{n.name}#windows", [*batch, *group, "c", *grid]), (weight, [*group, "o", "c", *taps])],
                 [*batch, *group, "o", *(f"e{j}" for j in range(spatial))], None if grouped else values)
        if grouped:
            self.ix(n.name, out, [_radix([*(("s", out, k) for k in range(lead)), "?",
                                          *(("s", out, k) for k in range(lead + 2, lead + 2 + spatial))])], values)

    def pool(self, n, values, x, spatial: int, kernel, stride, padding, dilation, ceil: bool) -> None:
        """Windows along each trailing spatial axis (`aff`), their taps reduced. Ceil mode pads the frame by
        stride - 1 more after and crops the windows to those starting before the frame's padded end (torch's guard)."""
        kernel = _each(kernel, spatial)
        stride, padding, dilation = _each(stride or kernel, spatial), _each(padding, spatial), _each(dilation, spatial)
        if not all(type(v) is int for v in (*kernel, *stride, *padding, *dilation)):
            raise Unbound("a pool by non-literal sizes")
        rank = self.rank(x)
        lead = rank - spatial
        windows = [f"aff {lead + 2 * j} c {p} c {p + (s - 1 if ceil else 0)} {s} {d} {k}" for j, (k, s, p, d) in
                   enumerate(zip(kernel, stride, padding, dilation))]
        source = f"{n.name}#windows"
        self.ix(source, x.name, windows)
        if ceil:
            crops = []
            for j, (s, p) in enumerate(zip(stride, padding)):
                count, guard = ("s", source, lead + 2 * j), ("+", ("/", ("+", ("s", x.name, lead + j), p - 1), s), 1)
                crops += [f"aff {lead + 2 * j} c 0 {ext(sub(('m', guard, count), count))} 1 1 1",
                          f"drop {lead + 2 * j + 1}"]
            self.ix(f"{n.name}#guarded", source, crops)
            source = f"{n.name}#guarded"
        labels = [f"a{k}" for k in range(lead)]
        grid = [label for j in range(spatial) for label in (f"e{j}", f"t{j}")]
        self.ein(n.name, [(source, [*labels, *grid])], [*labels, *(f"e{j}" for j in range(spatial))], values)

    def resample(self, n, values, x, outs: list) -> None:
        """Per trailing spatial axis ``(size, taps)``: ``size`` windows of ``taps`` taps each, their coordinates
        gathered (`gat` of size·taps, split by `radix`) and the taps reduced (`ein`); taps None gathers one
        coordinate per output (nearest), size None keeps the axis."""
        rank = self.rank(x)
        lead = rank - len(outs)
        gathers = [f"gat {lead + j} {ext(size if taps is None else ('*', size, taps))}"
                   for j, (size, taps) in enumerate(outs) if size is not None]
        if all(taps is None for _, taps in outs):
            return self.ix(n.name, x.name, gathers, values)
        split = [*(("s", x.name, k) for k in range(lead))]
        labels, out = [f"a{k}" for k in range(lead)], [f"a{k}" for k in range(lead)]
        for j, (size, taps) in enumerate(outs):
            split += [("s", x.name, lead + j)] if size is None else [size] if taps is None else [size, taps]
            labels += [f"e{j}"] if size is None or taps is None else [f"e{j}", f"t{j}"]
            out.append(f"e{j}")
        self.ix(f"{n.name}#taps", x.name, [*gathers, _radix(split)])
        self.ein(n.name, [(f"{n.name}#taps", labels)], out, values)

    def adaptive(self, n, values, x, sizes) -> None:
        """An adaptive pool: window i of n over v reads [⌊iv/n⌋, ⌈(i+1)v/n⌉), at most ⌈v/n⌉ + 1 taps."""
        lead = self.rank(x) - len(sizes)
        outs = []
        for j, size in enumerate(sizes):
            if size is not None and (type(size) is not int or size < 1):
                raise Unbound("an adaptive pool to a non-literal size")
            frame = ("s", x.name, lead + j)
            outs.append((None, None) if size is None else (size, ("+", ("/", ("+", frame, size - 1), size), 1)))
        self.resample(n, values, x, outs)

    def interpolate(self, n, values, x, size, scale, mode: str, antialias: bool = False) -> None:
        """Each spatial axis resized to ``size`` or ⌊v·scale⌋, reading `TAPS[mode]` neighbours per output (area: an
        adaptive average pool)."""
        spatial = self.rank(x) - 2
        if antialias or mode not in TAPS and mode != "area":
            raise Unbound(f"a {'antialiased ' if antialias else ''}{mode} interpolation")
        if isinstance(size, fx.Node) and size.name in self.sizes:
            sizes = list(self.sizes[size.name])
        elif size is not None:
            path = ("size",) if "size" in n.kwargs else (1,)
            sizes = [int(s) if n.op == "call_module" else
                     self.scalar(n, (*path, j) if isinstance(size, (tuple, list)) else path, s)
                     for j, s in enumerate(_each(size, spatial))]
        else:
            sizes = []
            for j, factor in enumerate(_each(scale, spatial)):
                p, q = float(factor).as_integer_ratio()
                if q > SCALE_DENOMINATORS:
                    raise Unbound("a scale factor with no small rational form")
                grown = ("*", ("s", x.name, 2 + j), p)
                sizes.append(grown if q == 1 else ("/", grown, q))
        if mode == "area":
            if not all(type(s) is int for s in sizes):
                raise Unbound("an area interpolation to a non-literal size")
            return self.adaptive(n, values, x, sizes)
        self.resample(n, values, x, [(s, None if TAPS[mode] == 1 else TAPS[mode]) for s in sizes])

    def im2col(self, n, values, x, kernel, dilation, padding, stride) -> None:
        """`F.unfold`: each spatial axis windowed (`aff`), the taps moved after the channels and merged into them,
        the windows merged (`radix`)."""
        rank = self.rank(x)
        lead = rank - 3
        kernel, dilation, padding, stride = (_each(v, 2) for v in (kernel, dilation, padding, stride))
        if not all(type(v) is int for v in (*kernel, *dilation, *padding, *stride)):
            raise Unbound("an unfold by non-literal sizes")
        windows = f"{n.name}#windows"
        c = lead
        self.ix(windows, x.name, [*(f"aff {c + 1 + 2 * j} c {p} c {p} {s} {d} {k}" for j, (k, d, p, s) in
                                    enumerate(zip(kernel, dilation, padding, stride))),
                                  f"perm {rank + 2} {' '.join(map(str, [*range(c + 1), c + 2, c + 4, c + 1, c + 3]))}"])
        s = lambda k: ("s", windows, k)     # noqa: E731
        self.ix(n.name, windows, [_radix([*(s(k) for k in range(lead)), ("*", ("*", s(c), s(c + 1)), s(c + 2)),
                                          ("*", s(c + 3), s(c + 4))])], values)

    def getitem(self, n, values) -> None:
        source, index = n.args
        if source.name in self.pieces:
            origin, axis, pieces = self.pieces[source.name]
            lo, hi = pieces[index]
            crop = f"aff {axis} {ext(('*', -1, lo))} {ext(sub(hi, ('s', origin, axis)))} 1 1 1"
            return self.ix(n.name, origin, [crop, f"drop {axis + 1}"], values)
        if source.name in self.tuples:
            element = self.tuples[source.name]
            return self.ix(n.name, element, [_identity(self.records[0][source.name][index].dim())], values)
        rank = self.rank(source)
        index = index if isinstance(index, tuple) else (index,)
        if sum(i is Ellipsis for i in index) > 1:
            raise Unbound("an index with two ellipses")
        kinds = [self.index_kind(i) for i in index]
        width = {"int": 1, "slice": 1, "tensor": 1, "list": 1, "none": 0, "ellipsis": 0}
        consumed = sum(self.records[0][i.name].dim() if kind == "mask" else width[kind]
                       for i, kind in zip(index, kinds))
        axis, read, instructions, advanced = 0, 0, [], []     # output axis so far, source axis read so far
        for p, (i, kind) in enumerate(zip(index, kinds)):
            if kind == "ellipsis":
                axis, read = axis + rank - consumed, read + rank - consumed
            elif kind == "none":
                instructions.append(f"bc {axis} c 1")
                axis += 1
            elif kind == "slice":
                frame = ("s", source.name, read)          # a bound past the axis clamps to it, as torch's
                start = 0 if i.start is None else self.bound(n, p, "start", i.start, frame)
                step = 1 if i.step is None else i.step
                if type(step) is not int or step < 1:
                    raise Unbound("a slice with a non-literal or negative step")
                hi = 0 if i.stop is None else sub(("m", self.bound(n, p, "stop", i.stop, frame), frame), frame)
                instructions += [f"aff {axis} {ext(('*', -1, start))} {ext(hi)} {step} 1 1", f"drop {axis + 1}"]
                axis, read = axis + 1, read + 1
            elif kind == "int":         # a basic select, beside tensor indices too (torch, unlike numpy)
                instructions += [f"gat {axis} c 1", f"drop {axis}"]
                read += 1
            else:       # an advanced index, kept for the joint gather
                span = self.records[0][i.name].dim() if kind == "mask" else 1
                advanced.append((p, kind, i, list(range(axis, axis + span))))
                axis, read = axis + span, read + span
        if not advanced:
            return self.ix(n.name, source.name, instructions or [_identity(rank)], values)
        basic = source.name
        if instructions:
            basic = f"{n.name}#basic"
            self.ix(basic, source.name, instructions)
        self.gathered(n, values, basic, axis + rank - read, advanced, index)     # trailing axes the index leaves

    def index_kind(self, i) -> str:
        if i is None or i is Ellipsis:
            return "none" if i is None else "ellipsis"
        if isinstance(i, slice):
            return "slice"
        if type(i) is int or isinstance(i, fx.Node) and i.name in self.scalars:
            return "int"
        if isinstance(i, fx.Node) and isinstance(self.records[0].get(i.name), torch.Tensor):
            table = self.records[0][i.name]
            if table.dtype in (torch.bool, torch.uint8):        # torch indexes by a uint8 tensor as a mask
                if table.dim() == 0:
                    raise Unbound("a 0-dim mask index")
                return "mask"
            return "int" if table.dim() == 0 else "tensor"      # a 0-dim index selects, as an int
        if isinstance(i, (list, tuple)) and all(type(j) is int for j in i):
            return "list"
        raise Unbound(f"an index item {type(i).__name__}")

    def gathered(self, n, values, basic: str, rank: int, advanced: list, index: tuple) -> None:
        """Advanced indexing: the indexed axes moved first and merged (`perm`, `radix`), gathered jointly at the
        index tensors' broadcast extents (`gat`, a boolean mask at its per-build count), split to them (`radix`) and
        placed where the first indexed axis was when the indices are adjacent, else first (torch's rule). Indexed axes
        of different sorts merge into a slot with no sort, which the core refuses to type."""
        indexed = [a for *_, axes in advanced for a in axes]
        others = [a for a in range(rank) if a not in indexed]
        s = lambda k: ("s", basic, k)        # noqa: E731
        moved = indexed + others
        instructions = [] if moved == list(range(rank)) else [f"perm {rank} {' '.join(map(str, moved))}"]
        if len(indexed) > 1:
            instructions.append(_radix([_product([s(a) for a in indexed]), *(s(a) for a in others)]))
        tensors = [i for _, kind, i, _ in advanced if kind == "tensor"]
        masks = [i for _, kind, i, _ in advanced if kind == "mask"]
        lists = [i for _, kind, i, _ in advanced if kind == "list"]
        between = range(advanced[0][0], advanced[-1][0] + 1)        # ints between advanced indices keep them adjacent
        adjacent = all(any(p == q for q, *_ in advanced) or self.index_kind(index[p]) == "int" for p in between)
        first = indexed[0] if adjacent else 0
        if masks:
            if len(advanced) > 1:
                raise Unbound("a boolean mask beside other advanced indices")
            dims = [self.var(f"lt:{n.name}:mask", [v.shape[first] for v in values])]
        elif lists:         # a list of ints indexes as the tensor of them
            if tensors or len(lists) > 1:
                raise Unbound("a list index beside other tensor indices")
            p = next(p for p, kind, *_ in advanced if kind == "list")
            dims = [self.literal(f"lt:{n.name}:list", [len(_at(m, (1, p)) if isinstance(m.args[1], tuple)
                                                            else m.args[1]) for m in self.groups[n.name]])]
        elif len(tensors) == 1:
            dims = [("s", tensors[0].name, k) for k in range(self.rank(tensors[0]))]
        else:
            joint, top = f"{n.name}#index", max(self.rank(t) for t in tensors)
            self.ein(joint, [(t.name, [f"a{top - self.rank(t) + k}" for k in range(self.rank(t))]) for t in tensors],
                     [f"a{k}" for k in range(top)])
            dims = [("s", joint, k) for k in range(top)]
        instructions.append(f"gat 0 {ext(_product(dims))}")
        if len(dims) != 1:
            instructions.append(_radix([*dims, *(s(a) for a in others)]) if dims else "drop 0")
        if first and dims:
            r = len(dims)
            instructions.append(f"perm {r + len(others)} " + " ".join(map(str, [*range(r, r + first), *range(r),
                                                                                  *range(r + first, r + len(others))])))
        self.ix(n.name, basic, instructions, values)

    def bound(self, n, p: int, part: str, b, frame) -> object:
        """Slice bound ``part`` of index item ``p`` of getitem ``n`` as an extent tree; one from the end counts from
        ``frame`` (clamped at 0, as torch's)."""
        if isinstance(b, fx.Node):
            return self.scalar(n, (), b)
        index = [m.args[1] if isinstance(m.args[1], tuple) else (m.args[1],) for m in self.groups[n.name]]
        bounds = [getattr(i[p], part) for i in index]
        if not all(type(v) is int for v in bounds) or len({v < 0 for v in bounds}) > 1:
            raise Unbound("a slice bound not an int, or from the end in only some builds")
        if bounds[0] >= 0:
            return self.literal(f"lt:{n.name}:{p}:{part}", bounds)
        return ("M", ("+", frame, self.literal(f"lt:{n.name}:{p}:{part}", bounds)), 0)

    def split(self, n, values) -> None:
        source = _inputs(n)[0]
        rank = self.rank(source)
        dim = node_argument(n, "dim", 2, 0) % rank
        offset, pieces = 0, []
        for k, sizes in enumerate(zip(*([piece.shape[dim] for piece in v] for v in values))):
            size = self.var(f"pc:{n.name}:{k}", sizes)
            pieces.append((offset, ("+", offset, size)))
            offset = ("+", offset, size)
        self.pieces[n.name] = (source.name, dim, pieces)

    # ----- the core's verdicts ------------------------------------------------------------------------------------
    def program(self) -> str:
        builds = len(self.records)
        vars_ = " ".join(f"{name} {' '.join(map(str, values))}" for name, values in self.vars.items())
        nodes = []
        for name, body in self.bodies.items():
            shapes = self.shapes.get(name)
            executed = "_" if shapes is None else f"{len(shapes[0])} " + " ".join(
                str(s) for shape in shapes for s in shape)
            nodes.append(f"{name} {executed} {len(body.split())} {body}")
        return f"axes.check {builds} {len(self.vars)} {vars_} {len(nodes)} {' '.join(nodes)}"

    def check(self) -> tuple[dict[str, list | str], list[str]]:
        """Per program node its typed slots (sort, extent tree, checked at every build) or the reason it is not typed;
        and the reshapes' segment equations (each certified at every build), as `axes.eqv` premise tokens."""
        tokens = ask(self.program()).split()
        out, premises, k = {}, [], 1
        for _ in range(int(tokens[0])):
            name, verdict = tokens[k], tokens[k + 1]
            k += 2
            if verdict == "no":
                out[name] = core._unname(tokens[k])
                k += 1
                continue
            slots = []
            for _ in range(int(tokens[k])):
                sort, k = tokens[k + 1], k + 1
                tree, k = _read_ext(tokens, k + 1)
                slots.append((sort, tree, tokens[k] == "1"))
            out[name] = slots
            k += 1
            count, k = int(tokens[k]), k + 1
            for _ in range(count):
                left, k = _read_ext(tokens, k)
                right, k = _read_ext(tokens, k)
                premises.append(f"{ext(left)} {ext(right)}")
        return out, premises


def compare(prog: AxisProg, values: dict, dims: dict, inputs: dict) -> dict:
    """AX's verdict on every traced extent of a shipped `Value` beside the shipped axis facts: proved (typed, checked
    at every build, `Ext.eqv`-equal to the shipped expression), checked (typed and checked, no shipped expression to
    compare), leaf (a per-build literal or split size, checked), unproved (opaque, read through an opaque node, untyped,
    or not proved equal) or a disagreement (with execution or with the shipped expression), with what the proofs rest
    on (``stated``). ``inputs``: `Traced.integer_inputs`."""
    from .frontend import Value
    if not core.available():
        return {"stated": NOT_DERIVED}
    typed, premises = prog.check()
    dim_sizes = {d.name: sizes for sizes, d in dims.items()}
    verdicts, disagreements, untyped = Counter(), [], Counter()
    for name, value in values.items():
        if not isinstance(value, Value) or value.tensor is None or name not in prog.shapes:
            continue
        if len(value.axes) != len(prog.shapes[name][0]):     # e.g. a reduction folded into the objective
            name = _folded(prog, name, len(value.axes))
            if name is None:
                verdicts["rank-differs"] += len(value.axes)
                continue
        slots = typed.get(name)
        for k, axis in enumerate(value.axes):
            where = f"{name}[{k}]"
            if name in prog.opaque:
                verdicts["opaque"] += 1
                continue
            if not isinstance(slots, list):
                verdicts["untyped"] += 1
                untyped[slots] += 1
                continue
            sort, tree, checked = slots[k]
            tokens = ext(tree)
            if not checked:
                verdicts["disagree"] += 1
                disagreements.append((where, "execution", tokens))
                continue
            role = "K" if axis.keys else ROLES[axis.role]
            if sort not in (role, "U") and {sort, role} != {"P", "K"}:        # K is a P atom read as keys
                verdicts["sort-differs"] += 1
                disagreements.append((where, "sort", sort, role))
                continue
            leaves = {name.split(":")[0] for name in re.findall(r"(?:^| )v (\S+)", tokens)}
            if "fr" in leaves:
                verdicts["through-opaque"] += 1
                continue
            if leaves & {"lt", "pc"}:
                verdicts["leaf"] += 1
                continue
            shipped = _lowered(axis.runtime_position, prog, typed, dim_sizes, inputs)
            if shipped is None:
                verdicts["checked"] += 1
                continue
            premised = _about(premises, tokens, shipped)
            answer = "unproved" if shipped == "?" else ask(      # extents are read clamped at 0 (`Ix.dom`)
                f"axes.eqv {EQV_CAP} {len(prog.records)} {_vars(prog)} {premised} M {tokens} c 0 M {shipped} c 0")
            verdicts["proved" if answer == "equal" else answer] += 1
            if answer != "equal":
                disagreements.append((where, answer, tokens, shipped))
    result = {"verdicts": dict(verdicts), "disagreements": disagreements, "stated": [p.name for p in EQV_PREMISES],
              "opaque": dict(Counter(prog.opaque.values())), "untyped": dict(untyped)}
    if log_path := os.environ.get("TE_AXES_LOG"):      # one JSON line per trace
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(json.dumps({"trace": os.environ.get("PYTEST_CURRENT_TEST"), **result}) + "\n")
    return result


def _folded(prog: AxisProg, name: str, rank: int) -> str | None:
    """The one tensor operand of ``name`` of rank ``rank``: the tensor a shipped value of that rank describes where
    the frontend folds ``name`` (a reduction) into the objective; None if there is not exactly one."""
    operands = [a.name for a in prog.groups[name][0].all_input_nodes
                if a.name in prog.shapes and len(prog.shapes[a.name][0]) == rank]
    return operands[0] if len(operands) == 1 else None


def _lowered(expr, prog: AxisProg, typed: dict, dim_sizes: dict, inputs: dict) -> str | None:
    """A shipped extent expression (`graph.count_value`'s) as extent tokens (None: none; its leaves become count
    leaves). A size of an integer input that is a traced node, not a placeholder, is that node's typed extent, so
    the comparison proves the shipped equation between the two."""
    if expr is None:
        return None

    def low(e):
        if type(e) is int:
            return e
        if isinstance(e, Dim):
            if e.name not in dim_sizes:
                raise Unbound(f"a dim {e.name} with no per-build sizes")
            return prog.var(f"dim:{e.name}", dim_sizes[e.name])
        if not isinstance(e, tuple):
            raise Unbound(f"a shipped extent leaf {e!r}")
        kind, *args = e
        if kind == "input":            # a size equal at every build is a literal (`AxisProg.placeholder`)
            name, k = inputs.get(args[0], args[0]), args[1]
            if f"in:{name}:{k}" in prog.vars:
                return f"v in:{name}:{k}"
            sizes = {record[name].shape[k] for record in prog.records}
            if len(sizes) == 1:
                return sizes.pop()
            slots = typed.get(name)
            if not isinstance(slots, list) or not slots[k][2]:
                raise Unbound(f"a size of {name}, which AX does not type")
            return slots[k][1]
        if kind in ("add", "mul"):
            out = low(args[0])
            for a in args[1:]:
                out = ("+" if kind == "add" else "*", out, low(a))
            return out
        if kind in ("floordiv", "mod") and type(args[1]) is int:
            return ("/" if kind == "floordiv" else "%", low(args[0]), args[1])
        if kind in ("conv", "pool") and all(type(a) is int for a in args[1:5]):
            source, k, s, p, d = args[:5]
            ceil = kind == "pool" and args[5] is True       # torch's guard: the last window starts inside
            count = ("+", ("/", sub(("+", low(source), 2 * p + (s - 1 if ceil else 0)), d * (k - 1) + 1), s), 1)
            return ("m", count, ("+", ("/", ("+", low(source), p - 1), s), 1)) if ceil else count
        if kind == "resize":
            p, q = float(args[1]).as_integer_ratio()
            if q > SCALE_DENOMINATORS:
                raise Unbound("a resize scale with no small rational form")
            return ("*", low(args[0]), p) if q == 1 else ("/", ("*", low(args[0]), p), q)
        if kind == "slice" and (args[3] is None or args[3] == 1) and all(type(b) is int or b is None
                                                                          for b in args[1:3]):
            frame = low(args[0])
            start, stop = (b if b is None or b >= 0 else ("M", ("+", frame, b), 0) for b in args[1:3])
            stop = frame if stop is None else ("m", frame, stop)
            return ("M", sub(stop, start or 0), 0)
        raise Unbound(f"a shipped extent kind {kind}")

    try:
        return ext(low(expr))
    except Unbound:
        return "?"


def _about(premises: list[str], *extents: str) -> str:
    """The premises whose counts all occur in ``extents`` (others only widen `Ext.eqv`'s residue split)."""
    named = set(re.findall(r"(?:^| )v (\S+)", " ".join(extents)))
    kept = [p for p in premises if set(re.findall(r"(?:^| )v (\S+)", p)) <= named]
    return f"{len(kept)} {' '.join(kept)}"


def _vars(prog: AxisProg) -> str:
    return f"{len(prog.vars)} " + " ".join(f"{name} {' '.join(map(str, v))}" for name, v in prog.vars.items())


def _read_ext(tokens: list[str], k: int):
    """An extent's tokens from position ``k``: the tree and the position after it."""
    t = tokens[k]
    if t == "c":
        return int(tokens[k + 1]), k + 2
    if t == "v":
        return f"v {tokens[k + 1]}", k + 2
    if t in "/%":
        a, k = _read_ext(tokens, k + 1)
        return (t, a, int(tokens[k])), k + 1
    a, k = _read_ext(tokens, k + 1)
    b, k = _read_ext(tokens, k)
    return (t, a, b), k


def _at(node, path: tuple):
    """The argument of ``node`` at ``path``: a position or keyword, then indices into tuples."""
    head, *rest = path or (0,)
    out = node.kwargs[head] if isinstance(head, str) else node.args[head]
    for i in rest:
        out = out[i]
    return out


def _each(v, spatial: int) -> tuple:
    """A per-spatial-axis argument given once or per axis."""
    return tuple(v) if isinstance(v, (tuple, list)) else (v,) * spatial


def _radix(outs: list) -> str:
    return f"radix {len(outs)} {' '.join('?' if o == '?' else ext(o) for o in outs)}"


def _padded(axis: int, frame, lo, hi, mode: str) -> list[str]:
    """Axis ``axis`` (extent ``frame``) padded by (lo, hi): a constant fill is a one-tap window over the padded frame
    (`aff`), a circular pad reads (c - lo) mod v (`mod`), a reflected or replicated pad one in-bounds coordinate per
    position (`gat`)."""
    if mode in ("constant", "zeros"):
        return [f"aff {axis} {ext(lo)} {ext(hi)} 1 1 1", f"drop {axis + 1}"]
    size = ("+", ("+", frame, lo), hi)
    if mode == "circular" and type(lo) is int:
        return [f"mod {axis} {ext(size)} {lo}"]
    if mode in ("reflect", "replicate"):
        return [f"gat {axis} {ext(size)}"]
    raise Unbound(f"a {mode} pad by {lo!r}")


def _conv_pads(padding, kernel, dilation) -> list[tuple]:
    """A conv's (before, after) pad per spatial axis: symmetric, none ('valid'), or torch's 'same' (the odd tap
    after)."""
    if padding == "valid":
        return [(0, 0)] * len(kernel)
    if padding == "same":
        return [(d * (k - 1) // 2, d * (k - 1) - d * (k - 1) // 2) for k, d in zip(kernel, dilation)]
    pads = _each(padding, len(kernel))
    if not all(type(p) is int for p in pads):
        raise Unbound("a conv by non-literal padding")
    return [(p, p) for p in pads]


def _identity(rank: int) -> str:
    return f"perm {rank} {' '.join(map(str, range(rank)))}"


def _product(trees: list):
    out = trees[0] if trees else 1
    for t in trees[1:]:
        out = ("*", out, t)
    return out


def _inputs(n) -> list:
    out = []
    fx.map_arg((n.args, n.kwargs), out.append)
    return out


def _shape_of(arg):
    """The tensor whose shape ``arg`` reads (``x.shape``, ``x.size()``), else None."""
    if isinstance(arg, fx.Node) and (op_key(arg) == "getattr" and arg.args[1] == "shape"
                                     or op_key(arg) == "size" and len(arg.args) == 1):
        return arg.args[0]
    return None


def _perm(prog: AxisProg, n, values):
    rank, key = values[0].dim(), op_key(n)
    order = list(range(rank))
    if key in ("transpose", "swapaxes"):
        a, b = (node_argument(n, name, k) % rank for k, name in ((1, "dim0"), (2, "dim1")))
        order[a], order[b] = order[b], order[a]
    elif key == "t":
        order.reverse()
    else:
        order = [d % rank for d in trailing_args(n) or n.kwargs["dims"]]
    source = _inputs(n)[0]
    prog.rank(source)
    prog.ix(n.name, source.name, [f"perm {rank} {' '.join(map(str, order))}"], values)


def _flattened(prog: AxisProg, source, start: int, end: int) -> str:
    """The reshape merging axes start..end of ``source``."""
    rank = prog.rank(source)
    start, end = start % rank, end % rank
    return _radix([*(("s", source.name, k) for k in range(start)), "?",
                   *(("s", source.name, k) for k in range(end + 1, rank))])


def _reshape(prog: AxisProg, n, values):
    source, key = n.args[0], op_key(n)
    rank = prog.rank(source)
    if key == "flatten":
        return prog.ix(n.name, source.name, [_flattened(prog, source, node_argument(n, "start_dim", 1, 0),
                                                        node_argument(n, "end_dim", 2, -1))], values)
    if key == "unflatten":
        dim, written = node_argument(n, "dim", 1) % rank, node_argument(n, "sizes", 2)
        path = (2,) if len(n.args) > 2 else ("sizes",)
        sizes = prog.sizes[written.name] if isinstance(written, fx.Node) and written.name in prog.sizes else \
            ["?" if s == -1 else prog.scalar(n, (*path, j), s) for j, s in enumerate(written)]
        outs = [*(("s", source.name, k) for k in range(dim)), *sizes,
                *(("s", source.name, k) for k in range(dim + 1, rank))]
    elif key in ("view_as", "reshape_as"):
        outs = [("s", n.args[1].name, k) for k in range(prog.rank(n.args[1]))]
    else:
        outs = prog.extents(n, keyword="size" if key == "view" else "shape")
    prog.ix(n.name, source.name, [_radix(outs)], values)


def _attribute(prog: AxisProg, n, values):
    """A tensor attribute: `.T` / `.H` reverse the axes, `.mT` / `.mH` swap the last two (`perm`); a tuple op's
    `.values` / `.indices` read its elements."""
    source, name = n.args
    if source.name in prog.tuples and name in ("values", "indices"):
        element = prog.tuples[source.name]
        return prog.ix(n.name, element, [_identity(values[0].dim())], values)
    rank = prog.rank(source)
    order = list(range(rank))
    if name in ("T", "H"):
        order.reverse()
    elif name in ("mT", "mH"):
        order[-2:] = order[:-3:-1]
    elif name not in ("data", "real"):
        raise Unbound(f"a tensor attribute {name}")
    prog.ix(n.name, source.name, [f"perm {rank} {' '.join(map(str, order))}"], values)


def _one_hot(prog: AxisProg, n, values):
    """A new trailing axis of the class count (the per-build size where torch infers it)."""
    ids = n.args[0]
    rank = prog.rank(ids)
    classes = node_argument(n, "num_classes", 1, -1)
    count = prog.var(f"lt:{n.name}", [v.shape[-1] for v in values]) if classes == -1 else \
        prog.scalar(n, (1,) if len(n.args) > 1 else ("num_classes",), classes)
    prog.ix(n.name, ids.name, [f"bc {rank} {ext(count)}"], values)


def _unsqueeze(prog: AxisProg, n, values):
    prog.rank(n.args[0])
    prog.ix(n.name, n.args[0].name, [f"bc {node_argument(n, 'dim', 1) % values[0].dim()} c 1"], values)


def _squeeze(prog: AxisProg, n, values):
    source = n.args[0]
    rank = prog.rank(source)
    dims = trailing_args(n) or n.kwargs.get("dim")
    dims = [k for k in range(rank) if all(r[source.name].shape[k] == 1 for r in prog.records)] if dims is None else \
        list(dims) if isinstance(dims, (tuple, list)) else [dims]
    if not all(type(d) is int for d in dims):
        raise Unbound("a squeeze of non-literal dims")
    prog.ix(n.name, source.name, [f"drop {d}" for d in sorted({d % rank for d in dims}, reverse=True)], values)


def _expand(prog: AxisProg, n, values):
    _expanded(prog, n, values, prog.extents(n))


def _expanded(prog: AxisProg, n, values, sizes: list) -> None:
    """A broadcast to ``sizes`` ("?" keeps an axis): new leading axes (`bc`); each grown axis, of size 1 at every
    build, selected at its one entry (`gat … c 1`, an extent-1 slot whatever the source's extent tree) and
    re-broadcast."""
    source = n.args[0]
    rank = prog.rank(source)
    new = len(sizes) - rank
    instructions = [f"bc 0 {ext(s)}" for s in reversed(sizes[:new])]
    for k, s in enumerate(sizes[new:]):
        if s != "?" and any(v.shape[new + k] != r[source.name].shape[k] for v, r in zip(values, prog.records)):
            instructions += [f"gat {new + k} c 1", f"drop {new + k}", f"bc {new + k} {ext(s)}"]
    prog.ix(n.name, source.name, instructions or [_identity(rank)], values)


def _repeat_interleave(prog: AxisProg, n, values):
    """Each entry repeated r times in place: a broadcast digit after the axis, merged into it (kv-major)."""
    source = n.args[0]
    rank = prog.rank(source)
    repeats, dim = (n.args[1] if len(n.args) > 1 else n.kwargs.get("repeats"),
                    n.args[2] if len(n.args) > 2 else n.kwargs.get("dim"))
    if type(dim) is not int or isinstance(repeats, torch.Tensor):
        raise Unbound("a repeat_interleave without a dim or with tensor repeats")
    dim %= rank
    repeats = prog.scalar(n, (1,) if len(n.args) > 1 else ("repeats",), repeats)
    outs = [*(("s", source.name, k) for k in range(dim)), "?", *(("s", source.name, k) for k in range(dim + 1, rank))]
    prog.ix(n.name, source.name, [f"bc {dim + 1} {ext(repeats)}", _radix(outs)], values)


def _movedim(prog: AxisProg, n, values):
    rank = prog.rank(n.args[0])
    sources, targets = (n.args[1], n.args[2]) if len(n.args) > 2 else (n.kwargs["source"], n.kwargs["destination"])
    sources, targets = ([d % rank for d in (v if isinstance(v, (tuple, list)) else [v])] for v in (sources, targets))
    rest = iter(k for k in range(rank) if k not in sources)
    placed = dict(zip(targets, sources))
    order = [placed[k] if k in placed else next(rest) for k in range(rank)]
    prog.ix(n.name, n.args[0].name, [f"perm {rank} {' '.join(map(str, order))}"], values)


def _pad(prog: AxisProg, n, values):
    """Per padded axis (from the last) a pad by (before, after) in torch's fill mode (`_padded`)."""
    source, pads = n.args[0], n.args[1] if len(n.args) > 1 else n.kwargs["pad"]
    mode = n.args[2] if len(n.args) > 2 else n.kwargs.get("mode", "constant")
    rank = prog.rank(source)
    instructions = []
    for j in range(len(pads) // 2):
        axis = rank - 1 - j
        before, after = (prog.scalar(n, (1, i) if len(n.args) > 1 else ("pad", i), pads[i])
                         for i in (2 * j, 2 * j + 1))
        instructions += _padded(axis, ("s", source.name, axis), before, after, mode)
    prog.ix(n.name, source.name, instructions, values)


def _repeat(prog: AxisProg, n, values):
    """A tile: per axis repeated r times, extent r·v, coordinate c reading c mod v (`mod`); extra leading repeats are
    new axes of their extents (`bc`)."""
    source, repeats = n.args[0], prog.extents(n, keyword="repeats")
    rank = prog.rank(source)
    new = len(repeats) - rank
    if new < 0 or "?" in repeats:
        raise Unbound("a repeat with fewer repeats than axes")
    instructions = [f"bc 0 {ext(r)}" for r in reversed(repeats[:new])]
    instructions += [f"mod {new + k} {ext(('*', r, ('s', source.name, k)))} 0"
                     for k, r in enumerate(repeats[new:]) if r != 1]
    prog.ix(n.name, source.name, instructions or [_identity(rank)], values)


def _expand_as(prog: AxisProg, n, values):
    like = n.args[1]
    _expanded(prog, n, values, [("s", like.name, k) for k in range(prog.rank(like))])


def _outer(prog: AxisProg, n, values):
    a, b = n.args[:2]
    prog.rank(a), prog.rank(b)
    prog.ein(n.name, [(a.name, ["i"]), (b.name, ["j"])], ["i", "j"], values)


def _embedding(prog: AxisProg, n, values):
    ids, weight = n.args[:2]
    labels = [f"a{k}" for k in range(prog.rank(ids))]
    prog.rank(weight)
    prog.ein(n.name, [(ids.name, labels), (weight.name, ["v", "d"])], [*labels, "d"], values)


def _arange(prog: AxisProg, n, values):
    """A fresh index axis of ⌈(end - start) / step⌉ entries (a literal positive step; counts AX derives)."""
    names = ("end",) if len(n.args) == 1 else ("start", "end", "step")
    path = {**{name: (k,) for k, name in enumerate(names[:len(n.args)])},
            **{name: (name,) for name in ("start", "end", "step") if name in n.kwargs}}
    step = _at(n, path["step"]) if "step" in path else 1
    if type(step) is not int or step < 1 or "end" not in path:
        raise Unbound("an arange by a non-literal or negative step")
    count = prog.scalar(n, path["end"], _at(n, path["end"]))
    if "start" in path:
        count = sub(count, prog.scalar(n, path["start"], _at(n, path["start"])))
    prog.node(n.name, f"in 1 U {ext(count if step == 1 else ('/', ('+', count, step - 1), step))}", values)


def _created(prog: AxisProg, n, values):
    """A tensor made from sizes (`zeros(2, 3)`, `x.new_ones(size)`) or from data (`tensor`, `new_tensor`): fresh `U`
    atoms of those extents (data: per-build leaves of its sizes)."""
    if op_key(n) in ("tensor", "new_tensor"):
        sizes = [prog.var(f"lt:{n.name}:{k}", [v.shape[k] for v in values]) for k in range(values[0].dim())]
    else:
        full = op_key(n) in ("full", "new_full")         # its size argument, then the fill value
        sizes = prog.extents(n, 1 if n.op == "call_method" else 0, 1 if full else None)
    if "?" in sizes:
        raise Unbound("a created tensor of size -1")
    prog.node(n.name, f"in {len(sizes)} {' '.join(f'U {ext(e)}' for e in sizes)}", values)


def _flip(prog: AxisProg, n, values):
    """Each flipped axis reads c ↦ v - 1 - c (`gat` of its own extent)."""
    source, dims = n.args[0], trailing_args(n) or n.kwargs.get("dims")
    rank = prog.rank(source)
    dims = list(dims) if isinstance(dims, (tuple, list)) else [dims]
    if not all(type(d) is int for d in dims):
        raise Unbound("a flip of non-literal dims")
    prog.ix(n.name, source.name, [f"gat {d % rank} {ext(('s', source.name, d % rank))}" for d in dims], values)


def _roll(prog: AxisProg, n, values):
    """Each rolled axis reads (c - shift) mod v (`mod` of its own extent); without dims, the flattened tensor rolls
    (`radix` to one axis and back)."""
    source = n.args[0]
    rank = prog.rank(source)
    shifts, dims = node_argument(n, "shifts", 1), node_argument(n, "dims", 2)
    shifts, dims = ([v] if not isinstance(v, (tuple, list)) else list(v) for v in (shifts, dims))
    if not all(type(v) is int for v in shifts) or dims != [None] and (
            not all(type(v) is int for v in dims) or len(shifts) != len(dims)):
        raise Unbound("a roll by non-literal shifts")
    axes = [("s", source.name, k) for k in range(rank)]
    if dims == [None]:
        flat = _product(axes)
        instructions = [_radix([flat]), f"mod 0 {ext(flat)} {sum(shifts)}", _radix(axes)]
    else:
        instructions = [f"mod {d % rank} {ext(axes[d % rank])} {k}" for k, d in zip(shifts, dims)]
    prog.ix(n.name, source.name, instructions, values)


def _cat(prog: AxisProg, n, values):
    """Its parts joined along dim; a 1-D empty part (torch's legacy placeholder, e.g. an empty cache) is skipped."""
    tensors = [t for t in (n.args[0] if n.args else n.kwargs["tensors"])
               if not all(r[t.name].shape == (0,) for r in prog.records)]
    dim = (n.args[1] if len(n.args) > 1 else n.kwargs.get("dim", 0)) % values[0].dim()
    for t in tensors:
        prog.rank(t)
    prog.node(n.name, f"cat {dim} {len(tensors)} {' '.join(t.name for t in tensors)}", values)


def _linear(prog: AxisProg, n, values):
    prog.rank(n.args[1])
    prog.linear(n, values, n.args[0], n.args[1].name)


def _matmul(prog: AxisProg, n, values):
    a, b = n.args[:2]
    ra, rb, rank = prog.rank(a), prog.rank(b), values[0].dim()
    if ra < 2 or rb < 2:
        raise Unbound("a matmul of a vector")
    batch = [f"a{k}" for k in range(rank - 2)]
    prog.ein(n.name, [(a.name, [*batch[rank - ra:], "i", "j"]), (b.name, [*batch[rank - rb:], "j", "k"])],
             [*batch, "i", "k"], values)


def _attention(prog: AxisProg, n, values):
    q, k, v = n.args[:3]
    rank = prog.rank(q)
    lead = [f"a{j}" for j in range(rank - 2)]
    kv = [f"g{j}" if n.kwargs.get("enable_gqa") and j == rank - 3 else f"a{j}" for j in range(rank - 2)]
    key_lead, value_lead = (kv[len(kv) + 2 - prog.rank(x):] for x in (k, v))       # lower-rank keys broadcast
    prog.ein(n.name, [(q.name, [*lead, "t", "d"]), (k.name, [*key_lead, "s", "d"]), (v.name, [*value_lead, "s", "e"])],
             [*lead, "t", "e"], values)


def _reduce(prog: AxisProg, n, values, name: str | None = None):
    """A reduction over its dims (all for an empty list), kept as size-1 axes under keepdim; ``name``: the program
    node it writes (a tuple-valued op's elements, unchecked), else ``n``'s."""
    source = node_argument(n, "input", 0)
    rank = prog.rank(source)
    dims = node_argument(n, "dim", 1)
    keep = node_argument(n, "keepdim", 2, False)
    dims = dims if isinstance(dims, (tuple, list)) else range(rank) if dims is None else [dims]
    dims = dims or range(rank)                       # no dim, or an empty dim list, reduces every axis
    if not all(type(d) is int for d in dims):
        raise Unbound("a reduction over non-literal dims")
    dims = {d % rank for d in dims}
    labels = [f"a{k}" for k in range(rank)]
    kept = [label for k, label in enumerate(labels) if k not in dims]
    name, values = (name, None) if name else (n.name, values)
    if not keep:
        return prog.ein(name, [(source.name, labels)], kept, values)
    prog.ein(f"{name}#sum", [(source.name, labels)], kept)
    prog.ix(name, f"{name}#sum", [f"bc {d} c 1" for d in sorted(dims)], values)


def _tuple(prog: AxisProg, n, values) -> None:
    """An op returning tensors of one type (values and indices, or `unbind`'s slices): their shared program node
    (`#elements`), which each `getitem` of it reads."""
    source, key, name = node_argument(n, "input", 0), op_key(n), f"{n.name}#elements"
    rank = prog.rank(source)
    if key in ("sort", "cummax", "cummin"):     # each output entry reads a data-chosen entry along the axis
        dim = node_argument(n, "dim", 1, -1) % rank
        prog.ix(name, source.name, [f"gat {dim} {ext(('s', source.name, dim))}"])
    elif key == "topk":
        k = prog.scalar(n, (1,) if len(n.args) > 1 else ("k",), node_argument(n, "k", 1))
        prog.ix(name, source.name, [f"gat {node_argument(n, 'dim', 2, -1) % rank} {ext(k)}"])
    elif key == "unbind":
        dim = node_argument(n, "dim", 1, 0) % rank
        prog.ix(name, source.name, [f"gat {dim} c 1", f"drop {dim}"])
    elif node_argument(n, "dim", 1) is not None:        # max / min / median / mode with a dim: a reduction
        _reduce(prog, n, values, name)
    else:
        raise Unbound(f"{key} gives several tensors")
    prog.tuples[n.name] = name


def _conv(prog: AxisProg, n, values):
    """`F.conv{1,2,3}d`: the conv row with the weight operand's kernel (the same at every build)."""
    x, weight = n.args[:2]
    prog.rank(weight)
    kernels = {tuple(record[weight.name].shape[2:]) for record in prog.records}
    if len(kernels) != 1:
        raise Unbound("a conv kernel whose size differs across builds")
    arg = partial(node_argument, n)
    prog.conv(n, values, x, weight.name, kernels.pop(), arg("stride", 3, 1), arg("padding", 4, 0),
              arg("dilation", 5, 1), arg("groups", 6, 1), "zeros")


def _pool(prog: AxisProg, n, values):
    """`F.max_pool{1,2,3}d` and `F.avg_pool{1,2,3}d` (no dilation)."""
    key = op_key(n)
    avg = key.startswith("avg")
    arg = partial(node_argument, n)
    prog.pool(n, values, n.args[0], int(key[-2]), arg("kernel_size", 1), arg("stride", 2), arg("padding", 3, 0),
              1 if avg else arg("dilation", 4, 1), arg("ceil_mode", 4 if avg else 5, False))


def _adaptive(prog: AxisProg, n, values):
    prog.adaptive(n, values, n.args[0], _each(node_argument(n, "output_size", 1), int(op_key(n)[-2])))


def _interpolate(prog: AxisProg, n, values):
    arg = partial(node_argument, n)
    prog.interpolate(n, values, n.args[0], arg("size", 1), arg("scale_factor", 2), arg("mode", 3, "nearest"),
                     arg("antialias", 6, False))


def _unfold(prog: AxisProg, n, values):
    """`Tensor.unfold(dim, size, step)`: windows along dim (`aff`), the taps moved last; `F.unfold`: `im2col`."""
    arg = partial(node_argument, n)
    if n.op == "call_function":
        return prog.im2col(n, values, n.args[0], arg("kernel_size", 1), arg("dilation", 2, 1), arg("padding", 3, 0),
                           arg("stride", 4, 1))
    x = n.args[0]
    rank = prog.rank(x)
    dim, size, step = arg("dimension", 1), arg("size", 2), arg("step", 3)
    if not all(type(v) is int for v in (dim, size, step)):
        raise Unbound("an unfold by non-literal sizes")
    dim %= rank
    order = [*range(dim + 1), *range(dim + 2, rank + 1), dim + 1]
    prog.ix(n.name, x.name, [f"aff {dim} c 0 c 0 {step} 1 {size}", f"perm {rank + 1} {' '.join(map(str, order))}"],
            values)


BINDINGS = {
    **dict.fromkeys(("transpose", "swapaxes", "permute", "t"), _perm),
    **dict.fromkeys(("view", "reshape", "flatten", "unflatten", "view_as", "reshape_as"), _reshape),
    "getattr": _attribute, "one_hot": _one_hot,
    "unsqueeze": _unsqueeze, "squeeze": _squeeze, "expand": _expand, "repeat_interleave": _repeat_interleave,
    **dict.fromkeys(("cat", "concat", "concatenate"), _cat),
    "linear": _linear, **dict.fromkeys(("matmul", "bmm"), _matmul),
    "scaled_dot_product_attention": _attention, "movedim": _movedim, "pad": _pad, "repeat": _repeat,
    "embedding": _embedding, "arange": _arange,
    "getitem": AxisProg.getitem,
    **dict.fromkeys(REDUCTIONS, _reduce),
    **dict.fromkeys(("conv1d", "conv2d", "conv3d"), _conv),
    **dict.fromkeys((f"{kind}_pool{d}d" for kind in ("max", "avg") for d in (1, 2, 3)), _pool),
    **dict.fromkeys((f"adaptive_{kind}_pool{d}d" for kind in ("max", "avg") for d in (1, 2, 3)), _adaptive),
    "interpolate": _interpolate, "unfold": _unfold, "flip": _flip, "roll": _roll, "expand_as": _expand_as,
    "outer": _outer,
    **dict.fromkeys(("tensor", "zeros", "ones", "empty", "full", "rand", "randn", "new_zeros", "new_ones", "new_empty",
                     "new_full", "new_tensor"), _created),
}
TUPLES = {"max", "min", "median", "mode", "sort", "topk", "cummax", "cummin", "unbind"}  # `_tuple`
