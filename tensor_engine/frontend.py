"""PyTorch frontend: turn an ordinary nn.Module into an engine graph, and apply derived rules.

The model is built at two widths and traced with torch.fx. Walking both traces in lockstep
with concrete example inputs, every tensor axis whose size differs between the two builds
grows with width (its exponent comes from the size ratio), and every scalar constant that
differs (e.g. 1/sqrt(head_dim)) becomes a fixed width-dependent factor. Each axis gets a role
-- batch, position or feature -- that is tracked through reshapes, transposes and splits; the
engine graph sees only feature axes (positions are implicit).

Engine parameter names are the torch parameter names, so derived rules turn directly into
optimizer param groups and a re-initialisation (`Traced.param_groups`, `Traced.init_`).

Supported: nn.Linear, nn.Embedding, nn.Conv2d, nn.LayerNorm / nn.RMSNorm / nn.BatchNorm2d,
activation modules and functions, dropout, adds, scalar multiplies/divides (fused into a
preceding matmul/linear, as kernels do), elementwise products, view/reshape/transpose/
permute/flatten/contiguous, split/chunk + indexing along features, softmax, q @ k^T and
probs @ v matmuls, F.scaled_dot_product_attention, mean over positions, pooling, tied
weights (the same parameter used by two modules), buffers used as fixed tables (e.g. rotary
cos/sin: multiplying by them keeps the entry scale), negation, feature slicing and
concatenation, and repeat_interleave of heads (grouped-query attention); parameters used
directly (e.g. a per-head temperature, a lerp factor) as broadcast gains; scalar offsets
(``1 + x``); F.rms_norm and F.normalize (unit-L2); reshapes that fold positions into features
and back (token merge / split, patching); matmul with a fixed buffer (Fourier features). Anything else raises an error naming the
op.

Depth: ``stacks`` names module prefixes that are repeated residual stacks and the depth axis each
grows along, e.g. {"h": "depth"} or HDiT's {"down": "depth_outer", "up": "depth_outer",
"mid": "depth_mid"}. Trace the model with one block per stack; residual adds inside a stack
become residual ops on that stack's stream (at the branch scale the code uses), and every
block's parameters map to the representative block's rules.
"""
from __future__ import annotations

import math
import operator
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Mapping

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from .exponents import ONE, Mono
from .graph import Dim, Graph, Tensor
from .parameterize import Rule

_MULTIPLIERS: dict[str, float] = {}


@fx.wrap
def multiplier(x: torch.Tensor, name: str) -> torch.Tensor:
    """Mark a multiplier for the engine to derive (identity until `Traced.set_multipliers`)."""
    return x * _MULTIPLIERS.get(name, 1.0)


class FrontendError(RuntimeError):
    pass


@dataclass
class Axis:
    role: str                  # "batch", "pos" or "feat"
    dim: Dim | None = None     # engine dim for feature axes


@dataclass
class Value:
    """What a traced tensor is to the engine: its graph tensor and the role of each torch axis."""
    tensor: Tensor | None      # None for integer token/position ids (not yet embedded)
    axes: list[Axis]
    kind: str = "float"        # "float", "ids", "const" (a fixed buffer) or "param" (a parameter used directly)
    param: str | None = None   # parameter name, for kind "param"


ACTIVATION_MODULES = {nn.ReLU: "relu", nn.GELU: "gelu", nn.SiLU: "silu", nn.Tanh: "tanh", nn.Sigmoid: "sigmoid",
                      nn.Identity: "identity"}
ACTIVATION_FUNCTIONS = {F.relu: "relu", torch.relu: "relu", F.gelu: "gelu", F.silu: "silu", torch.tanh: "tanh",
                        F.tanh: "tanh", torch.sigmoid: "sigmoid", F.sigmoid: "sigmoid"}
ACTIVATION_METHODS = {"relu": "relu", "tanh": "tanh", "sigmoid": "sigmoid"}
IDENTITY_MODULES = (nn.Dropout,)
IDENTITY_FUNCTIONS = {F.dropout}
IDENTITY_METHODS = {"contiguous", "float", "to", "type_as", "clone", "detach"}
POOL_MODULES = (nn.AdaptiveAvgPool2d, nn.AvgPool2d, nn.MaxPool2d, nn.AdaptiveMaxPool2d)


class _Recorder(fx.Interpreter):
    """Runs a traced module and keeps every node's output."""

    def __init__(self, gm):
        super().__init__(gm)
        self.values: dict[str, Any] = {}

    def run_node(self, n):
        out = super().run_node(n)
        self.values[n.name] = out
        return out


@dataclass
class Traced:
    graph: Graph
    widths: tuple[float, float]
    base_init: dict[str, tuple[str, float]] = field(default_factory=dict)   # name -> ("const"|"normal", value)
    multiplier_names: list[str] = field(default_factory=list)
    aliases: dict[str, str] = field(default_factory=dict)   # torch name of a tied parameter -> engine name
    stacks: dict[str, str] = field(default_factory=dict)    # module prefix -> depth axis

    def engine_name(self, torch_name: str) -> str:
        for prefix in self.stacks:
            m = re.match(rf"^{re.escape(prefix)}\.(\d+)\.(.*)$", torch_name)
            if m:
                torch_name = f"{prefix}.0.{m.group(2)}"   # every block maps to the representative block
        return self.aliases.get(torch_name, torch_name)

    def ratios(self, width: float, depths: Mapping[str, float] | None = None) -> dict[str, float]:
        """Axis ratios for a model of this width and these depths (blocks per stack axis; base 1)."""
        return {"width": width / self.widths[0], **dict(depths or {})}

    def param_groups(self, model: nn.Module, rules: Mapping[str, Rule], width: float, base_lr: float,
                     base_eps: float | None = None, depths: Mapping[str, float] | None = None) -> list[dict]:
        ratios, groups = self.ratios(width, depths), []
        for name, p in model.named_parameters():
            r = rules[self.engine_name(name)]
            group = {"params": [p], "name": name, "lr": base_lr * r.lr.value(ratios)}
            if base_eps is not None and r.eps is not None:
                group["eps"] = base_eps * r.eps.value(ratios)
            groups.append(group)
        return groups

    @torch.no_grad()
    def init_(self, model: nn.Module, rules: Mapping[str, Rule], width: float,
              depths: Mapping[str, float] | None = None) -> None:
        """Re-initialise with the base model's init (measured at the base width) scaled by the rules."""
        ratios = self.ratios(width, depths)
        for name, p in model.named_parameters():
            kind, value = self.base_init[self.engine_name(name)]
            rule = rules[self.engine_name(name)]
            if rule.init_std is None or (kind == "const" and value == 0):
                p.zero_()
                continue
            scale = rule.init_std.value(ratios)
            if kind == "const":
                p.fill_(value * scale)
            else:
                p.normal_(0.0, value * scale)

    def set_multipliers(self, factors: Mapping[str, Mono], width: float) -> None:
        """Set derived multipliers (from `multiplier(x, name)` markers) for a model of this width."""
        ratios = self.ratios(width)
        for name in self.multiplier_names:
            _MULTIPLIERS[name] = factors[name].value(ratios)


def trace(build: Callable[[float], nn.Module], example: Callable[[nn.Module], tuple], widths: tuple[float, float],
          layouts: Mapping[str, str], free: Mapping[str, tuple[str, ...]] | None = None,
          stacks: Mapping[str, str] | None = None) -> Traced:
    """Trace ``build(width)`` at two widths into an engine graph.

    ``example(model)`` returns example inputs; ``layouts`` gives each input's axis roles as a
    string: B = batch, T/H/W/S = position, F/C = feature, e.g. {"idx": "BT"} for token ids or
    {"x": "BCHW"} for images (integer inputs are ids, embedded later). ``free`` names modules
    whose use gets a multiplier for the engine to derive, with the axes it may depend on, e.g.
    {"lm_head": ("width",)} for a tied output head.
    """
    models = [build(w) for w in widths]
    gms = [fx.symbolic_trace(m) for m in models]
    records = []
    for m, gm in zip(models, gms):
        rec = _Recorder(gm)
        with torch.no_grad():
            rec.run(*example(m))
        records.append(rec.values)
    builder = _Builder(widths, models, gms, records, layouts, free or {}, dict(stacks or {}))
    builder.run()
    return builder.result


class _Builder:
    def __init__(self, widths, models, gms, records, layouts, free, stacks):
        self.widths, self.models, self.gms, self.records = widths, models, gms, records
        self.layouts, self.free, self.stacks = layouts, free, stacks
        self.stream_input: dict[str, str] = {}     # stack prefix -> name of the node that enters it
        self.streams: dict[str, Value] = {}        # stack prefix -> its stream value
        self.current_stack: str | None = None
        self.g = Graph()
        self.dims: dict[tuple[int, int], Dim] = {}
        self.values: dict[str, Any] = {}
        self.param_owner: dict[int, str] = {}      # data_ptr -> first parameter name (tied weights)
        self.traced = Traced(self.g, widths, stacks=dict(stacks))
        self.modules = [dict(m.named_modules()) for m in models]
        self.params = [dict(m.named_parameters(remove_duplicate=False)) for m in models]

    @property
    def result(self) -> Traced:
        return self.traced

    # ----- helpers ------------------------------------------------------------------------------
    def dim(self, a: int, b: int) -> Dim:
        if (a, b) in self.dims:
            return self.dims[(a, b)]
        if a == b:
            d = self.g.dim(f"f{a}")
        else:
            exponent = Fraction(math.log(b / a) / math.log(self.widths[1] / self.widths[0])).limit_denominator(16)
            d = self.g.dim(f"n{a}", width=exponent)
        self.dims[(a, b)] = d
        return d

    def factor(self, a: float, b: float) -> Mono:
        if a == b:
            return ONE
        if a <= 0 or b <= 0:
            raise FrontendError(f"cannot scale by non-positive constants {a}, {b}")
        exponent = Fraction(math.log(b / a) / math.log(self.widths[1] / self.widths[0])).limit_denominator(16)
        return Mono.of(width=exponent)

    def shapes(self, node) -> tuple[tuple, tuple]:
        return tuple(self.records[0][node.name].shape), tuple(self.records[1][node.name].shape)

    def val(self, arg):
        if not isinstance(arg, fx.Node):
            return arg
        prefix = self.current_stack
        if prefix is not None and self.stream_input.get(prefix) == arg.name:
            return self.stream(prefix, self.values[arg.name])
        return self.values[arg.name]

    # ----- residual stacks ----------------------------------------------------------------------
    def stack_of(self, node) -> str | None:
        paths = (node.meta.get("nn_module_stack") or {}).keys()
        for prefix in self.stacks:
            if any(p == prefix or p.startswith(prefix + ".") for p in paths):
                return prefix
        return None

    def find_stream_inputs(self, nodes) -> None:
        """For each stack, the node whose value enters it as the residual stream: the operand of
        the stack's first residual add that is computed outside the stack."""
        for n in nodes:
            prefix = self.stack_of(n)
            if prefix is None or prefix in self.stream_input:
                continue
            if n.op == "call_function" and n.target in (operator.add, torch.add, operator.iadd):
                outside = [a for a in n.args if isinstance(a, fx.Node) and self.stack_of(a) != prefix]
                if len(outside) == 1:
                    self.stream_input[prefix] = outside[0].name
        missing = set(self.stacks) - set(self.stream_input)
        if missing:
            raise FrontendError(f"no residual add found in stacks {sorted(missing)}")

    def stream(self, prefix: str, x: Value) -> Value:
        if prefix not in self.streams:
            depth = Mono.of(**{self.stacks[prefix]: 1})
            self.streams[prefix] = Value(self.g.stream(x.tensor, f"{prefix}.stream", depth=depth), x.axes)
        return self.streams[prefix]

    def is_stream(self, v, prefix: str) -> bool:
        if not isinstance(v, Value) or v.tensor is None:
            return False
        try:
            return Graph.stream_of(v.tensor).name == f"{prefix}.stream"
        except ValueError:
            return False

    def feat_dims(self, axes: list[Axis]) -> tuple[Dim, ...]:
        return tuple(a.dim for a in axes if a.role == "feat")

    def is_zero(self, name: str) -> bool:
        return self.traced.base_init.get(name) == ("const", 0.0)

    def record_param(self, name: str, p: torch.Tensor) -> None:
        if name in self.traced.base_init:
            return
        flat = p.detach().flatten()
        if flat.numel() == 0 or torch.all(flat == flat[0]):
            self.traced.base_init[name] = ("const", float(flat[0]) if flat.numel() else 0.0)
        else:
            self.traced.base_init[name] = ("normal", float(flat.std()))

    # ----- main loop ----------------------------------------------------------------------------
    def run(self) -> None:
        nodes = [list(gm.graph.nodes) for gm in self.gms]
        if len(nodes[0]) != len(nodes[1]):
            raise FrontendError("the two widths trace to different graphs")
        self.find_stream_inputs(nodes[0])
        for n1, n2 in zip(*nodes):
            if (n1.op, n1.target) != (n2.op, n2.target):
                raise FrontendError(f"the two widths trace differently at {n1.name}")
            self.current_stack = self.stack_of(n1)
            self.values[n1.name] = self.visit(n1, n2)
        self.current_stack = None

    def visit(self, n1, n2):
        op = n1.op
        if op == "placeholder":
            return self.placeholder(n1)
        if op == "output":
            out = n1.args[0]
            first = out[0] if isinstance(out, (tuple, list)) else out
            v = self.val(first)
            self.g.loss(v.tensor)
            return None
        if op == "get_attr":
            if n1.target in self.params[0]:
                self.record_param(n1.target, self.params[0][n1.target])
                return Value(None, [], "param", param=n1.target)
            return Value(None, [], "const")   # a buffer: a fixed table with O(1) entries
        r1, r2 = self.records[0][n1.name], self.records[1][n2.name]
        tensor_args = [self.val(a) for a in n1.args if isinstance(a, fx.Node)]
        if tensor_args and all(isinstance(v, Value) and v.kind == "const" for v in tensor_args):
            return Value(None, [], "const")
        values = [v for v in tensor_args if isinstance(v, Value)]
        if values and all(v.kind in ("param", "const") for v in values) and any(v.kind == "param" for v in values):
            return next(v for v in values if v.kind == "param")   # e.g. scale.sqrt()[:, None, None]
        if not isinstance(r1, torch.Tensor):
            # integers from size()/shape, tuples from split(): keep python-side values
            if isinstance(r1, (tuple, list)) and any(isinstance(x, torch.Tensor) for x in r1):
                return self.tuple_value(n1)
            return (r1, r2)
        if op == "call_module":
            return self.call_module(n1)
        return self.call_function(n1, n2)

    def placeholder(self, n) -> Value:
        layout = self.layouts.get(n.name)
        if layout is None:
            raise FrontendError(f"no layout given for input {n.name!r}")
        s1, s2 = self.shapes(n)
        axes = []
        for letter, a, b in zip(layout, s1, s2):
            role = {"B": "batch", "F": "feat", "C": "feat"}.get(letter, "pos")
            axes.append(Axis(role, self.dim(a, b) if role == "feat" else None))
        if not self.records[0][n.name].is_floating_point():
            return Value(None, axes, "ids")
        return Value(self.g.input(n.name, self.feat_dims(axes)), axes)

    # ----- modules ------------------------------------------------------------------------------
    def call_module(self, n) -> Value:
        mod = self.modules[0][n.target]
        x = self.val(n.args[0])
        s1, s2 = self.shapes(n)
        path = n.target
        if isinstance(mod, nn.Embedding):
            vocab = self.dim(self.modules[0][n.target].num_embeddings, self.modules[1][n.target].num_embeddings)
            ids = self.g.input(n.name + "_ids", vocab)
            out = self.dim(s1[-1], s2[-1])
            y = self.param_linear(ids, out, f"{path}.weight", mod.weight, n.name, transpose_storage=True)
            return Value(y, x.axes + [Axis("feat", out)])
        if isinstance(mod, nn.Linear):
            if [a.role for a in x.axes].count("feat") != 1 or x.axes[-1].role != "feat":
                raise FrontendError(f"{path}: nn.Linear on an input with several feature axes")
            out = self.dim(s1[-1], s2[-1])
            y = self.param_linear(x.tensor, out, f"{path}.weight", mod.weight, n.name)
            if mod.bias is not None:
                y = self.param_bias(y, f"{path}.bias", mod.bias, n.name)
            return Value(y, x.axes[:-1] + [Axis("feat", out)])
        if isinstance(mod, nn.Conv2d):
            if mod.groups != 1:
                raise FrontendError(f"{path}: grouped convolutions are not supported")
            out = self.dim(s1[1], s2[1])
            k = int(math.prod(mod.kernel_size))
            kernel = self.dim(k, k) if (k, k) not in self.dims else self.dims[(k, k)]
            name = f"{path}.weight"
            self.record_param(name, mod.weight)
            y = self.g.conv(x.tensor, out, kernel, name, zero_init=self.is_zero(name))
            if mod.bias is not None:
                y = self.param_bias(y, f"{path}.bias", mod.bias, n.name)
            axes = [x.axes[0], Axis("feat", out)] + [Axis("pos") for _ in s1[2:]]
            return Value(y, axes)
        if isinstance(mod, (nn.LayerNorm, nn.RMSNorm, nn.BatchNorm2d)):
            if isinstance(mod, nn.BatchNorm2d):
                over = self.feat_dims(x.axes)
                affine = mod.affine
            else:
                count = len(mod.normalized_shape)
                over = self.feat_dims(x.axes)[-count:]
                affine = mod.elementwise_affine
            name = f"{path}.weight"
            if affine:
                self.record_param(name, mod.weight)
            y = self.g.norm(x.tensor, name if affine else n.name, gain=affine, over=over)
            if getattr(mod, "bias", None) is not None:
                y = self.param_bias(y, f"{path}.bias", mod.bias, n.name)
            return Value(y, x.axes)
        if type(mod) in ACTIVATION_MODULES:
            return Value(self.g.act(x.tensor, ACTIVATION_MODULES[type(mod)], n.name), x.axes)
        if isinstance(mod, IDENTITY_MODULES):
            return x
        if isinstance(mod, POOL_MODULES):
            return Value(x.tensor, x.axes[:2] + [Axis("pos") for _ in s1[2:]])   # positions only
        if isinstance(mod, nn.Flatten):
            return self.flatten(n, x, mod.start_dim)
        raise FrontendError(f"unsupported module {type(mod).__name__} at {path}")

    def param_linear(self, x: Tensor, out: Dim, name: str, weight: torch.Tensor, node: str,
                     transpose_storage: bool = False) -> Tensor:
        owner = self.param_owner.get(weight.data_ptr())
        module = name.rsplit(".", 1)[0]
        free = self.free.get(module)
        if owner is None:
            if free is not None:
                raise FrontendError(f"{module}: a derived multiplier only makes sense on a tied (shared) weight; "
                                    "otherwise it duplicates the weight's own scale")
            self.param_owner[weight.data_ptr()] = name
            self.record_param(name, weight)
            return self.g.linear(x, out, name, zero_init=self.is_zero(name))
        # tied weight: the same tensor used again (e.g. output head = input embedding)
        self.traced.aliases[name] = owner
        return self.g.linear(x, out, node, shared=owner, scale=None if free is not None else ONE, free_axes=free)

    def param_bias(self, y: Tensor, name: str, bias: torch.Tensor, node: str) -> Tensor:
        self.record_param(name, bias)
        return self.g.bias(y, name)

    # ----- functions and methods ----------------------------------------------------------------
    def call_function(self, n1, n2) -> Value:
        t = n1.target
        args = [self.val(a) for a in n1.args]
        if t is multiplier:
            x, name = args[0], n1.args[1]
            self.traced.multiplier_names.append(name)
            return Value(self.g.scale(x.tensor, None, name=name, free_axes=("width",)), x.axes)
        if t in ACTIVATION_FUNCTIONS:
            return Value(self.g.act(args[0].tensor, ACTIVATION_FUNCTIONS[t], n1.name), args[0].axes)
        if n1.op == "call_method" and t in ACTIVATION_METHODS:
            return Value(self.g.act(args[0].tensor, ACTIVATION_METHODS[t], n1.name), args[0].axes)
        if t in IDENTITY_FUNCTIONS or (n1.op == "call_method" and t in IDENTITY_METHODS):
            return args[0]
        if t is operator.neg or t == "neg" or t in (torch.cos, torch.sin, torch.log) or t in ("cos", "sin", "log"):
            return args[0]   # bounded / O(1)-preserving elementwise maps of O(1) inputs
        if t is torch.lerp:
            return self.lerp(n1, args)
        if t is F.rms_norm:
            x = args[0]
            count = len(n1.args[1]) if len(n1.args) > 1 else len(n1.kwargs["normalized_shape"])
            return Value(self.g.norm(x.tensor, n1.name, gain=False, over=self.feat_dims(x.axes)[-count:]), x.axes)
        if t is F.normalize:
            x = args[0]
            dim = n1.kwargs.get("dim", n1.args[2] if len(n1.args) > 2 else 1) % len(x.axes)
            if x.axes[dim].role != "feat" or dim != len(x.axes) - 1:
                raise FrontendError(f"{n1.name}: F.normalize only over the last (feature) axis")
            return Value(self.g.norm(x.tensor, n1.name, gain=False, over=(x.axes[dim].dim,), kind="l2"), x.axes)
        if n1.op == "call_method" and t == "movedim" or t is torch.movedim:
            return self.movedim(n1, args)
        if t is torch.cat:
            return self.concat(n1, args[0], n1.kwargs.get("dim", n1.args[1] if len(n1.args) > 1 else 0))
        if t in ("repeat_interleave", torch.repeat_interleave):
            return self.repeat(n1, args[0])
        if t in (operator.add, torch.add, operator.iadd) or t == "add":
            return self.add(n1, args)
        if t in (operator.mul, torch.mul, operator.truediv, torch.div) or t in ("mul", "div"):
            return self.multiply(n1, args, divide=t in (operator.truediv, torch.div) or t == "div")
        if t in (operator.matmul, torch.matmul) or t == "matmul":
            return self.matmul(n1, args)
        if t is F.scaled_dot_product_attention:
            return self.sdpa(n1, args)
        if t in (F.softmax, torch.softmax) or t == "softmax":
            dim = n1.kwargs.get("dim", n1.args[1] if len(n1.args) > 1 else -1)
            x = args[0]
            if x.axes[dim].role != "pos":
                raise FrontendError(f"{n1.name}: softmax over a feature axis is not supported")
            return Value(self.g.softmax(x.tensor, n1.name), x.axes)
        if n1.op == "call_method" and t in ("view", "reshape") or t in (torch.reshape,):
            return self.reshape(n1, args[0])
        if n1.op == "call_method" and t in ("transpose", "permute") or t in (torch.transpose, torch.permute):
            return self.permute(n1, args)
        if n1.op == "call_method" and t == "flatten" or t is torch.flatten:
            return self.flatten(n1, args[0], n1.args[1] if len(n1.args) > 1 else n1.kwargs.get("start_dim", 0))
        if n1.op == "call_method" and t == "mean" or t is torch.mean:
            return self.mean(n1, args)
        if t is operator.getitem:
            return self.getitem(n1, args)
        if t is torch.arange:
            return Value(None, [Axis("pos")], "ids")
        raise FrontendError(f"unsupported op {t!r} at {n1.name}")

    def add(self, n, args) -> Value:
        a, b = args
        for x, c in ((a, b), (b, a)):
            if isinstance(x, Value) and isinstance(c, (int, float)) and abs(c) >= 1e-3:
                return Value(self.g.offset(x.tensor, n.name), x.axes)   # e.g. 1 + scale in AdaNorm
        if not isinstance(b, Value) or b.kind == "const":
            return a
        if not isinstance(a, Value) or a.kind == "const":
            return b
        prefix = self.current_stack
        if prefix is not None:
            for skip, branch in ((a, b), (b, a)):
                if self.is_stream(skip, prefix) and not self.is_stream(branch, prefix):
                    return Value(self.g.residual(skip.tensor, branch.tensor, n.name, scale=ONE), skip.axes)
        if self.feat_dims(a.axes) != self.feat_dims(b.axes):
            raise FrontendError(f"{n.name}: adding tensors with different features")
        axes = a.axes if len(a.axes) >= len(b.axes) else b.axes
        return Value(self.g.add(a.tensor, b.tensor, n.name), axes)

    def multiply(self, n, args, divide: bool) -> Value:
        a, b = args
        for x, c in ((a, b), (b, a)):
            if isinstance(x, Value) and x.kind == "float" and isinstance(c, Value) and c.kind == "const":
                return x   # times a fixed table with O(1) entries (e.g. rotary cos/sin)
            if isinstance(x, Value) and x.kind == "float" and isinstance(c, Value) and c.kind == "param":
                dims = self.broadcast_dims(n, x, c)
                return Value(self.g.gain(x.tensor, n.name, dims, param_name=c.param), x.axes)
        if isinstance(a, Value) and isinstance(b, Value):
            if divide:
                raise FrontendError(f"{n.name}: division of two tensors is not supported")
            return Value(self.g.mul(a.tensor, b.tensor, n.name), a.axes)
        x, c = (a, b) if isinstance(a, Value) else (b, a)
        c1, c2 = c if isinstance(c, tuple) else (c, c)
        if divide:
            c1, c2 = 1 / c1, 1 / c2
        factor = self.factor(float(c1), float(c2))
        producer = x.tensor.producer
        # Fuse a constant into the op that just produced x when that op already has a multiplier
        # (a scaled matmul or linear), as fused kernels do; otherwise add a scale op.
        if producer is not None and "factor" in producer.attrs and producer.attrs["factor"] is not None \
                and self.uses(x.tensor) == 0:
            producer.attrs["factor"] = producer.attrs["factor"] + factor
            return x
        return Value(self.g.scale(x.tensor, factor, name=n.name), x.axes)

    def broadcast_dims(self, n, x: Value, p: Value) -> tuple[Dim, ...]:
        """The feature dims of x a broadcast parameter varies along (torch broadcasting, from the right)."""
        p_node = next(a for a in n.args if isinstance(a, fx.Node) and self.values.get(a.name) is p)
        x_node = next(a for a in n.args if isinstance(a, fx.Node) and self.values.get(a.name) is x)
        p_shape = tuple(self.records[0][p_node.name].shape)
        x_rank = len(self.records[0][x_node.name].shape)
        dims = []
        for k, size in enumerate(p_shape):
            axis = x.axes[x_rank - len(p_shape) + k]
            if size != 1:
                if axis.role != "feat":
                    raise FrontendError(f"{n.name}: parameter varies along a position axis")
                dims.append(axis.dim)
        return tuple(dims)

    def lerp(self, n, args) -> Value:
        a, b, w = args[:3]
        if not (isinstance(w, Value) and w.kind == "param"):
            raise FrontendError(f"{n.name}: lerp weight must be a parameter")
        return Value(self.g.lerp(a.tensor, b.tensor, n.name, w.param), a.axes)

    def movedim(self, n, args) -> Value:
        x, src, dst = args[0], n.args[1], n.args[2]
        order = list(range(len(x.axes)))
        order.insert(dst % len(order), order.pop(src % len(order)))
        axes = [x.axes[k] for k in order]
        new = self.feat_dims(axes)
        if new == self.feat_dims(x.axes):
            return Value(x.tensor, axes)
        return Value(self.g.reshape(x.tensor, new, n.name), axes)

    def uses(self, t: Tensor) -> int:
        return sum(t in op.inputs for op in self.g.ops)

    def matmul(self, n, args) -> Value:
        a, b = args
        if isinstance(b, Value) and b.kind == "const":
            # a fixed (e.g. random Fourier) projection of an input: a new O(1) input-like tensor
            s1, s2 = self.shapes(n)
            out = self.dim(s1[-1], s2[-1])
            return Value(self.g.input(n.name, (out,)), a.axes[:-1] + [Axis("feat", out)])
        # q @ k^T: contracts a's last (feature) axis with b's second-to-last (feature) axis,
        # producing scores over (query position, key position).
        if a.axes[-1].role == "feat" and b.axes[-2].role == "feat" and b.axes[-1].role == "pos":
            q_dims, k_dims = self.feat_dims(a.axes), self.feat_dims(b.axes)
            if q_dims != k_dims:
                raise FrontendError(f"{n.name}: q and k have different features")
            y = self.g.contract(a.tensor, b.tensor, over=a.axes[-1].dim, name=n.name)
            return Value(y, a.axes[:-1] + [Axis("pos")])
        # probs @ v: sums over key positions
        if a.axes[-1].role == "pos" and b.axes[-2].role == "pos":
            probs, v = a, b
            return Value(self.g.attend(probs.tensor, v.tensor, n.name), v.axes)
        raise FrontendError(f"{n.name}: unsupported matmul pattern")

    def sdpa(self, n, args) -> Value:
        q, k, v = args[:3]
        s1, s2 = self.shapes(n.args[0])
        head1, head2 = s1[-1], s2[-1]
        scale = n.kwargs.get("scale")
        c1, c2 = (scale, scale) if scale is not None else (1 / math.sqrt(head1), 1 / math.sqrt(head2))
        over = q.axes[-1].dim
        scores = self.g.contract(q.tensor, k.tensor, over=over, name=n.name + "_scores",
                                 scale=self.factor(float(c1), float(c2)))
        probs = self.g.softmax(scores, n.name + "_probs")
        return Value(self.g.attend(probs, v.tensor, n.name), q.axes[:-1] + [v.axes[-1]])

    def reshape(self, n, x: Value) -> Value:
        """Regroup axes. Input and output axes are matched into groups with equal size products
        (at both widths); each group's output axes take the role of the group's largest input
        axis. So splitting heads keeps features, token merge (2x2 positions folded with the
        channels) gives features, and token split (features unfolded next to positions) gives
        positions again."""
        ins = list(zip(*[tuple(self.records[k][n.args[0].name].shape) for k in (0, 1)]))
        outs = list(zip(*[tuple(self.records[k][n.name].shape) for k in (0, 1)]))
        axes, i, j = [], 0, 0
        while i < len(ins) or j < len(outs):
            if i < len(ins) and ins[i] == (1, 1) and (j >= len(outs) or outs[j] != (1, 1)):
                i += 1
                continue
            if j < len(outs) and outs[j] == (1, 1) and (i >= len(ins) or ins[i] != (1, 1)):
                axes.append(Axis("pos"))
                j += 1
                continue
            group_in, group_out = [i], [j]
            p_in, p_out = list(ins[i]), list(outs[j])
            while p_in != p_out:
                if (p_in[1], p_in[0]) < (p_out[1], p_out[0]):
                    i += 1
                    group_in.append(i)
                    p_in = [p_in[0] * ins[i][0], p_in[1] * ins[i][1]]
                else:
                    j += 1
                    group_out.append(j)
                    p_out = [p_out[0] * outs[j][0], p_out[1] * outs[j][1]]
            largest = max(group_in, key=lambda k: (ins[k][1], ins[k][0]))
            role = x.axes[largest].role
            axes += [Axis(role, self.dim(*outs[k]) if role == "feat" else None) for k in group_out]
            i, j = i + 1, j + 1
        return self.regroup(n, x, axes)

    def regroup(self, n, x: Value, axes: list[Axis]) -> Value:
        new = self.feat_dims(axes)
        if new == self.feat_dims(x.axes):
            return Value(x.tensor, axes)
        if sum((d.size for d in new), ONE) == x.tensor.size:
            return Value(self.g.reshape(x.tensor, new, n.name), axes)
        return Value(self.g.slice(x.tensor, new, n.name), axes)   # e.g. positions folded into features

    def permute(self, n, args) -> Value:
        x = args[0]
        if n.target in ("transpose", torch.transpose):
            d0, d1 = (a % len(x.axes) for a in args[1:3])
            order = list(range(len(x.axes)))
            order[d0], order[d1] = order[d1], order[d0]
        else:
            order = list(args[1] if isinstance(args[1], (tuple, list)) else args[1:])
        axes = [x.axes[k] for k in order]
        new = self.feat_dims(axes)
        if new == self.feat_dims(x.axes):
            return Value(x.tensor, axes)
        return Value(self.g.reshape(x.tensor, new, n.name), axes)

    def flatten(self, n, x: Value, start: int) -> Value:
        s1, s2 = self.shapes(n)
        rest = x.axes[start:]
        feats = [a for a in rest if a.role == "feat"]
        positions = [a for a in rest if a.role == "pos"]
        sizes_in = [tuple(self.records[i][n.args[0].name].shape)[start:] for i in (0, 1)]
        if positions and any(sizes_in[0][k] != 1 for k, a in enumerate(rest) if a.role == "pos"):
            raise FrontendError(f"{n.name}: flattening positions into features is not supported")
        dim = self.dim(s1[-1], s2[-1])
        axes = x.axes[:start] + [Axis("feat", dim)]
        if len(feats) == 1 and feats[0].dim == dim:
            return Value(x.tensor, axes)
        return Value(self.g.reshape(x.tensor, (dim,), n.name), axes)

    def mean(self, n, args) -> Value:
        x = args[0]
        dims = n.kwargs.get("dim", n.args[1] if len(n.args) > 1 else None)
        dims = [dims] if isinstance(dims, int) else list(dims)
        if any(x.axes[d].role == "feat" for d in dims):
            raise FrontendError(f"{n.name}: mean over features is not supported")
        keep = n.kwargs.get("keepdim", False)
        axes = [a for k, a in enumerate(x.axes) if keep or k not in [d % len(x.axes) for d in dims]]
        return Value(x.tensor, axes)

    def feature_slice(self, n, x: Value) -> Value:
        s_in = [tuple(self.records[i][n.args[0].name].shape) for i in (0, 1)]
        s_out = self.shapes(n)
        axes = list(x.axes)
        for k, a in enumerate(axes):
            if (s_in[0][k], s_in[1][k]) != (s_out[0][k], s_out[1][k]) and a.role == "feat":
                axes[k] = Axis("feat", self.dim(s_out[0][k], s_out[1][k]))
        new = self.feat_dims(axes)
        if new == self.feat_dims(x.axes):
            return Value(x.tensor, axes)
        return Value(self.g.slice(x.tensor, new, n.name), axes)

    def concat(self, n, parts, dim: int) -> Value:
        parts = [v for v in (self.val(p) for p in parts) if isinstance(v, Value)]
        x = parts[0]
        dim %= len(x.axes)
        if x.axes[dim].role != "feat":
            raise FrontendError(f"{n.name}: concatenation along positions is not supported")
        s1, s2 = self.shapes(n)
        axes = list(x.axes)
        axes[dim] = Axis("feat", self.dim(s1[dim], s2[dim]))
        return Value(self.g.concat([p.tensor for p in parts], self.feat_dims(axes), n.name), axes)

    def repeat(self, n, x: Value) -> Value:
        s1, s2 = self.shapes(n)
        axes = [Axis("feat", self.dim(s1[k], s2[k])) if a.role == "feat" else a for k, a in enumerate(x.axes)]
        return Value(self.g.expand(x.tensor, self.feat_dims(axes), n.name), axes)

    def index(self, n, x: Value, index) -> Value:
        """Tensor indexing: None inserts a (size-1, position) axis, an int drops a position axis,
        a slice keeps an axis (a sliced feature axis becomes a smaller feature)."""
        items = list(index) if isinstance(index, tuple) else [index]
        if Ellipsis in items:
            k = items.index(Ellipsis)
            fill = len(x.axes) - sum(1 for it in items if it is not None and it is not Ellipsis)
            items = items[:k] + [slice(None)] * fill + items[k + 1:]
        axes, i = [], 0
        for it in items:
            if it is None:
                axes.append(Axis("pos"))
            elif isinstance(it, slice):
                axes.append(x.axes[i])
                i += 1
            else:
                if x.axes[i].role == "feat":
                    raise FrontendError(f"{n.name}: integer indexing of a feature axis is not supported")
                i += 1
        axes += x.axes[i:]
        s_out = self.shapes(n)
        for k, a in enumerate(axes):
            if a.role == "feat" and a.dim.size != self.dim(s_out[0][k], s_out[1][k]).size or (
                    a.role == "feat" and self.dims.get((s_out[0][k], s_out[1][k])) is not a.dim):
                axes[k] = Axis("feat", self.dim(s_out[0][k], s_out[1][k]))
        return self.regroup(n, x, axes)

    def tuple_value(self, n):
        return ("split", n)

    def getitem(self, n, args):
        container, index = args
        if isinstance(container, tuple) and container and container[0] == "split":
            split_node = container[1]
            src = self.val(split_node.args[0])
            dim = split_node.kwargs.get("dim", split_node.args[2] if len(split_node.args) > 2 else -1)
            dim %= len(src.axes)
            if src.axes[dim].role != "feat":
                raise FrontendError(f"{n.name}: splitting along positions is not supported")
            s1, s2 = self.shapes(n)
            axes = list(src.axes)
            axes[dim] = Axis("feat", self.dim(s1[dim], s2[dim]))
            return Value(self.g.slice(src.tensor, self.feat_dims(axes), n.name), axes)
        if isinstance(container, Value):
            return self.index(n, container, index)
        if isinstance(container, tuple):
            return (container[0][index], container[1][index])
        raise FrontendError(f"{n.name}: unsupported indexing")
