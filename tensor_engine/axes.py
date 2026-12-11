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

import torch
from torch import fx, nn

from . import core
from .assumptions import Stated
from .fx_ops import IDENTITY_METHODS, REDUCTIONS as FX_REDUCTIONS, node_argument, op_key
from .graph import Dim



def shadow() -> bool:
    return os.environ.get("TE_AXES_SHADOW") == "1"

EQV_CAP = 1 << 20    # residue classes `Ext.eqv` may enumerate

NOT_DERIVED = Stated("axis extents not derived",
                     "the verified core is not built here, so AX typed and checked no traced extent")
# what `Ext.eqv`'s proofs of the shipped extents rest on (`Proofs/Core/Ext.lean`, `eqv_sound`)
EQV_PREMISES = (Stated("reshapes run", "a reshape runs only where its segments' products agree (each equation is "
                       "certified at every traced build and is a premise beyond them)"),
                Stated("counts are positive", "every extent and count a trace reads is at least 1"))

SORTS = {"B": "B", "F": "F", "C": "F", **dict.fromkeys("THWSD", "P")}       # input layout letters
ROLES = {"batch": "B", "pos": "P", "feat": "F"}
# ops whose output is the broadcast of their tensor operands (labels equal from the right)
ENTRYWISE = {"add", "sub", "mul", "truediv", "div", "pow", "where", "masked_fill", "maximum", "minimum", "iadd",
             "imul", "radd", "rmul", "lerp", "ge", "gt", "le", "lt", "eq", "ne", "clamp"}
# ops whose output has their first operand's type (other tensor operands are per-channel tables or dtype sources)
SAME_AS_FIRST = IDENTITY_METHODS | {"neg", "abs", "exp", "log", "sqrt", "rsqrt", "sin", "cos", "tanh", "sigmoid",
                                    "silu", "relu", "gelu", "softplus", "erf", "square", "softmax", "log_softmax",
                                    "normalize", "rms_norm", "layer_norm", "dropout", "detach", "reciprocal", "relu6",
                                    "leaky_relu", "elu", "hardtanh", "batch_norm", "group_norm", "instance_norm",
                                    "floor", "ceil", "round", "mish", "hardswish"}
ENTRYWISE_MODULES = (nn.RMSNorm, nn.LayerNorm, nn.Dropout, nn.Identity, nn.ReLU, nn.GELU, nn.SiLU, nn.Tanh,
                     nn.Sigmoid, nn.Softmax, nn.ReLU6, nn.LeakyReLU, nn.ELU, nn.Hardtanh, nn.Mish, nn.Hardswish,
                     nn.modules.batchnorm._BatchNorm, nn.GroupNorm, nn.modules.instancenorm._InstanceNorm)
POOL_MODULES = {nn.MaxPool1d: 1, nn.MaxPool2d: 2, nn.MaxPool3d: 3, nn.AvgPool1d: 1, nn.AvgPool2d: 2, nn.AvgPool3d: 3}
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
    opaque: dict[str, str] = field(default_factory=dict)

    # ----- recording --------------------------------------------------------------------------------------------
    def record(self, n: fx.Node) -> None:
        """Bind fx node ``n`` to its program node, else make it opaque."""
        values = [record.get(n.name) for record in self.records]
        try:
            self.bind(n, values)
        except Unbound as reason:
            if isinstance(values[0], torch.Tensor):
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
                raise Unbound(f"{arg.name} is no count AX derives")
            return self.scalars[arg.name]
        values = [_at(m, path) for m in self.groups[n.name]]
        if not all(type(v) is int for v in values):
            raise Unbound(f"argument {path} is not an int")
        return self.literal(f"lt:{n.name}:{'.'.join(map(str, path))}", values)

    def bind(self, n: fx.Node, values) -> None:
        v0, key = values[0], op_key(n)
        if n.op == "output" or isinstance(v0, torch.Size):
            return
        if n.op == "placeholder":
            return self.placeholder(n, values)
        if n.op == "get_attr":
            if not isinstance(v0, torch.Tensor):
                raise Unbound("a non-tensor attribute")
            return self.declared(n.name, values, f"pr:{n.target}", table=True)
        if type(v0) is int:
            self.scalars[n.name] = self.count(n, values)
            return
        if isinstance(v0, (tuple, list)) and key in ("split", "chunk"):
            return self.split(n, values)
        if not isinstance(v0, torch.Tensor):
            raise Unbound(f"{key or n.target} gives no tensor")
        if n.op == "call_module":
            return self.module(n, values, self.modules[n.target])
        if key in ENTRYWISE:
            return self.entrywise(n, values, [a for a in _inputs(n) if a.name in self.bodies])
        if key in SAME_AS_FIRST:
            return self.entrywise(n, values, [n.args[0]])
        handler = BINDINGS.get(key)
        if handler is None:
            raise Unbound(f"{key or n.target} has no binding row")
        handler(self, n, values)

    # ----- declared axes and counts ---------------------------------------------------------------------------
    def placeholder(self, n, values) -> None:
        layout = self.layouts.get(n.name)
        if not isinstance(values[0], torch.Tensor) or layout is None or len(layout) != values[0].dim():
            raise Unbound("an input without a layout")
        atoms = [f"{SORTS.get(letter, 'U')} {self.var(f'in:{n.name}:{k}', [v.shape[k] for v in values])}"
                 for k, letter in enumerate(layout)]
        self.node(n.name, f"in {len(atoms)} {' '.join(atoms)}", values)

    def declared(self, name: str, values, stem: str, table: bool = False) -> None:
        """A module parameter a binding row reads (sort F; per axis its literal size, a leaf where the builds differ) or
        a table read by value (U, a leaf per axis: its sorts and extents are its readers', which unification prefers)."""
        sizes = [[v.shape[k] for v in values] for k in range(values[0].dim())]
        atoms = [f"U {self.var(f'{stem}:{k}', size)}" if table else f"F {ext(self.literal(f'{stem}:{k}', size))}"
                 for k, size in enumerate(sizes)]
        self.node(name, f"in {len(atoms)} {' '.join(atoms)}", values)

    def param(self, name: str) -> str:
        if name not in self.bodies:
            self.declared(name, [build[name] for build in self.params], f"pr:{name}")
        return name

    def count(self, n, values) -> object:
        """An int-valued node: a size read or arithmetic of counts, else a per-build leaf."""
        key = op_key(n)
        source = n.args[0] if key == "size" and len(n.args) == 2 else _shape_of(n.args[0]) if key == "getitem" \
            else None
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
        x = n.args[0] if n.args else None
        if isinstance(module, ENTRYWISE_MODULES):
            return self.entrywise(n, values, [x])
        if isinstance(module, nn.Linear):
            return self.linear(n, values, x, self.param(f"{n.target}.weight"))
        if isinstance(module, nn.Embedding):
            ids = [f"a{k}" for k in range(self.rank(x))]
            return self.ein(n.name, [(x.name, ids), (self.param(f"{n.target}.weight"), ["v", "d"])], [*ids, "d"],
                            values)
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            return self.conv(n, values, x, module)
        if type(module) in POOL_MODULES:
            return self.pool(n, values, x, module)
        raise Unbound(f"module {type(module).__name__} has no binding row")

    def conv(self, n, values, x, module) -> None:
        """Windows along each spatial axis (`aff`), then the weight's label equality over channels and taps."""
        spatial = len(module.kernel_size)
        if self.rank(x) != spatial + 2 or isinstance(module.padding, str) or module.padding_mode != "zeros" \
                or module.groups != 1:
            raise Unbound("a conv binding needs a batch axis, one group and explicit zero padding")
        windows = [f"aff {2 + 2 * j} c {p} c {p} {s} {d} {k}" for j, (k, s, p, d) in enumerate(
            zip(module.kernel_size, module.stride, module.padding, module.dilation))]
        self.ix(f"{n.name}#windows", x.name, windows)
        taps = [f"t{j}" for j in range(spatial)]
        grid = [label for j in range(spatial) for label in (f"e{j}", f"t{j}")]
        self.ein(n.name, [(f"{n.name}#windows", ["b", "c", *grid]),
                          (self.param(f"{n.target}.weight"), ["o", "c", *taps])],
                 ["b", "o", *(f"e{j}" for j in range(spatial))], values)

    def pool(self, n, values, x, module) -> None:
        """Windows along each trailing spatial axis (`aff`), their taps reduced."""
        spatial = POOL_MODULES[type(module)]
        each = lambda v: tuple(v) if isinstance(v, (tuple, list)) else (v,) * spatial     # noqa: E731
        kernel, stride, padding = each(module.kernel_size), each(module.stride or module.kernel_size), \
            each(module.padding)
        dilation = each(getattr(module, "dilation", 1))
        if getattr(module, "ceil_mode", False):
            raise Unbound("a ceil-mode pool (its window-start guard is not in `Aff`)")
        rank = self.rank(x)
        lead = rank - spatial
        windows = [f"aff {lead + 2 * j} c {p} c {p} {s} {d} {k}" for j, (k, s, p, d) in enumerate(
            zip(kernel, stride, padding, dilation))]
        self.ix(f"{n.name}#windows", x.name, windows)
        labels = [f"a{k}" for k in range(lead)]
        grid = [label for j in range(spatial) for label in (f"e{j}", f"t{j}")]
        self.ein(n.name, [(f"{n.name}#windows", [*labels, *grid])], [*labels, *(f"e{j}" for j in range(spatial))],
                 values)

    def getitem(self, n, values) -> None:
        source, index = n.args
        if source.name in self.pieces:
            origin, axis, pieces = self.pieces[source.name]
            lo, hi = pieces[index]
            crop = f"aff {axis} {ext(('*', -1, lo))} {ext(sub(hi, ('s', origin, axis)))} 1 1 1"
            return self.ix(n.name, origin, [crop, f"drop {axis + 1}"], values)
        rank = self.rank(source)
        index = index if isinstance(index, tuple) else (index,)
        if sum(i is Ellipsis for i in index) > 1:
            raise Unbound("an index with two ellipses")
        axis, read, instructions = 0, 0, []         # output axis so far, source axis read so far
        for p, i in enumerate(index):
            if i is Ellipsis:
                skip = rank - sum(j is not None and j is not Ellipsis for j in index)
                axis, read = axis + skip, read + skip
            elif i is None:
                instructions.append(f"bc {axis} c 1")
                axis += 1
            elif isinstance(i, slice):
                start = 0 if i.start is None else self.bound(n, p, "start", i.start)
                step = 1 if i.step is None else i.step
                if type(step) is not int or step < 1 or type(start) is int and start < 0 \
                        or type(i.stop) is int and i.stop < 0:
                    raise Unbound("a slice with a negative step or a bound from the end")
                frame = ("s", source.name, read)          # a stop past the axis clamps to it, as torch's
                hi = 0 if i.stop is None else sub(("m", self.bound(n, p, "stop", i.stop), frame), frame)
                instructions += [f"aff {axis} {ext(('*', -1, start))} {ext(hi)} {step} 1 1", f"drop {axis + 1}"]
                axis, read = axis + 1, read + 1
            elif type(i) is int and i >= 0:
                instructions += [f"gat {axis} c 1", f"drop {axis}"]
                read += 1
            else:
                raise Unbound("a tensor index or an index from the end")
        self.ix(n.name, source.name, instructions or [f"perm {rank} {' '.join(map(str, range(rank)))}"], values)

    def bound(self, n, p: int, part: str, b) -> object:
        """Slice bound ``part`` of index item ``p`` of getitem ``n`` as an extent tree."""
        if isinstance(b, fx.Node):
            return self.scalar(n, (), b)
        index = [m.args[1] if isinstance(m.args[1], tuple) else (m.args[1],) for m in self.groups[n.name]]
        return self.literal(f"lt:{n.name}:{p}:{part}", [getattr(i[p], part) for i in index])

    def split(self, n, values) -> None:
        source = _inputs(n)[0]
        rank = self.rank(source)
        dim = node_argument(n, "dim", 2, 0) % rank
        offset, pieces = 0, []
        for k, sizes in enumerate(zip(*([piece.shape[dim] for piece in v] for v in values))):
            size = self.literal(f"pc:{n.name}:{k}", sizes)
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
                out[name] = _unescape(tokens[k])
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
        if not isinstance(value, Value) or value.tensor is None or name not in prog.shapes \
                or len(value.axes) != len(prog.shapes[name][0]):     # an objective folding its reduced axes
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
                disagreements.append((where, "sort", sort, role))
            leaves = {name.split(":")[0] for name in re.findall(r"(?:^| )v (\S+)", tokens)}
            if "fr" in leaves:
                verdicts["through-opaque"] += 1
                continue
            if leaves & {"lt", "pc"}:
                verdicts["leaf"] += 1
                continue
            shipped = _lowered(axis.runtime_position, prog, dim_sizes, inputs)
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


def _lowered(expr, prog: AxisProg, dim_sizes: dict, inputs: dict) -> str | None:
    """A shipped extent expression (`graph.count_value`'s) as extent tokens (None: none; its leaves become count
    leaves)."""
    if expr is None:
        return None

    def low(e):
        if type(e) is int:
            return e
        if isinstance(e, Dim):
            if e.name not in dim_sizes:
                raise Unbound(f"a dim {e.name} with no per-build sizes")
            return prog.var(f"dim:{e.name}", dim_sizes[e.name])
        kind, *args = e
        if kind == "input":
            return f"v in:{inputs.get(args[0], args[0])}:{args[1]}"
        if kind in ("add", "mul"):
            out = low(args[0])
            for a in args[1:]:
                out = ("+" if kind == "add" else "*", out, low(a))
            return out
        if kind in ("floordiv", "mod") and type(args[1]) is int:
            return ("/" if kind == "floordiv" else "%", low(args[0]), args[1])
        if kind == "conv" or kind == "pool" and args[5] is False:
            source, k, s, p, d = args[:5]
            return ("+", ("/", sub(("+", low(source), 2 * p), d * (k - 1) + 1), s), 1)
        if kind == "slice" and (args[3] is None or args[3] == 1) and all(type(b) is int and b >= 0 or b is None
                                                                          for b in args[1:3]):
            stop = low(args[0]) if args[2] is None else ("m", low(args[0]), args[2])
            return ("M", sub(stop, args[1] or 0), 0)
        raise Unbound(f"a shipped extent kind {kind}")

    try:
        return ext(low(expr))
    except (Unbound, TypeError, ValueError):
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


def _unescape(token: str) -> str:
    return core._unname(token)


def _at(node, path: tuple):
    """The argument of ``node`` at ``path``: a position or keyword, then indices into tuples."""
    head, *rest = path or (0,)
    out = node.kwargs[head] if isinstance(head, str) else node.args[head]
    for i in rest:
        out = out[i]
    return out


def _dim_path(n, k: int) -> tuple:
    """`_at` path of `_dims(n)`'s ``k``-th entry."""
    return (1, k) if len(n.args) == 2 and isinstance(n.args[1], (tuple, list)) else (1 + k,)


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


def _dims(n) -> list:
    """The int arguments after the tensor (a tuple or varargs)."""
    args = n.args[1:]
    return list(args[0]) if len(args) == 1 and isinstance(args[0], (tuple, list)) else list(args)


def _perm(prog: AxisProg, n, values):
    rank, key = values[0].dim(), op_key(n)
    order = list(range(rank))
    if key in ("transpose", "swapaxes"):
        a, b = (node_argument(n, name, k) % rank for k, name in ((1, "dim0"), (2, "dim1")))
        order[a], order[b] = order[b], order[a]
    elif key == "t":
        order.reverse()
    else:
        order = [d % rank for d in _dims(n) or n.kwargs["dims"]]
    source = _inputs(n)[0]
    prog.rank(source)
    prog.ix(n.name, source.name, [f"perm {rank} {' '.join(map(str, order))}"], values)


def _reshape(prog: AxisProg, n, values):
    source, key = n.args[0], op_key(n)
    rank = prog.rank(source)
    kept = lambda ks: [("s", source.name, k) for k in ks]      # noqa: E731
    if key == "flatten":
        start = (n.args[1] if len(n.args) > 1 else n.kwargs.get("start_dim", 0)) % rank
        end = (n.args[2] if len(n.args) > 2 else n.kwargs.get("end_dim", -1)) % rank
        outs = [*kept(range(start)), "?", *kept(range(end + 1, rank))]
    elif key == "unflatten":
        dim = n.args[1] % rank
        sizes = ["?" if s == -1 else prog.scalar(n, (2, j), s) for j, s in enumerate(n.args[2])]
        outs = [*kept(range(dim)), *sizes, *kept(range(dim + 1, rank))]
    elif len(n.args) == 2 and _shape_of(n.args[1]) is not None:
        like = _shape_of(n.args[1])
        outs = [("s", like.name, k) for k in range(prog.rank(like))]
    else:
        outs = []
        for k, a in enumerate(_dims(n)):
            if type(a) is int and a == -1:
                outs.append("?")
            else:
                outs.append(prog.scalar(n, _dim_path(n, k), a))
    prog.ix(n.name, source.name, [f"radix {len(outs)} {' '.join('?' if o == '?' else ext(o) for o in outs)}"],
            values)


def _unsqueeze(prog: AxisProg, n, values):
    prog.rank(n.args[0])
    prog.ix(n.name, n.args[0].name, [f"bc {n.args[1] % values[0].dim()} c 1"], values)


def _squeeze(prog: AxisProg, n, values):
    source = n.args[0]
    rank = prog.rank(source)
    dims = _dims(n) or [k for k in range(rank) if all(r[source.name].shape[k] == 1 for r in prog.records)]
    if not all(type(d) is int for d in dims):
        raise Unbound("a squeeze of non-literal dims")
    prog.ix(n.name, source.name, [f"drop {d}" for d in sorted({d % rank for d in dims}, reverse=True)], values)


def _expand(prog: AxisProg, n, values):
    source, sizes = n.args[0], _dims(n)
    rank = prog.rank(source)
    new = len(sizes) - rank
    instructions = [f"bc 0 {ext(prog.scalar(n, _dim_path(n, k), s))}"
                    for k, s in reversed(list(enumerate(sizes[:new])))]
    for k, s in enumerate(sizes[new:]):
        if not (type(s) is int and s == -1) and any(v.shape[new + k] != r[source.name].shape[k]
                                                    for v, r in zip(values, prog.records)):
            instructions += [f"drop {new + k}", f"bc {new + k} {ext(prog.scalar(n, _dim_path(n, new + k), s))}"]
    prog.ix(n.name, source.name, instructions or [f"perm {rank} {' '.join(map(str, range(rank)))}"], values)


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
    prog.ix(n.name, source.name, [f"bc {dim + 1} {ext(repeats)}",
                                  f"radix {rank} {' '.join('?' if o == '?' else ext(o) for o in outs)}"], values)


def _movedim(prog: AxisProg, n, values):
    rank = prog.rank(n.args[0])
    sources, targets = (n.args[1], n.args[2]) if len(n.args) > 2 else (n.kwargs["source"], n.kwargs["destination"])
    sources, targets = ([d % rank for d in (v if isinstance(v, (tuple, list)) else [v])] for v in (sources, targets))
    rest = iter(k for k in range(rank) if k not in sources)
    placed = dict(zip(targets, sources))
    order = [placed[k] if k in placed else next(rest) for k in range(rank)]
    prog.ix(n.name, n.args[0].name, [f"perm {rank} {' '.join(map(str, order))}"], values)


def _pad(prog: AxisProg, n, values):
    """A constant pad: per padded axis a window of one tap over the frame padded by (before, after)."""
    source, pads = n.args[0], n.args[1] if len(n.args) > 1 else n.kwargs["pad"]
    mode = n.args[2] if len(n.args) > 2 else n.kwargs.get("mode", "constant")
    rank = prog.rank(source)
    if mode != "constant":
        raise Unbound(f"a {mode} pad (a `Cat` of windows, not bound)")
    instructions = []
    for j in range(len(pads) // 2):
        axis = rank - 1 - j
        before, after = (prog.scalar(n, (1, i) if len(n.args) > 1 else ("pad", i), pads[i])
                         for i in (2 * j, 2 * j + 1))
        instructions += [f"aff {axis} {ext(before)} {ext(after)} 1 1 1", f"drop {axis + 1}"]
    prog.ix(n.name, source.name, instructions, values)


def _repeat(prog: AxisProg, n, values):
    """A tile: per axis repeated r times, extent r·v, coordinate c reading c mod v (`mod`)."""
    source, repeats = n.args[0], _dims(n)
    rank = prog.rank(source)
    if len(repeats) != rank:
        raise Unbound("a repeat that adds leading axes")
    instructions = [f"mod {k} {ext(('*', prog.scalar(n, _dim_path(n, k), r), ('s', source.name, k)))} 0"
                    for k, r in enumerate(repeats) if not (type(r) is int and r == 1)]
    prog.ix(n.name, source.name, instructions or [f"perm {rank} {' '.join(map(str, range(rank)))}"], values)


def _embedding(prog: AxisProg, n, values):
    ids, weight = n.args[:2]
    labels = [f"a{k}" for k in range(prog.rank(ids))]
    prog.rank(weight)
    prog.ein(n.name, [(ids.name, labels), (weight.name, ["v", "d"])], [*labels, "d"], values)


def _arange(prog: AxisProg, n, values):
    """A fresh index axis whose extent is its (end - start) / step count, all literal or a count AX derives."""
    args = n.args
    if len(args) != 1 or n.kwargs.get("step", 1) != 1 or "start" in n.kwargs:
        raise Unbound("an arange other than arange(end)")
    prog.node(n.name, f"in 1 U {ext(prog.scalar(n, (0,), args[0]))}", values)


def _cat(prog: AxisProg, n, values):
    tensors = n.args[0] if n.args else n.kwargs["tensors"]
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


def _reduce(prog: AxisProg, n, values):
    source = n.args[0]
    rank = prog.rank(source)
    dims = n.args[1] if len(n.args) > 1 else n.kwargs.get("dim")
    keep = n.kwargs.get("keepdim", n.args[2] if len(n.args) > 2 else False)
    dims = dims if isinstance(dims, (tuple, list)) else [dims]
    dims = dims or range(rank)                       # an empty dim list reduces every axis
    if not all(type(d) is int for d in dims):
        raise Unbound("a reduction over every or non-literal dims")
    dims = {d % rank for d in dims}
    labels = [f"a{k}" for k in range(rank)]
    kept = [label for k, label in enumerate(labels) if k not in dims]
    if not keep:
        return prog.ein(n.name, [(source.name, labels)], kept, values)
    prog.ein(f"{n.name}#sum", [(source.name, labels)], kept)
    prog.ix(n.name, f"{n.name}#sum", [f"bc {d} c 1" for d in sorted(dims)], values)


BINDINGS = {
    **dict.fromkeys(("transpose", "swapaxes", "permute", "t"), _perm),
    **dict.fromkeys(("view", "reshape", "flatten", "unflatten"), _reshape),
    "unsqueeze": _unsqueeze, "squeeze": _squeeze, "expand": _expand, "repeat_interleave": _repeat_interleave,
    **dict.fromkeys(("cat", "concat", "concatenate"), _cat),
    "linear": _linear, **dict.fromkeys(("matmul", "bmm"), _matmul),
    "scaled_dot_product_attention": _attention, "movedim": _movedim, "pad": _pad, "repeat": _repeat,
    "embedding": _embedding, "arange": _arange,
    "getitem": AxisProg.getitem,
    **dict.fromkeys(REDUCTIONS, _reduce),
}
