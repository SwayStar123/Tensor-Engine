"""Semantics-preserving rewrites of plain-PyTorch modules, and the comparison of the engine's rules across them.

A rewrite maps a built model (and its example inputs) to the same function written another way, or returns None where
it changes nothing. Module rewrites swap torch leaves for equivalent code; graph rewrites re-trace each user module's
own forward (its children kept as calls), edit that graph and install it as the module's forward. A parameter a
rewrite creates records the original parameters it holds the rows of (`SOURCES`), so rules compare across the rewrite.
"""
from __future__ import annotations

import copy
import inspect
import operator
from collections.abc import Callable
from dataclasses import dataclass, replace
from types import SimpleNamespace

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.fx.graph_module import _forward_from_src
from torch.fx.passes.shape_prop import ShapeProp

from tensor_engine import MultiplierFree, UnitInit, derive_for, parameterize, trace
from tensor_engine.exponents import ONE, Mono
from tensor_engine.frontend import FX_TRACE_ERRORS, _leaf_functions
from tensor_engine.onset import invariant_params
from tensor_engine.rescaling import Rescalings, moved_rule
from tensor_engine.solve import eps_sized_for

GAUGES = {gauge.name: gauge for gauge in (MultiplierFree(), UnitInit())}
SOURCES = "_metamorphic_sources"     # attribute of a created parameter: the original parameters it holds rows of
COMPARED = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2", "status",
            "plain_step", "memory_class")


# ----- module rewrites -------------------------------------------------------------------------------------------

class _Linear(nn.Module):
    """nn.Linear written as ``form``."""

    def __init__(self, linear: nn.Linear, form: str):
        super().__init__()
        self.weight, self.bias, self.form = linear.weight, linear.bias, form

    def forward(self, x):
        if self.form == "functional":
            return F.linear(x, self.weight, self.bias)
        if self.form == "einsum":
            y = torch.einsum("...i,oi->...o", x, self.weight)
        elif self.form == "matmul":
            y = torch.matmul(x, self.weight.t())
        else:
            y = x @ self.weight.T
        return y if self.bias is None else y + self.bias


class _LayerNorm(nn.Module):
    """nn.LayerNorm over the last axis, written out."""

    def __init__(self, norm: nn.LayerNorm):
        super().__init__()
        self.weight, self.bias, self.eps = norm.weight, norm.bias, norm.eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = ((x - mean) ** 2).mean(-1, keepdim=True)
        y = (x - mean) / torch.sqrt(var + self.eps)
        y = y if self.weight is None else y * self.weight
        return y if self.bias is None else y + self.bias


class _RMSNorm(nn.Module):
    """nn.RMSNorm over the last axis, written out."""

    def __init__(self, norm: nn.RMSNorm):
        super().__init__()
        self.weight = norm.weight
        self.eps = torch.finfo(torch.get_default_dtype()).eps if norm.eps is None else norm.eps

    def forward(self, x):
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return y if self.weight is None else y * self.weight


class _SplitLinear(nn.Module):
    """nn.Linear as ``k`` linears over its output rows: consecutive blocks, or every k-th row (interleaved)."""

    def __init__(self, linear: nn.Linear, k: int, interleaved: bool):
        super().__init__()
        rows = [slice(j, None, k) if interleaved else slice(j * linear.out_features // k,
                                                           (j + 1) * linear.out_features // k) for j in range(k)]
        self.parts = nn.ModuleList(nn.Linear(linear.in_features, len(range(linear.out_features)[r]),
                                             bias=linear.bias is not None) for r in rows)
        for part, r in zip(self.parts, rows):
            for name in ("weight", "bias"):
                source = getattr(linear, name)
                if source is not None:
                    setattr(part, name, _created(source.detach()[r].clone(), source))
        self.interleaved = interleaved

    def forward(self, x):
        outs = [part(x) for part in self.parts]
        return torch.stack(outs, dim=-1).flatten(-2) if self.interleaved else torch.cat(outs, dim=-1)


def _created(value: torch.Tensor, *sources: nn.Parameter) -> nn.Parameter:
    parameter = nn.Parameter(value, requires_grad=sources[0].requires_grad)
    setattr(parameter, SOURCES, sources)
    return parameter


def _replace(model: nn.Module, matches: Callable[[str, nn.Module], bool], make: Callable[[nn.Module], nn.Module]):
    """``model`` with every module ``matches(path, module)`` accepts replaced by ``make(module)`` (None: none
    matched)."""
    found = [(path, m) for path, m in model.named_modules(remove_duplicate=False) if path and matches(path, m)]
    made = {}
    for path, m in found:
        parent, _, name = path.rpartition(".")
        made.setdefault(id(m), make(m))
        setattr(model.get_submodule(parent), name, made[id(m)])
    return model if found else None


def linear_form(form: str):
    return lambda model, inputs: _replace(model, lambda _, m: type(m) is nn.Linear, lambda m: _Linear(m, form))


def manual_norms(model, inputs):
    plain = lambda _, m: (type(m) is nn.LayerNorm and len(m.normalized_shape) == 1 or  # noqa: E731
                       type(m) is nn.RMSNorm and len(m.normalized_shape) == 1)
    return _replace(model, plain, lambda m: _LayerNorm(m) if isinstance(m, nn.LayerNorm) else _RMSNorm(m))


class Planned:
    """A rewrite whose choices depend on sizes: it records what it could rewrite (``found``, keyed alike in every
    block of a stack) and rewrites only ``only`` (`compare` sets it to what every build allows, so all builds are
    rewritten alike; None: all it can)."""

    def __init__(self):
        self.only, self.found = None, set()

    def allowed(self, key) -> bool:
        self.found.add(key)
        return self.only is None or key in self.only

    def chosen(self, builds: list[set]) -> set:
        """What to rewrite given what each build could (default: what every build could)."""
        return set.intersection(*builds)


class SplitLinears(Planned):
    """Every nn.Linear whose rows split into ``k`` equal parts as `_SplitLinear`."""

    def __init__(self, k: int, interleaved: bool):
        super().__init__()
        self.k, self.interleaved = k, interleaved

    def __call__(self, model, inputs):
        splits = {path for path, m in model.named_modules() if type(m) is nn.Linear and m.out_features % self.k == 0
                  and self.allowed(".".join("#" if atom.isdigit() else atom for atom in path.split(".")))}
        return _replace(model, lambda path, m: path in splits, lambda m: _SplitLinear(m, self.k, self.interleaved))


# ----- graph rewrites --------------------------------------------------------------------------------------------

def _user(m: nn.Module) -> bool:
    return not type(m).__module__.startswith("torch.")


class _ChildrenAsCalls(fx.Tracer):
    """Traces one module's own forward: every submodule stays a call."""

    def __init__(self):
        super().__init__(autowrap_functions=tuple(_leaf_functions()))

    def is_leaf_module(self, m, path):
        return True


def _none_arguments(model: nn.Module, inputs: tuple) -> dict[nn.Module, frozenset] | None:
    """Each user module's forward arguments passed as None in a run on ``inputs`` (None: a module called with
    different ones, which one graph cannot serve)."""
    found, hooks = {}, []

    def record(m, args, kwargs):
        bound = inspect.signature(type(m).forward).bind(m, *args, **kwargs)
        bound.apply_defaults()
        found.setdefault(m, set()).add(frozenset(k for k, v in bound.arguments.items() if v is None))

    for m in model.modules():
        if _user(m):
            hooks.append(m.register_forward_pre_hook(record, with_kwargs=True))
    with torch.no_grad():
        model(*inputs)
    for hook in hooks:
        hook.remove()
    return None if any(len(calls) > 1 for calls in found.values()) else {m: next(iter(c)) for m, c in found.items()}


def _graphs(model: nn.Module, inputs: tuple) -> dict[str, fx.GraphModule] | None:
    """Each called user module's own forward graph (its None arguments constant), its nodes annotated with
    ``tensor_meta`` from running ``inputs`` (None: a user module's forward does not trace this way)."""
    nones = _none_arguments(model, inputs)
    if nones is None:
        return None
    graphs = {}
    for path, m in model.named_modules():
        if m not in nones:
            continue
        try:
            graph = _ChildrenAsCalls().trace(m, concrete_args=dict.fromkeys(nones[m]))
        except FX_TRACE_ERRORS:     # a forward plain fx cannot trace: this rewrite does not apply
            return None
        graphs[path] = fx.GraphModule(m, graph)
        object.__setattr__(graphs[path], "metamorphic_module", m)
    _install(graphs, record=True)
    with torch.no_grad():
        model(*inputs)
    return graphs


def _install(graphs: dict[str, fx.GraphModule], record: bool = False) -> None:
    """Make each graph its module's forward (``record``: a forward that runs it with shape propagation)."""
    for gm in graphs.values():
        m = gm.metamorphic_module
        cls = getattr(m, "_metamorphic_class", type(m))
        if record:
            signature = inspect.signature(cls.forward)

            def forward(self, *args, _gm=gm, _signature=signature, **kwargs):
                bound = _signature.bind(self, *args, **kwargs)
                bound.apply_defaults()
                return ShapeProp(_gm).propagate(*list(bound.arguments.values())[1:])
        else:
            code = gm.graph.python_code(root_module="self")
            forward = _forward_from_src(code.src, code.globals)
        object.__setattr__(m, "_metamorphic_class", cls)
        m.__class__ = type(cls.__name__, (cls,), {"forward": forward, "__module__": cls.__module__})


def _tensor(node) -> bool:
    meta = node.meta.get("tensor_meta") if isinstance(node, fx.Node) else None
    return meta is not None and hasattr(meta, "dtype") and meta.dtype.is_floating_point


def graph_rewrite(edit: Callable[[fx.GraphModule, nn.Module], bool]):
    """A rewrite editing each user module's graph in place (``edit`` returns whether it changed anything)."""
    def rewrite(model, inputs):
        graphs = _graphs(model, inputs)
        if graphs is None:
            return None
        changed = [edit(gm, gm.metamorphic_module) for gm in graphs.values()]
        _install(graphs)
        return model if any(changed) else None
    return rewrite


def _sum_list(a, b):
    return sum([a, b])


def _adds(form: str):
    replacement = {"torch.add": torch.add, "sum": _sum_list, "stack": lambda a, b: torch.stack([a, b]).sum(0)}[form]

    def edit(gm, m):
        found = [n for n in gm.graph.nodes if n.op == "call_function" and n.target is operator.add
                 and all(_tensor(a) for a in n.args)
                 and (form != "stack" or n.args[0].meta["tensor_meta"].shape == n.args[1].meta["tensor_meta"].shape)]
        for n in found:
            if form == "stack":
                with gm.graph.inserting_before(n):
                    stacked = gm.graph.call_function(torch.stack, ([n.args[0], n.args[1]],))
                    total = gm.graph.call_method("sum", (stacked, 0))
                n.replace_all_uses_with(total)
                gm.graph.erase_node(n)
            else:
                n.target = replacement
        return bool(found)
    return edit


def _identities(form: str, at_user_calls: bool = False):
    def wrap(graph, x):
        if form == "mul1":
            return graph.call_function(operator.mul, (x, 1))
        if form == "transpose2":
            return graph.call_method("transpose", (graph.call_method("transpose", (x, -1, -2)), -1, -2))
        return graph.call_method("flatten", (graph.call_method("unflatten", (x, -1, (2, -1))), -2))

    def edit(gm, m):
        found = [n for n in gm.graph.nodes if _tensor(n) and (
                    n.op == "placeholder" and not at_user_calls
                    or n.op == "call_module" and _user(gm.get_submodule(n.target)) == at_user_calls)
                 and (form != "transpose2" or len(n.meta["tensor_meta"].shape) >= 2)
                 and (form != "reshape" or n.meta["tensor_meta"].shape[-1] % 2 == 0)]
        for n in found:
            users = list(n.users)
            with gm.graph.inserting_before(n.next):
                wrapped = wrap(gm.graph, n)
            for user in users:
                user.replace_input_with(n, wrapped)
        return bool(found)
    return edit


def reordered(gm, m):
    """Another topological order: always the latest-written ready node first (independent branches swap); none where
    a node is impure (in place, random), whose order matters."""
    nodes = list(gm.graph.nodes)
    if any(n.op not in ("placeholder", "output") and n.is_impure() for n in nodes):
        return False
    position = {n: i for i, n in enumerate(nodes)}
    pending = {n: len(set(n.all_input_nodes)) for n in nodes}
    ready = [n for n in nodes if pending[n] == 0 and n.op != "placeholder"]
    order = [n for n in nodes if n.op == "placeholder"]
    for n in order:
        for user in n.users:
            pending[user] -= 1
            if pending[user] == 0:
                ready.append(user)
    while ready:
        n = max(ready, key=lambda r: (r.op != "output", position[r]))
        ready.remove(n)
        order.append(n)
        for user in n.users:
            pending[user] -= 1
            if pending[user] == 0:
                ready.append(user)
    if order == nodes:
        return False
    previous = gm.graph._root
    for n in order:
        previous.append(n)
        previous = n
    return True


class Narrowed(Planned):
    """Tensor slices with literal bounds 0 <= start <= stop, and equal-size splits, written as ``torch.narrow`` where
    the axis's extent varies across builds and holds the slice in each: fixed by the build, not the input, so the
    narrow is the slice for every input (a bounded slice of an input-sized axis, e.g. ``x[:, :4]``, clips where a
    narrow would raise: kept)."""

    def __init__(self):
        super().__init__()
        self.extents = {}

    def __call__(self, model, inputs):
        return graph_rewrite(self.edit)(model, inputs)

    def chosen(self, builds: list[set]) -> set:
        return {key for key in set.intersection(*builds) if len(self.extents[key]) > 1}

    def _candidate(self, m, n, extent) -> bool:
        key = (type(m).__qualname__, n.name)
        self.extents.setdefault(key, set()).add(extent)
        return self.allowed(key)

    def edit(self, gm, m):
        changed = False
        for n in list(gm.graph.nodes):
            if n.op == "call_method" and n.target == "split" and len(n.args) > 1 and _tensor(n.args[0]) \
                    and isinstance(n.args[1], int):
                dim = n.kwargs.get("dim", n.args[2] if len(n.args) > 2 else 0)
                size, x = n.args[1], n.args[0]
                extent = x.meta["tensor_meta"].shape[dim]
                pieces = [u for u in n.users if u.op == "call_function" and u.target is operator.getitem
                          and isinstance(u.args[1], int) and u.args[1] >= 0]
                if not pieces or not self._candidate(m, n, extent):
                    continue
                for u in pieces:
                    start = u.args[1] * size
                    with gm.graph.inserting_before(u):
                        piece = gm.graph.call_function(torch.narrow, (x, dim, start, min(size, extent - start)))
                    piece.meta = dict(u.meta)
                    u.replace_all_uses_with(piece)
                    gm.graph.erase_node(u)
                changed = True
            elif n.op == "call_function" and n.target is operator.getitem and _tensor(n.args[0]):
                index = n.args[1] if isinstance(n.args[1], tuple) else (n.args[1],)
                shape = n.args[0].meta["tensor_meta"].shape
                if not (index and index[0] is Ellipsis and len(index) == 2 or all(isinstance(i, slice) for i in index)):
                    continue
                dims = range(len(shape) - 1, len(shape)) if index[0] is Ellipsis else range(len(index))
                items = index[1:] if index[0] is Ellipsis else index
                cuts = [(dim, i.start or 0, i.stop) for dim, i in zip(dims, items) if i != slice(None)]
                if not cuts or not all(isinstance(i, slice) and i.step in (None, 1) for i in items) or not all(
                        isinstance(a, int) and isinstance(b, int) and 0 <= a <= b <= shape[dim] for dim, a, b in cuts) \
                        or not self._candidate(m, n, tuple(shape[dim] for dim, _, _ in cuts)):
                    continue
                x = n.args[0]
                with gm.graph.inserting_before(n):
                    for dim, start, stop in cuts:
                        x = gm.graph.call_function(torch.narrow, (x, dim, start, stop - start))
                x.meta = dict(n.meta)
                n.replace_all_uses_with(x)
                gm.graph.erase_node(n)
                changed = True
        return changed


def _view_forms(gm, m):
    """``view`` as ``reshape``, ``transpose`` as ``permute``."""
    changed = False
    for n in gm.graph.nodes:
        if n.op != "call_method" or not _tensor(n.args[0]):
            continue
        if n.target == "view" and not any(isinstance(a, torch.dtype) for a in n.args[1:]):
            n.target, changed = "reshape", True
        elif n.target == "transpose" and len(n.args) == 3 and not n.kwargs:
            rank = len(n.args[0].meta["tensor_meta"].shape)
            a, b = (d % rank for d in n.args[1:])
            order = list(range(rank))
            order[a], order[b] = order[b], order[a]
            n.target, n.args, changed = "permute", (n.args[0], *order), True
    return changed


class FusedSiblings(Planned):
    """Sibling nn.Linear children of one module applied to one input (same fan-in and bias) as one linear whose output
    is sliced back: blocked, or (equal sizes) interleaved row by row. A group fuses in every build or in none
    (``only``: the groups `compare` found fusable in each build; None: every fusable group)."""

    def __init__(self, interleaved: bool):
        super().__init__()
        self.interleaved = interleaved

    def __call__(self, model, inputs):
        return graph_rewrite(self.edit)(model, inputs)

    def edit(self, gm, m):
        groups = {}
        for n in gm.graph.nodes:
            child = getattr(m, n.target, None) if n.op == "call_module" and "." not in n.target else None
            if type(child) is nn.Linear and len(n.args) == 1 and not n.kwargs:
                groups.setdefault((n.args[0], child.in_features, child.bias is None), []).append((n, child))
        changed = False
        for (x, _, _), members in groups.items():
            linears = [child for _, child in members]
            target = "fused_" + "_".join(n.target for n, _ in members)
            if len(members) < 2 or len({id(c) for c in linears}) < len(linears) or (
                    self.interleaved and len({c.out_features for c in linears}) > 1):
                continue
            if not self.allowed((type(m).__qualname__, target)):
                continue
            fused = nn.Linear(linears[0].in_features, sum(c.out_features for c in linears),
                              bias=linears[0].bias is not None)
            for name in ("weight", "bias"):
                parts = [getattr(c, name) for c in linears]
                if parts[0] is not None:
                    value = (torch.stack([p.detach() for p in parts], 1).flatten(0, 1) if self.interleaved
                             else torch.cat([p.detach() for p in parts]))
                    setattr(fused, name, _created(value, *parts))
            m.add_module(target, fused)
            gm.add_module(target, fused)
            first = min((n for n, _ in members), key=lambda n: list(gm.graph.nodes).index(n))
            with gm.graph.inserting_before(first):
                y = gm.graph.call_module(target, (x,))
                if self.interleaved:
                    y = gm.graph.call_method("unflatten", (y, -1, (linears[0].out_features, len(linears))))
                    pieces = [gm.graph.call_function(operator.getitem, (y, (Ellipsis, j)))
                              for j in range(len(linears))]
                else:
                    start, pieces = 0, []
                    for c in linears:
                        pieces.append(gm.graph.call_function(operator.getitem, (
                            y, (Ellipsis, slice(start, start + c.out_features)))))
                        start += c.out_features
            for (n, _), piece in zip(members, pieces):
                n.replace_all_uses_with(piece)
                gm.graph.erase_node(n)
                delattr(m, n.target)
            changed = True
        return changed


def explicit_sharing(gm, m):
    """A child nn.Linear whose weight is another module's parameter (tied) written as ``F.linear`` on that module's
    parameter, the child removed."""
    changed = False
    for n in list(gm.graph.nodes):
        child = getattr(m, n.target, None) if n.op == "call_module" and "." not in n.target else None
        if type(child) is not nn.Linear or child.bias is not None:
            continue
        owner = next((name for name, p in m.named_parameters(remove_duplicate=False)
                      if p is child.weight and not name.startswith(n.target + ".")), None)
        if owner is None:
            continue
        with gm.graph.inserting_before(n):
            weight = gm.graph.get_attr(owner)
            y = gm.graph.call_function(F.linear, (n.args[0], weight))
        n.replace_all_uses_with(y)
        gm.graph.erase_node(n)
        delattr(m, n.target)
        changed = True
    return changed


def renamed(swap: bool):
    """Every user module's own children, parameters and buffers renamed (indices kept): opaque names, or each name
    given to a sibling of its kind (``swap``: a norm named like a projection)."""
    def rewrite(model, inputs):
        graphs = _graphs(model, inputs)
        if graphs is None:
            return None
        new = {}
        for path in graphs:
            m = graphs[path].metamorphic_module
            for kind in ("_modules", "_parameters", "_buffers"):
                names = [k for k in getattr(m, kind) if not k.isdigit()]
                targets = names[1:] + names[:1] if swap else [f"{kind[1]}{i}_" for i in range(len(names))][::-1]
                new[path] = {**new.get(path, {}), **dict(zip(names, targets))}
        for path, gm in graphs.items():
            for n in gm.graph.nodes:
                if n.op in ("call_module", "get_attr"):
                    head, _, rest = n.target.partition(".")
                    n.target = ".".join(filter(None, (new[path].get(head, head), _renamed_tail(path, head, rest, new))))
        for path, gm in graphs.items():
            m = gm.metamorphic_module
            for kind in ("_modules", "_parameters", "_buffers"):
                table = getattr(m, kind)
                items = [(new[path].get(k, k), v) for k, v in table.items()]
                table.clear()
                table.update(items)
        _install(graphs)
        return model if any(k != v for names in new.values() for k, v in names.items()) else None
    return rewrite


def _renamed_tail(path, head, rest, new):
    """A dotted remainder below ``path``.``head`` under the new names."""
    out, prefix = [], ".".join(filter(None, (path, head)))
    for atom in filter(None, rest.split(".")):
        out.append(new.get(prefix, {}).get(atom, atom))
        prefix = f"{prefix}.{atom}"
    return ".".join(out)


REWRITES: dict[str, Callable] = {
    "linear_matmul_t": linear_form("matmul_t"),
    "linear_functional": linear_form("functional"),
    "linear_einsum": linear_form("einsum"),
    "linear_matmul": linear_form("matmul"),
    "manual_norms": manual_norms,
    "split_blocked3": SplitLinears(3, False),
    "split_interleaved2": SplitLinears(2, True),
    "rename_opaque": renamed(False),
    "rename_swapped": renamed(True),
    "add_torch": graph_rewrite(_adds("torch.add")),
    "add_sum_list": graph_rewrite(_adds("sum")),
    "add_stack": graph_rewrite(_adds("stack")),
    "identity_mul1": graph_rewrite(_identities("mul1")),
    "identity_transpose2": graph_rewrite(_identities("transpose2")),
    "identity_reshape": graph_rewrite(_identities("reshape")),
    "identity_between_modules": graph_rewrite(_identities("mul1", at_user_calls=True)),
    "reordered": graph_rewrite(reordered),
    "narrowed": Narrowed(),
    "view_forms": graph_rewrite(_view_forms),
    "fused_blocked": FusedSiblings(False),
    "fused_interleaved": FusedSiblings(True),
    "explicit_sharing": graph_rewrite(explicit_sharing),
}


# ----- comparison ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Case:
    """A model as a user traces it."""
    build: Callable[..., nn.Module]
    example: Callable[[nn.Module], tuple]
    layouts: dict
    axes: dict
    optimizer: object
    free: dict | None = None


@dataclass(frozen=True)
class Mismatch:
    param: str          # the rewritten model's parameter
    source: str         # the original parameter it holds rows of
    gauge: str
    field: str
    original: str
    rewritten: str


def _rewritten_build(case: Case, rewrite: Callable) -> Callable:
    """``case.build`` followed by ``rewrite``, each build checked to compute what it computed before."""
    def build(**config):
        model = case.build(**config)
        state = torch.get_rng_state()
        inputs = case.example(model)
        torch.set_rng_state(state)
        with torch.no_grad():
            expected = model(*inputs)
        out = rewrite(model, inputs)
        if out is None:
            raise _NotApplicable
        with torch.no_grad():
            torch.testing.assert_close(out(*inputs), expected, rtol=1e-5, atol=1e-5)
        return out
    return build


class _NotApplicable(Exception):
    pass


def rules_of(case: Case, build: Callable) -> tuple:
    """The trace of ``build`` and its rules under each gauge."""
    traced = trace(build, case.example, None, case.layouts, case.free, axes=case.axes)
    d = derive_for(traced.graph, case.optimizer)
    return traced, d, {gauge.name: parameterize(d, case.optimizer, gauge) for gauge in GAUGES.values()}


def sources(names: dict[nn.Parameter, str], rewritten: nn.Module) -> dict[str, tuple[str, ...]]:
    """Each rewritten parameter name -> the original parameter names (``names``, by parameter) whose rows it holds."""
    out = {}
    for name, p in rewritten.named_parameters(remove_duplicate=False):
        found = getattr(p, SOURCES, (p,))
        out[name] = tuple(names[s] for s in found)
    return out


def semantics_preserved(case: Case, rewrite: Callable) -> tuple | None:
    """The base build's parameter names and modules by path, and its rewrite (checked by `_rewritten_build`; None:
    the rewrite does not apply)."""
    base = {a: v[0] for a, v in case.axes.items()}
    torch.manual_seed(0)
    original = case.build(**base)
    names = {}
    for name, p in original.named_parameters(remove_duplicate=False):
        names.setdefault(p, name)
    paths = dict(original.named_modules())
    torch.manual_seed(0)
    try:
        rewritten = _rewritten_build(replace(case, build=lambda **_: original), rewrite)(**base)
    except _NotApplicable:
        return None
    return names, paths, rewritten


def _moved(free: dict | None, paths: dict[str, nn.Module], rewritten: nn.Module) -> dict | None:
    """``free``'s module paths in the rewritten model (a module it replaced keeps its path)."""
    if free is None:
        return None
    now = {id(m): path for path, m in rewritten.named_modules()}
    return {now.get(id(paths[path]), path): axes for path, axes in free.items()}


def _in_every_build(case: Case, rewrite: Planned) -> set:
    """What ``rewrite`` can rewrite at the base and at each axis's second value."""
    base = {a: v[0] for a, v in case.axes.items()}
    builds = []
    for config in [base, *({**base, a: v[1]} for a, v in case.axes.items())]:
        model = case.build(**config)
        rewrite.found = set()
        rewrite(model, case.example(model))
        builds.append(rewrite.found)
    return rewrite.chosen(builds)


SCALES = ("multiplier", "init_std", "lr", "eps", "weight_decay")     # what a gauge move changes (`moved_rule`)
STEP = ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2", "status", "plain_step", "memory_class")
MOVED = 1e-9            # a loss change this large (relative, float64) after a parameter's move disproves invariance


def _canonical(rule, optimizer, r) -> dict:
    """``rule``'s scales (and betas) with its multiplier carried by the stored parameter (`moved_rule` by it,
    multiplier 1): one coordinate system whatever the gauge."""
    if not isinstance(rule.multiplier, Mono):
        return {k: getattr(rule, k) for k in (*SCALES, "one_minus_beta1", "one_minus_beta2")}
    return moved_rule(rule, rule.multiplier, optimizer, r) | {"multiplier": ONE}


def _split(gauge, rule) -> Mono | None:
    """The multiplier ``gauge`` gives a parameter of ``rule``'s scale (its init std in multiplier-free coordinates).
    It catches a multiplier off a scale-independent gauge's (multiplier-free); the unit gauge's follows the scale, which
    the multiplier-free coordinates check."""
    if not isinstance(rule.multiplier, Mono):
        return None
    scale = rule.init_std + rule.multiplier if isinstance(rule.init_std, Mono) else None
    return gauge.multiplier(SimpleNamespace(sigma=scale))


def _gradient_free(derivation, model: nn.Module, inputs: tuple, traced) -> set[str]:
    """The parameters (engine names) the loss is exactly invariant to under every change by the engine's analysis
    (`onset.invariant_params` every), none of which an executed float64 move of the parameter disproves (the loss of
    ``model`` on ``inputs`` changes)."""
    claimed = invariant_params(derivation.graph, finite=True, every=True)
    model = copy.deepcopy(model).double()
    inputs = tuple(x.double() if x.is_floating_point() else x for x in inputs)

    def loss():
        out = model(*inputs)
        return sum(o.square().mean() for o in (out if isinstance(out, (tuple, list)) else (out,))
                   if torch.is_tensor(o) and o.is_floating_point())

    found = set()
    with torch.no_grad():
        before = float(loss())
        moved = copy.deepcopy(model)
        for p in moved.parameters():
            p.add_(torch.randn_like(p) * (1 + float(p.abs().max())))
        reading = moved(*inputs)
        changed = sum(o.square().mean() for o in (reading if isinstance(reading, (tuple, list)) else (reading,))
                      if torch.is_tensor(o) and o.is_floating_point())
        assert abs(float(changed) - before) > MOVED * abs(before) > 0, "the loss reads no parameter: nothing disproves"
        for name, p in model.named_parameters():
            if traced.engine_name(name) in claimed:
                kept = p.clone()
                p.add_(torch.randn_like(p) * (1 + float(p.abs().max())))
                if abs(float(loss()) - before) <= MOVED * abs(before):
                    found.add(traced.engine_name(name))
                p.copy_(kept)
    return found


@dataclass(frozen=True)
class Comparison:
    """The rules' ``mismatches`` across a rewrite. ``tied``: coarse parameters whose fine images' rules differ (one
    rule serves their slices: its eps is the smallest trained image's, `parts.row_block_steps`, each image's own eps
    its gradient's, and an image the loss is exactly invariant to is compared at init only). ``moved``: (fine
    parameter, its shift) of an exact rescaling of the loss (`rescaling.Rescalings.exact`)."""
    mismatches: tuple[Mismatch, ...]
    tied: tuple[str, ...] = ()
    moved: tuple[tuple[str, Mono], ...] = ()


def _prepared(case: Case, name: str):
    """The ``name`` rewrite, planned over ``case``'s builds."""
    rewrite = copy.deepcopy(REWRITES[name])
    if isinstance(rewrite, Planned):
        rewrite.only = _in_every_build(case, rewrite)
    return rewrite


def unchecked(case: Case, name: str):
    """The trace of ``case``'s ``name`` rewrite without the graph check (to read where a refused one goes wrong)."""
    return trace(_rewritten_build(case, _prepared(case, name)), case.example, None, case.layouts, case.free,
                 axes=case.axes, check=False)


def compare(case: Case, name: str, reference=None, perturb: Callable | None = None) -> Comparison | None:
    """``case``'s rules against its ``name`` rewrite's (both ``perturb``ed: a negative control), parameter by parameter
    through `sources` (None: the rewrite does not apply). In each gauge both sides are read in multiplier-free
    coordinates (`_canonical`), the coarser side's mapped onto the finer side's parameters and moved by their init
    shifts where those are an exact rescaling (`rescaling.moved_rule`); each rendered split must be the gauge's.
    Roles compare between one-to-one parameters."""
    rewrite = _prepared(case, name)
    pair = semantics_preserved(case, rewrite)
    if pair is None:
        return None
    names, paths, rewritten = pair
    free = _moved(case.free, paths, rewritten)
    if free is not None and not set(free) <= {path for path, _ in rewritten.named_modules()}:
        return None     # the rewrite removed a module the user declared free
    traced, derivation, rules = reference or rules_of(case, case.build)
    built = _rewritten_build(case, rewrite)
    try:
        new_traced, new_derivation, new_rules = rules_of(replace(case, free=free), built)
    except _NotApplicable:
        return None
    if perturb is not None:
        rules, new_rules = perturb(rules, new_rules)
    every = [(new_traced.engine_name(new), traced.engine_name(old))
             for new, origin in sources(names, rewritten).items() for old in origin]
    plain = MultiplierFree().name
    mismatches = []
    for gauge, table in new_rules.items():
        mismatches += [Mismatch(new, old, gauge, "presence", "a rule" if old in rules[gauge] else "none",
                                "a rule" if new in table else "none")
                       for new, old in every if (new in table) != (old in rules[gauge])]
        mismatches += [Mismatch("", old, gauge, "presence", "a rule", "no parameter")
                       for old in set(rules[gauge]) - {o for _, o in every}]
    edges = [(new, old) for new, old in every if new in new_rules[plain] and old in rules[plain]]
    olds = {new: {o for n, o in edges if n == new} for new, _ in edges}
    fine_is_new = all(len(found) == 1 for found in olds.values())
    pairs = edges if fine_is_new else [(old, new) for new, old in edges]     # (fine, coarse)
    if not fine_is_new and len(dict(pairs)) < len(pairs):
        raise ValueError(f"{name}: parameters both split and fused across the rewrite")
    fine, coarse = (new_rules, rules) if fine_is_new else (rules, new_rules)
    fine_d, coarse_d = (new_derivation, derivation) if fine_is_new else (derivation, new_derivation)
    base = {a: v[0] for a, v in case.axes.items()}
    torch.manual_seed(0)
    model = built(**base) if fine_is_new else case.build(**base)
    no_gradient = _gradient_free(fine_d, model, case.example(model), new_traced if fine_is_new else traced)
    sized = eps_sized_for(fine_d, case.optimizer)
    images = {c: {f for f, c2 in pairs if c2 == c} for _, c in pairs}
    tied = {c for c, found in images.items()
            if len({tuple(str(getattr(fine[plain][f], k)) for k in COMPARED if k != "eps") for f in found}) > 1}
    canon = {gauge: ({f: _canonical(fine[gauge][f], case.optimizer, fine_d.params[f]) for f, _ in pairs},
                     {c: _canonical(coarse[gauge][c], case.optimizer, coarse_d.params[c]) for _, c in pairs})
             for gauge in new_rules}
    ours_plain, theirs_plain = canon[plain]
    shifts = {f: m for f, c in pairs if isinstance(ours_plain[f]["init_std"], Mono)
              and isinstance(theirs_plain[c]["init_std"], Mono)
              and (m := ours_plain[f]["init_std"] - theirs_plain[c]["init_std"]) != ONE}
    rescalings = Rescalings.of(fine_d.graph)
    exact = bool(shifts) and rescalings.exact(shifts) and not rescalings.rests_on(shifts)
    moves = shifts if exact else {}

    def report(f, c, gauge, field, expected, found):
        new, old = (f, c) if fine_is_new else (c, f)
        a, b = (expected, found) if fine_is_new else (found, expected)
        mismatches.append(Mismatch(new, old, gauge, field, str(a), str(b)))

    for gauge in new_rules:
        ours, theirs = canon[gauge]
        for f, c in pairs:
            rule = fine[gauge][f]
            expected = (moved_rule(SimpleNamespace(**theirs[c]),
                                   moves[f], case.optimizer, fine_d.params[f]) if f in moves else dict(theirs[c]))
            gradient_free = c in tied and f in no_gradient      # no step moves it: its init alone is compared
            for k in SCALES:
                if not (k == "eps" and c in tied) and not (gradient_free and k in STEP) \
                        and str(expected[k]) != str(ours[f][k]):
                    report(f, c, gauge, k, expected[k], ours[f][k])
            for side in (rule, coarse[gauge][c]):       # each rendered split is the gauge's, on both sides
                if str(side.multiplier) != str(_split(GAUGES[gauge], side)):
                    report(f, c, gauge, "split", _split(GAUGES[gauge], side), side.multiplier)
            for k in COMPARED:
                if k not in SCALES and not (gradient_free and k in STEP) \
                        and str(getattr(coarse[gauge][c], k)) != str(getattr(rule, k)):
                    report(f, c, gauge, k, getattr(coarse[gauge][c], k), getattr(rule, k))
            if len(images[c]) == 1 and coarse[gauge][c].role.role_key != rule.role.role_key:
                report(f, c, gauge, "role", coarse[gauge][c].role.role_key, rule.role.role_key)
        for c in tied:          # one eps serves the slices: the smallest trained image's, in the fused coordinates
            trained = [f for f in images[c] if f not in no_gradient]
            for f in trained:   # each image's own eps first: the optimizer's for its own gradient
                law = case.optimizer.eps(sized.params[f], ONE)
                if str(law) != str(ours[f]["eps"]):
                    report(f, c, gauge, "eps law", law, ours[f]["eps"])
            eps = [moved_rule(SimpleNamespace(**ours[f]), -moves.get(f, ONE), case.optimizer,
                              fine_d.params[f])["eps"] for f in trained]
            smallest = next((e for e in eps if all(isinstance(o, Mono) and e.le(o) for o in eps)), None)
            if str(smallest) != str(theirs[c]["eps"]):
                report(next(iter(sorted(images[c]))), c, gauge, "fused eps", smallest, theirs[c]["eps"])
    return Comparison(tuple(mismatches), tuple(sorted(tied)), tuple(sorted(moves.items(), key=lambda kv: kv[0])))
