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

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.fx.graph_module import _forward_from_src
from torch.fx.passes.shape_prop import ShapeProp

from tensor_engine import MultiplierFree, UnitInit, derive_for, parameterize, trace
from tensor_engine.frontend import _leaf_functions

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


def _replace(model: nn.Module, matches: Callable[[nn.Module], bool], make: Callable[[nn.Module], nn.Module]):
    """``model`` with every module ``matches`` accepts replaced by ``make(module)`` (None: none matched)."""
    found = [(path, m) for path, m in model.named_modules(remove_duplicate=False) if path and matches(m)]
    made = {}
    for path, m in found:
        parent, _, name = path.rpartition(".")
        made.setdefault(id(m), make(m))
        setattr(model.get_submodule(parent), name, made[id(m)])
    return model if found else None


def linear_form(form: str):
    return lambda model, inputs: _replace(model, lambda m: type(m) is nn.Linear, lambda m: _Linear(m, form))


def manual_norms(model, inputs):
    plain = lambda m: (type(m) is nn.LayerNorm and len(m.normalized_shape) == 1 or  # noqa: E731
                       type(m) is nn.RMSNorm and len(m.normalized_shape) == 1)
    return _replace(model, plain, lambda m: _LayerNorm(m) if isinstance(m, nn.LayerNorm) else _RMSNorm(m))


def split_linears(k: int, interleaved: bool):
    return lambda model, inputs: _replace(model, lambda m: type(m) is nn.Linear and m.out_features % k == 0,
                                          lambda m: _SplitLinear(m, k, interleaved))


# ----- graph rewrites --------------------------------------------------------------------------------------------

def _user(m: nn.Module) -> bool:
    return not type(m).__module__.startswith("torch.")


class _ChildrenAsCalls(fx.Tracer):
    """Traces one module's own forward: every submodule stays a call."""

    def __init__(self):
        super().__init__(autowrap_functions=tuple(_leaf_functions()))

    def is_leaf_module(self, m, path):
        return True


def _graphs(model: nn.Module, inputs: tuple) -> dict[str, fx.GraphModule] | None:
    """Each user module's own forward graph, its nodes annotated with ``tensor_meta`` from running ``inputs`` (None:
    a user module's forward does not trace this way)."""
    graphs = {}
    for path, m in model.named_modules():
        if not _user(m) or isinstance(m, (nn.ModuleList, nn.ModuleDict)):
            continue
        try:
            graphs[path] = fx.GraphModule(m, _ChildrenAsCalls().trace(m))
            object.__setattr__(graphs[path], "metamorphic_module", m)
        except Exception:   # noqa: BLE001  (a forward plain fx cannot trace: this rewrite does not apply)
            return None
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


def _identities(form: str):
    def wrap(graph, x):
        if form == "mul1":
            return graph.call_function(operator.mul, (x, 1))
        if form == "transpose2":
            return graph.call_method("transpose", (graph.call_method("transpose", (x, -1, -2)), -1, -2))
        return graph.call_method("flatten", (graph.call_method("unflatten", (x, -1, (2, -1))), -2))

    def edit(gm, m):
        found = [n for n in gm.graph.nodes if n.op in ("call_module", "placeholder") and _tensor(n)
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
    """Another topological order: always the latest-written ready node first (independent branches swap)."""
    nodes = list(gm.graph.nodes)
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


def narrowed(gm, m):
    """Tensor slices and equal-size splits written as ``torch.narrow``."""
    changed = False
    for n in list(gm.graph.nodes):
        if n.op == "call_method" and n.target == "split" and _tensor(n.args[0]) and isinstance(n.args[1], int):
            dim = n.kwargs.get("dim", n.args[2] if len(n.args) > 2 else 0)
            size, x = n.args[1], n.args[0]
            if not all(u.op == "call_function" and u.target is operator.getitem for u in n.users):
                continue
            for u in list(n.users):
                with gm.graph.inserting_before(u):
                    piece = gm.graph.call_function(torch.narrow, (x, dim, u.args[1] * size, size))
                u.replace_all_uses_with(piece)
                gm.graph.erase_node(u)
            gm.graph.erase_node(n)
            changed = True
        elif n.op == "call_function" and n.target is operator.getitem and _tensor(n.args[0]):
            index = n.args[1] if isinstance(n.args[1], tuple) else (n.args[1],)
            rank = len(n.args[0].meta["tensor_meta"].shape)
            if not (index and index[0] is Ellipsis and len(index) == 2 or all(isinstance(i, slice) for i in index)):
                continue
            dims = range(rank - 1, rank) if index[0] is Ellipsis else range(len(index))
            items = index[1:] if index[0] is Ellipsis else index
            if not all(isinstance(i, slice) and i.step in (None, 1) and all(isinstance(e, (int, type(None)))
                                                                            for e in (i.start, i.stop)) for i in items):
                continue
            x = n.args[0]
            with gm.graph.inserting_before(n):
                for dim, item in zip(dims, items):
                    extent = n.args[0].meta["tensor_meta"].shape[dim]
                    start, stop, _ = item.indices(extent)
                    if (start, stop) != (0, extent):
                        x = gm.graph.call_function(torch.narrow, (x, dim, start, stop - start))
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


class FusedSiblings:
    """Sibling nn.Linear children of one module applied to one input (same fan-in and bias) as one linear whose output
    is sliced back: blocked, or (equal sizes) interleaved row by row. A group fuses in every build or in none
    (``only``: the groups `compare` found fusable in each build; None: every fusable group)."""

    def __init__(self, interleaved: bool):
        self.interleaved, self.only, self.found = interleaved, None, set()

    def __call__(self, model, inputs):
        self.found = set()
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
            self.found.add((type(m).__qualname__, target))
            if self.only is not None and (type(m).__qualname__, target) not in self.only:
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
    root_names = {}
    changed = False
    for n in list(gm.graph.nodes):
        child = getattr(m, n.target, None) if n.op == "call_module" and "." not in n.target else None
        if type(child) is not nn.Linear or child.bias is not None:
            continue
        owner = next((name for name, p in m.named_parameters(remove_duplicate=False)
                      if p is child.weight and not name.startswith(n.target + ".")), None)
        if owner is None:
            continue
        root_names[n.target] = owner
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
    "split_blocked3": split_linears(3, False),
    "split_interleaved2": split_linears(2, True),
    "rename_opaque": renamed(False),
    "rename_swapped": renamed(True),
    "add_torch": graph_rewrite(_adds("torch.add")),
    "add_sum_list": graph_rewrite(_adds("sum")),
    "add_stack": graph_rewrite(_adds("stack")),
    "identity_mul1": graph_rewrite(_identities("mul1")),
    "identity_transpose2": graph_rewrite(_identities("transpose2")),
    "identity_reshape": graph_rewrite(_identities("reshape")),
    "reordered": graph_rewrite(reordered),
    "narrowed": graph_rewrite(narrowed),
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
    sources: tuple      # the original parameters it holds rows of
    gauge: str
    field: str
    original: str
    rewritten: str


def _rewritten_build(case: Case, rewrite: Callable) -> Callable:
    def build(**config):
        model = case.build(**config)
        state = torch.get_rng_state()
        inputs = case.example(model)
        torch.set_rng_state(state)
        out = rewrite(model, inputs)
        if out is None:
            raise _NotApplicable
        return out
    return build


class _NotApplicable(Exception):
    pass


def rules_of(case: Case, build: Callable) -> tuple:
    """The trace of ``build`` and its rules under each gauge."""
    traced = trace(build, case.example, None, case.layouts, case.free, axes=case.axes)
    d = derive_for(traced.graph, case.optimizer)
    return traced, d, {gauge.name: parameterize(d, case.optimizer, gauge) for gauge in (MultiplierFree(), UnitInit())}


def sources(names: dict[nn.Parameter, str], rewritten: nn.Module) -> dict[str, tuple[str, ...]]:
    """Each rewritten parameter name -> the original parameter names (``names``, by parameter) whose rows it holds."""
    out = {}
    for name, p in rewritten.named_parameters(remove_duplicate=False):
        found = getattr(p, SOURCES, (p,))
        out[name] = tuple(names[s] for s in found)
    return out


def semantics_preserved(case: Case, rewrite: Callable) -> tuple | None:
    """(the base build's parameter names, its modules by path, its rewrite) after checking both compute the same outputs (None: the
    rewrite does not apply)."""
    base = {a: v[0] for a, v in case.axes.items()}
    torch.manual_seed(0)
    original = case.build(**base)
    inputs = case.example(original)
    with torch.no_grad():
        expected = original(*inputs)
    names = {}
    for name, p in original.named_parameters(remove_duplicate=False):
        names.setdefault(p, name)
    paths = {path: m for path, m in original.named_modules()}
    rewritten = rewrite(original, inputs)
    if rewritten is None:
        return None
    with torch.no_grad():
        got = rewritten(*inputs)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
    return names, paths, rewritten


def _moved(free: dict | None, paths: dict[str, nn.Module], rewritten: nn.Module) -> dict | None:
    """``free``'s module paths in the rewritten model (a module it replaced keeps its path)."""
    if free is None:
        return None
    now = {id(m): path for path, m in rewritten.named_modules()}
    return {now.get(id(paths[path]), path): axes for path, axes in free.items()}


def _fusable_in_every_build(case: Case, rewrite: FusedSiblings) -> set:
    """The groups ``rewrite`` can fuse at the base and at each axis's second value."""
    base = {a: v[0] for a, v in case.axes.items()}
    found = None
    for config in [base, *({**base, a: v[1]} for a, v in case.axes.items())]:
        model = case.build(**config)
        rewrite(model, case.example(model))
        found = rewrite.found if found is None else found & rewrite.found
    return found


def compare(case: Case, name: str, reference=None) -> list[Mismatch] | None:
    """The rule mismatches between ``case`` and its ``name`` rewrite (None: the rewrite does not apply). A rewritten
    parameter holding rows of several originals is compared with each of them; a fused parameter whose sources'
    rules differ cannot match them all and is reported against each."""
    rewrite = copy.copy(REWRITES[name])
    if isinstance(rewrite, FusedSiblings):
        rewrite.only = _fusable_in_every_build(case, rewrite)
    pair = semantics_preserved(case, rewrite)
    if pair is None:
        return None
    names, paths, rewritten = pair
    traced, _, rules = reference or rules_of(case, case.build)
    try:
        new_traced, _, new_rules = rules_of(replace(case, free=_moved(case.free, paths, rewritten)),
                                            _rewritten_build(case, rewrite))
    except _NotApplicable:
        return None
    mismatches = []
    for new_name, origin in sources(names, rewritten).items():
        engine_new = new_traced.engine_name(new_name)
        for gauge, table in new_rules.items():
            if engine_new not in table:
                continue
            for source in origin:
                old = rules[gauge].get(traced.engine_name(source))
                if old is None:
                    mismatches.append(Mismatch(engine_new, origin, gauge, "presence", "absent", "present"))
                    continue
                for field in COMPARED + ("role",):
                    a, b = getattr(old, field), getattr(table[engine_new], field)
                    if field == "role":
                        a, b = getattr(a, "role_key", a), getattr(b, "role_key", b)
                    if str(a) != str(b):
                        mismatches.append(Mismatch(engine_new, origin, gauge, field, str(a), str(b)))
    return mismatches
