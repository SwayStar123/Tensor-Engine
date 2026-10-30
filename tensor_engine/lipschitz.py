"""Lipschitz certificates: per-primitive bounds composed over a model's executed (unrolled) graph.

A tensor is measured per slot (one example at one position; a (query, key) pair for a pairwise tensor) over its
feature coordinates (the executed axes `feature_axes` finds), then maximised over the slots, in one of ``NORMS``:

* "rms": the RMS of the slot's features (activations);
* "max": the largest absolute entry (scores, which softmax reads entrywise);
* "l1": the l1 norm of the slot's features (one-hot inputs, read by a lookup);
* "keys_l1": the l1 norm over the key positions of each (query, feature) entry (attention probabilities).

A masked score (-inf at every point, `keymask`) is absent from every norm. `convert` gives the exact factor between
them. Each primitive's rule (`Primitive.lipschitz`) returns an `OpBound`:
the norms it reads its inputs in, its output's norm and magnitude bound, and constants L_i (and L_W for its
parameter) with ||f(x) - f(x')|| <= sum_i L_i ||x_i - x'_i|| + L_W ||W - W'|| for inputs in the balls of their
magnitude bounds. A parameter is measured as the op uses it (multiplier x stored, after any parameter map) in the norm
its primitive names (`Primitive.weight_norm`). `certify` composes the rules over the graph by
`claims.LIPSCHITZ_COMPOSITION` (sequential composition multiplies, parallel branches add), giving each loss input's
magnitude and its Lipschitz constant in every graph input and every parameter. Constants are `Bound`s: nonnegative
expressions monotone in the weight-norm symbols and dense inputs' magnitudes, so evaluating them at upper bounds
of the norms (a projected weight's radius, `projected_norms`) is again a certificate. A rule with no finite bound
returns `unbounded(reason)`, which propagates with its reason. Bounds are for exact real arithmetic, not rounding, and
for the model's mode (in training, dropout's 1/(1 - p)). A normalisation's global constant is 1/sqrt(eps), attained
near a zero input; a premise symbol per normaliser, a floor on its input RMS (`normaliser`, `measured_floors`),
replaces it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Mapping

from .claims import LIPSCHITZ_COMPOSITION

NORMS = ("rms", "max", "l1", "keys_l1")


# ----- bounds: nonnegative expressions, monotone in their symbols -----------------------------------------------------

@dataclass(frozen=True, eq=False)
class Bound:
    """A node: "const" (``value``), "symbol" (``name``), "sum" / "product" / "min" / "max" of ``args``, or "unbounded"
    (``reasons``). Build with `const`, `symbol`, `unbounded`, ``+``, ``*``, `least` and `largest`; they simplify, so a bound is
    either one unbounded node or has none inside."""
    kind: str
    value: float = 0.0
    name: str = ""
    args: tuple = ()
    reasons: frozenset = frozenset()

    def __add__(self, other):
        return total(self, other)

    __radd__ = __add__

    def __mul__(self, other):
        return product(self, other)

    __rmul__ = __mul__

    @property
    def bounded(self) -> bool:
        return self.kind != "unbounded"

    def symbols(self) -> set[str]:
        return {node.name for node in _postorder(self) if node.kind == "symbol"}

    def evaluate(self, values: Mapping[str, float]) -> float:
        """The bound at these symbol values (inf if unbounded)."""
        out: dict[int, float] = {}
        for node in _postorder(self):
            args = [out[id(a)] for a in node.args]
            out[id(node)] = {"const": lambda: node.value, "symbol": lambda: float(values[node.name]),
                             "sum": lambda: math.fsum(args), "product": lambda: 0.0 if 0.0 in args else math.prod(args),
                             "min": lambda: min(args), "max": lambda: max(args), "unbounded": lambda: math.inf}[node.kind]()
        return out[id(self)]

    def __repr__(self) -> str:
        if self.kind == "const":
            return f"{self.value:g}"
        if self.kind == "symbol":
            return self.name
        if self.kind == "unbounded":
            return f"unbounded({'; '.join(sorted(self.reasons))})"
        nodes = _postorder(self)
        if len(nodes) < 40:
            return f"{self.kind}({', '.join(map(repr, self.args))})"
        return f"<{self.kind} bound in {sum(n.kind == 'symbol' for n in nodes)} symbols>"


def _postorder(root: Bound) -> list[Bound]:
    """The DAG's distinct nodes, children first (iterative: an unrolled network's bounds are deep)."""
    seen, order, stack = set(), [], [(root, False)]
    while stack:
        node, done = stack.pop()
        if done:
            order.append(node)
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.append((node, True))
        stack.extend((a, False) for a in node.args)
    return order


def _bound(x) -> Bound:
    return x if isinstance(x, Bound) else const(x)


def const(value: float) -> Bound:
    if not value >= 0:
        raise ValueError(f"a bound is nonnegative, got {value}")
    return Bound("unbounded", reasons=frozenset({"infinite constant"})) if math.isinf(value) else \
        Bound("const", value=float(value))


def symbol(name: str) -> Bound:
    return Bound("symbol", name=name)


def unbounded(reason: str) -> Bound:
    return Bound("unbounded", reasons=frozenset({reason}))


ZERO, ONE = const(0.0), const(1.0)


def total(*xs) -> Bound:
    xs = [_bound(x) for x in xs]
    infinite = [x for x in xs if not x.bounded]
    if infinite:
        return Bound("unbounded", reasons=frozenset().union(*(x.reasons for x in infinite)))
    c = math.fsum(x.value for x in xs if x.kind == "const")
    rest = [x for x in xs if x.kind != "const"]
    if c:
        rest.append(const(c))
    return ZERO if not rest else rest[0] if len(rest) == 1 else Bound("sum", args=tuple(rest))


def product(*xs) -> Bound:
    xs = [_bound(x) for x in xs]
    if any(x.kind == "const" and x.value == 0 for x in xs):
        return ZERO                               # the output does not depend on the factor that is unbounded
    infinite = [x for x in xs if not x.bounded]
    if infinite:
        return Bound("unbounded", reasons=frozenset().union(*(x.reasons for x in infinite)))
    c = math.prod(x.value for x in xs if x.kind == "const")
    rest = [x for x in xs if x.kind != "const"]
    if c != 1:
        rest.append(const(c))
    return ONE if not rest else rest[0] if len(rest) == 1 else Bound("product", args=tuple(rest))


def least(*xs) -> Bound:
    """The minimum of bounds that each hold: an unbounded one drops out."""
    xs = [_bound(x) for x in xs]
    finite = [x for x in xs if x.bounded]
    if not finite:
        return Bound("unbounded", reasons=frozenset().union(*(x.reasons for x in xs)))
    consts = [x.value for x in finite if x.kind == "const"]
    rest = [x for x in finite if x.kind != "const"] + ([const(min(consts))] if consts else [])
    return rest[0] if len(rest) == 1 else Bound("min", args=tuple(rest))


def largest(*xs) -> Bound:
    xs = [_bound(x) for x in xs]
    infinite = [x for x in xs if not x.bounded]
    if infinite:
        return Bound("unbounded", reasons=frozenset().union(*(x.reasons for x in infinite)))
    consts = [x.value for x in xs if x.kind == "const"]
    rest = [x for x in xs if x.kind != "const"] + ([const(max(consts))] if consts else [])
    return rest[0] if len(rest) == 1 else Bound("max", args=tuple(rest))


# ----- norms ------------------------------------------------------------------------------------------------------

def convert(source: str, target: str, numel: int, keys: int | None = None) -> float:
    """c with ||x||_target <= c ||x||_source, for ``numel`` features per slot and ``keys`` key positions."""
    if source == target:
        return 1.0
    direct = {("rms", "max"): math.sqrt(numel), ("max", "rms"): 1.0, ("l1", "rms"): 1 / math.sqrt(numel),
              ("rms", "l1"): float(numel), ("l1", "max"): 1.0, ("max", "l1"): float(numel), ("keys_l1", "max"): 1.0,
              ("keys_l1", "rms"): 1.0, ("keys_l1", "l1"): float(numel)}
    if (source, target) in direct:
        return direct[source, target]
    if target == "keys_l1":
        if keys is None:
            raise ValueError("converting to keys_l1 needs the key count")
        return convert(source, "max", numel) * keys
    raise ValueError(f"unknown norms {source!r} -> {target!r}")


def layout_of(tensor) -> tuple | None:
    """A tensor's physical layout: its own, or, for a producer recording none that handles layouts
    (`Primitive.lipschitz_layouts`) and keeps the number of feature dims, its first input's; None for the default one
    (batch, positions, *features)."""
    from .primitives import of
    while ((layout := tensor.physical_layout) is None and tensor.producer is not None and tensor.producer.inputs
           and of(tensor.producer).lipschitz_layouts(tensor.producer)
           and len(tensor.producer.inputs[0].dims) == len(tensor.dims)):
        tensor = tensor.producer.inputs[0]
    return layout


def feature_axes(tensor) -> tuple[int, ...]:
    """The executed axes of a tensor's features, counted from the end: where its layout (`layout_of`) places its
    dims, the trailing ones by default."""
    from .graph import Dim
    layout = layout_of(tensor)
    if layout is None:
        return trailing(tensor)
    axes = tuple(i - len(layout) for i, d in enumerate(layout) if isinstance(d, Dim))
    if len(axes) != len(tensor.dims):
        raise ValueError(f"{tensor.name}: layout {layout} does not place its {len(tensor.dims)} feature dims")
    return axes


def trailing(tensor) -> tuple[int, ...]:
    """The last len(dims) axes, counted from the end (where the executor's feature maps read features)."""
    return tuple(range(-len(tensor.dims), 0))


def features_last(x, tensor):
    """``x``, an executed ``tensor``, with its feature axes moved to the end (where `measure` reads them)."""
    axes = feature_axes(tensor)
    return x.movedim(tuple(x.dim() + a for a in axes), tuple(range(x.dim() - len(axes), x.dim())))


def measure(x, norm: str, n_features: int, key_axis: int | None = None) -> float:
    """``x`` (torch, (slots..., *features) with ``n_features`` trailing feature axes) in ``norm``; ``key_axis``: the
    key-position axis "keys_l1" sums over. A masked entry (-inf, `keymask`) is absent."""
    x = x.masked_fill(x.isneginf(), 0.0)
    flat = x.double().flatten(x.dim() - n_features) if n_features else x.double().unsqueeze(-1)
    if norm == "rms":
        return flat.pow(2).mean(-1).sqrt().max().item()
    if norm == "max":
        return flat.abs().max().item()
    if norm == "l1":
        return flat.abs().sum(-1).max().item()
    if norm == "keys_l1":
        return x.double().abs().sum(key_axis).max().item()
    raise ValueError(f"unknown norm {norm!r}")


# ----- per-op bounds and their composition -------------------------------------------------------------------------

@dataclass(frozen=True)
class Measured:
    """A tensor's state in the certificate: its ``norm``, magnitude bound ``size`` (and ``also``: bounds in other
    norms), features per slot ``numel``, key count ``keys`` (pairwise tensors), and its Lipschitz constant in every
    perturbation source it depends on."""
    norm: str
    size: Bound
    numel: int
    keys: int | None = None
    sources: Mapping[str, Bound] = field(default_factory=dict)
    also: Mapping[str, Bound] = field(default_factory=dict)

    def size_in(self, norm: str) -> Bound:
        """The tightest magnitude bound in ``norm`` the tensor's bounds give."""
        return least(*(size * convert(own, norm, self.numel, self.keys)
                       for own, size in ((self.norm, self.size), *self.also.items())))

    def l2(self) -> Bound:
        """A bound on a slot's l2 norm: sqrt(numel) times its RMS, at most its l1 norm."""
        return least(math.sqrt(self.numel) * self.size_in("rms"), self.size_in("l1"))


@dataclass(frozen=True)
class OpBound:
    """A rule's result: ``reads`` (the norm of each input its constants are in), ``inputs`` (L_i), ``weight`` (L_W, None
    without a parameter), ``norm`` / ``size`` (the output's norm and magnitude bound), ``also`` (magnitude bounds in
    other norms) and ``keys`` (a pairwise output's key count)."""
    reads: tuple[str, ...]
    inputs: tuple[Bound, ...]
    size: Bound
    norm: str = "rms"
    weight: Bound | None = None
    keys: int | None = None
    also: Mapping[str, Bound] = field(default_factory=dict)


def scaled(x: Measured, k=1.0) -> OpBound:
    """The bound of a map scaling each entry of ``x`` by at most ``k`` (|f(x) - f(x')| <= k |x - x'| entrywise, f(0) =
    0): every norm, x's own included, scales by k."""
    return OpBound((x.norm,), (_bound(k),), k * x.size, x.norm, keys=x.keys,
                   also={n: k * b for n, b in x.also.items()})


def no_rule(op, reason: str) -> OpBound:
    """The bound of a variant without a finite rule: every constant unbounded, with the reason."""
    infinite = unbounded(f"{op.kind} {op.output.name}: {reason}")
    return OpBound(("rms",) * len(op.inputs), (infinite,) * len(op.inputs), infinite,
                   weight=None if op.param is None else infinite)


def op_bound(op, xs: list, weight, ctx) -> OpBound:
    """The op's rule (`Primitive.lipschitz`), or no bound where one of its tensors has its features off the trailing
    axes and the rule does not handle layouts (`Primitive.lipschitz_layouts`)."""
    from .primitives import of
    if of(op).lipschitz_layouts(op) or all(feature_axes(t) == trailing(t) for t in (*op.inputs, op.output)):
        return of(op).lipschitz(op, xs, weight, ctx)
    return no_rule(op, "no bound derived: its rule reads features on the trailing axes")


FLOOR = "1/rms|"     # a premise symbol's prefix: the reciprocal of a lower bound on a normaliser's input RMS


def normaliser(op, eps: float) -> Bound:
    """The RMS -> RMS Lipschitz constant of x -> x / sqrt(ms(x) + eps) over a normalised group: 1 / sqrt(eps), attained
    near 0, or r (1 + eps r^2) between inputs of RMS at least 1/r, with r the premise symbol ``1/rms|<op output>``.
    The premise: write f(x) = h(|x|) x / |x|, h(s) = s / sqrt(s^2 / n + eps); for |x| <= |y|, |f(x) - f(y)| <=
    h(|x|) |x/|x| - y/|y|| + |h(|y|) - h(|x|)| <= (h(|x|) / |x| + sup h') |x - y|, both terms at most the two factors
    of r (1 + eps r^2) (as l2 norms of the group, or with sum in place of mean)."""
    r = symbol(FLOOR + op.output.name)
    floor = r * (1 + eps * r * r) if eps > 0 else r
    return least(const(1 / math.sqrt(eps)) if eps > 0 else unbounded(f"{op.kind} {op.output.name}: eps = 0: x / |x| "
                                                                     "is not Lipschitz at 0"), floor)


def weight_symbol(key: str, op) -> str:
    """The symbol of a parameter as one op uses it (a tied parameter's uses may measure it in different norms)."""
    return f"{key}|{op.output.name}"


@dataclass(frozen=True)
class Certificate:
    """``outputs``: each loss input (by tensor name) in "rms"; ``tensors``: every tensor's state (a block tensor's at
    the last layer); ``weights``: symbol -> (parameter key, op, layer) of every parameter use, for `weight_norms`."""
    outputs: Mapping[str, Measured]
    tensors: Mapping[str, Measured]
    weights: Mapping[str, tuple]

    @property
    def premises(self) -> dict[str, str]:
        """Every premise symbol the outputs' bounds read (`normaliser`), with what it states."""
        names = {s for m in self.outputs.values() for b in (m.size, *m.sources.values()) for s in b.symbols()
                 if s.startswith(FLOOR)}
        return {s: f"every group {s[len(FLOOR):]} normalises has RMS at least 1/{s} at both points compared"
                for s in sorted(names)}

    def explain(self, bound: Bound, values: Mapping[str, float]) -> list[str]:
        """Why ``bound`` is infinite at ``values``: its reasons if it is unbounded, else the premises left at inf."""
        if not bound.bounded:
            return sorted(bound.reasons)
        if bound.evaluate(values) < math.inf:
            return []
        return [f"premise {s} not stated: {self.premises[s]}" for s in sorted(bound.symbols())
                if s.startswith(FLOOR) and values[s] == math.inf]

    def input_lipschitz(self, output: str) -> dict[str, Bound]:
        return {k[len("input:"):]: v for k, v in self.outputs[output].sources.items() if k.startswith("input:")}

    def weight_lipschitz(self, output: str) -> dict[str, Bound]:
        return {k: v for k, v in self.outputs[output].sources.items() if not k.startswith("input:")}


def certify(model, seq_len: int, inputs: Mapping[str, float] | None = None) -> Certificate:
    """The certificate of a `torch_model.GraphModel` at its shape, for ``seq_len`` positions. ``inputs``: magnitude
    bounds of dense graph inputs (in "rms"); a dense input not given is the symbol ``|name|``. One-hot and
    position-index inputs have l1 norm 1."""
    ctx = replace(model.ctx, seq_len=seq_len)
    given = dict(inputs or {})
    states, weights = {}, {}
    for t in model.graph.tensors.values():
        if t.producer is not None:
            continue
        if t.encoding == "dense":
            norm, size = "rms", const(given[t.name]) if t.name in given else symbol(f"|{t.name}|")
        elif t.encoding in ("one_hot", "position_index"):
            norm, size = "l1", ONE
        else:
            raise ValueError(f"input {t.name}: no magnitude bound for encoding {t.encoding!r}")
        states[t] = Measured(norm, size, ctx.numel(t.dims), sources={f"input:{t.name}": ONE})

    def run(op, layer):
        operands = [states[t] for t in op.inputs]
        weight = None
        if op.param is not None:
            name = weight_symbol(model._key(op, layer), op)
            weights[name] = (model._key(op, layer), op, layer)
            weight = symbol(name)
        layer_ctx = replace(ctx, buffer=lambda name: model.fixed_buffer(name, layer))     # fixed tables are per layer
        bound = op_bound(op, operands, weight, layer_ctx)
        scale = model.op_scale.get((op, layer), 1.0)
        terms = [(lip * convert(x.norm, read, x.numel, x.keys) * scale, x.sources)
                 for x, read, lip in zip(operands, bound.reads, bound.inputs)]
        if weight is not None:
            terms.append((bound.weight * scale, {weight.name: ONE}))
        states[op.output] = Measured(bound.norm, bound.size * scale, ctx.numel(op.output.dims), bound.keys,
                                     LIPSCHITZ_COMPOSITION.formula(terms), {n: b * scale for n, b in bound.also.items()})

    model._walk(run, states)
    outputs = {}
    for t in model.graph.loss_inputs:
        s = states[t]
        c = convert(s.norm, "rms", s.numel, s.keys)
        outputs[t.name] = Measured("rms", s.size * c, s.numel, sources={k: v * c for k, v in s.sources.items()})
    return Certificate(outputs, {t.name: m for t, m in states.items()}, weights)


def certify_module(traced, model, scale: Mapping[str, float], seq_len: int,
                   inputs: Mapping[str, float] | None = None) -> tuple[Certificate, object]:
    """`certify` for a traced torch module (`frontend.trace`) at ``scale``: on the graph model the trace's graph check
    builds from the module's current parameters (float64), which executes the module. Returns it with the certificate,
    for `weight_norms`; weight symbols are named by the module's parameter names."""
    from .frontend import _build_check_graph
    engine, _ = _build_check_graph(traced, model, traced.ratios(scale))
    return certify(engine, seq_len, inputs), engine


def weight_norms(certificate: Certificate, model) -> dict[str, float]:
    """Every weight symbol the outputs' bounds read, measured at the model's current parameters as the ops use them,
    and every premise symbol (`Certificate.premises`) at inf, i.e. none stated (`Certificate.explain` names them where
    a bound is then infinite): set ``1/rms|<op>`` to 1/rho to state that the op's normalised groups have RMS at least
    rho at both points compared."""
    from .primitives import of
    ctx = model.ctx
    used = set().union(*(b.symbols() for m in certificate.outputs.values() for b in (m.size, *m.sources.values())))
    out = dict.fromkeys(certificate.premises, math.inf)
    for name, (key, op, layer) in certificate.weights.items():
        if name not in used:
            continue
        out[name] = of(op).weight_norm(op, model.used_parameter(op, layer).detach().double(), ctx)
    return out


def projected_norms(certificate: Certificate, model, optimizer) -> dict[str, float]:
    """`weight_norms` with every matrix an `torch_optim.EngineOptimizer` keeps on a sphere, Stiefel manifold or spectral
    ball bounded from its constraint's radius (`param_geometry.spectral_factor`) instead of measured: a bound that holds at
    every step of training (exact for a Stiefel matrix measured in RMS -> RMS, unless a score clip rescales it after
    the retraction). Parameters it has not stepped yet, frozen and mapped parameters stay measured. A `certify_module`
    certificate's model holds copies of the module's parameters, so an optimizer of the module does not apply.

    A column lookup of a table with a `norm_ball.NormBall` (torch's ``max_norm``) is bounded by the ball's radius in the
    lookup's column RMS (`_ball_norm`), whatever the optimizer: the forward pass renormalises the columns an input
    selects into the ball before reading them, and the certificate's lookup constants involve only those columns, so the
    bound holds for the table as the forward pass reads it (a column no input selects, or the table between a step and
    the next forward, is not bounded). The table's other uses read every column and stay measured."""
    from .norm_ball import is_column_lookup
    from .param_geometry import block_shape, spectral_factor, use_norm
    groups = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    norms = weight_norms(certificate, model)
    for name in (n for n in norms if n in certificate.weights):
        key, op, _ = certificate.weights[name]
        p = model.params[key]
        group, state = groups.get(id(p)), optimizer.state.get(p)
        if group is None and p.requires_grad:
            raise ValueError(f"parameter {key} is trained but not by this optimizer")
        if op.param.ball is not None and is_column_lookup(op):
            norms[name] = _ball_norm(op.param.ball, model.ctx.numel(op.param.out_dims))
            continue
        if (group is None or not state or "parameter_map" in op.attrs or not op.param.is_matrix
                or not (group["sphere"] or group.get("constraint"))):
            continue
        norm, stack = use_norm(op), len(op.param.group_dims)
        blocks, block_rows, block_cols = block_shape(norm, stack, p.shape)
        members, rows = optimizer._members(group, p)
        cols = p.numel() // (members * rows)
        if (members, {rows, cols}) != (blocks, {block_rows, block_cols}):
            continue                # the constrained matrices are not the norm's blocks: stays measured
        factor = spectral_factor(norm, stack, p.shape)
        side = min(rows, cols)
        spectral = max(_spectral_radius(group, member, side) for member in state.get("members", [state]))
        norms[name] = factor * abs(model.use_multiplier(op)) * spectral
    return norms


def _ball_norm(ball, length: int) -> float:
    """The largest RMS a column of ``length`` entries has in the p-norm ball ``ball``: ||x||_2 <= length^max(0, 1/2 - 1/p)
    ||x||_p (Hoelder; attained by a constant column for p >= 2, by a basis vector for p <= 2), so
    RMS <= radius length^-min(1/2, 1/p), and 1 / inf = 0."""
    return ball.radius * length ** -min(0.5, 1 / ball.p)


def _spectral_radius(group, state, side: int) -> float:
    """An upper bound on the spectral norm a group's constraint keeps one member matrix (its smaller side ``side``)
    within."""
    radius = state["radius"]
    if group.get("constraint") == "spectral_ball":
        return float(radius)
    if group.get("constraint") == "stiefel":
        return float(radius) / math.sqrt(side)
    return float(radius.pow(2).sum().sqrt())      # the Frobenius norm (a row sphere: of its row radii)


def measured_floors(certificate: Certificate, model, inputs: Mapping) -> dict[str, float]:
    """The premise symbols (`normaliser`) at the smallest normalised-group RMS each op meets on ``inputs`` (as
    `GraphModel.forward` takes them), over its layers: the premise then holds between these inputs, not beyond them."""
    import torch

    from .primitives import of
    wanted = set(certificate.premises)
    smallest = dict.fromkeys(wanted, math.inf)
    values = {t: inputs[t.name] for t in model.graph.tensors.values() if t.producer is None}

    def run(op, layer):
        name = FLOOR + op.output.name
        if name in wanted:
            w = None if op.param is None else model.used_parameter(op, layer)
            rms = of(op).normalised_rms(op, [values[t] for t in op.inputs], w, model.ctx)
            smallest[name] = min(smallest[name], rms.min().item())
        model._run(op, values, layer, None)

    with torch.no_grad():
        model(None, inputs=inputs)                     # sets the runtime extents `_run` reads
        model._walk(run, values)
    return {name: 1 / rms if rms > 0 else math.inf for name, rms in smallest.items()}
