"""Random small architectures over the `Graph` IR, as serialisable recipes.

A `Recipe` is graph-level settings (dims, sequence / position monomials, base sizes) plus an ordered tuple of `Step`s,
each a call of one `Graph` builder on JSON-able arguments and earlier step values (``{"$ref": i}``). `build` replays it.
How each builder is called with valid random arguments (`Writer` and the motifs below) is fuzzer data: none of it is
engine knowledge, and nothing measured on a recipe feeds the engine.
"""
from __future__ import annotations

import inspect
import json
import math
import random
import re
from dataclasses import asdict, dataclass, field, fields, replace
from fractions import Fraction

from tensor_engine import CROSS_ENTROPY, Graph, Mono, Objective
from tensor_engine.activations import ACTIVATIONS as ACTIVATION_TABLE
from tensor_engine.calculus import ADAM, LION, MUON, SGD
from tensor_engine.errors import REFUSALS as TYPED_REFUSALS
from tensor_engine.exponents import ONE
from tensor_engine.geometry import HYPERP
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.solve import derive_for

# Graph methods a step may call: every primitive builder and the graph-level declarations
BUILDERS = frozenset(b for p in PRIMITIVES.values() for b in p.builders) | {"input", "loss", "tie_depth"}
OPTIMIZERS = {o.name: o for o in (SGD, ADAM, MUON, LION, HYPERP)}     # the one name -> optimizer table
SWEEP_OPTIMIZERS = tuple(OPTIMIZERS[n] for n in ("sgd", "adam", "muon", "lion"))    # what a recipe sweep derives under
# derived as `validate.measure` derives (init held independent of depth), so a recipe that derives is one it measures
INIT_INDEPENDENT_OF = ("depth",)
# What a refusal is: a typed one (`errors.REFUSALS`) or a plain ValueError (the message says which); anything else
# escaping `build` or a derivation is a crash, not a rejection.
REFUSALS = (ValueError, *TYPED_REFUSALS)
# reserved keys tagging an encoded reference, dim name or monomial (a one-key dict with one of them is never plain data)
REF, PARAM, DIM, MONO, OBJECTIVE = "$ref", "$param", "$dim", "$mono", "$objective"
REF_KINDS = (REF, PARAM)    # REF: step i's value; PARAM: the name of the parameter step i's op uses


class RecipeError(ValueError):
    """A recipe the IR refuses to build (an invalid step, reference or builder argument)."""


# ----- the recipe IR -----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class DimSpec:
    name: str
    base: int | None                        # base size (None: derived from ``of``)
    axes: tuple = ()                        # ((axis, exponent), ...)
    exact: bool = False                     # declared with its base size (an exact extent the engine reads)
    of: tuple = ()                          # ("prod" | "sum", *dim names): the base is theirs combined


@dataclass(frozen=True)
class Step:
    builder: str
    args: tuple = ()                        # encoded positional arguments after the graph
    kwargs: dict = field(default_factory=dict)
    attrs: dict = field(default_factory=dict)       # set on the output's producer (a recorded physical layout)
    layout: tuple | None = None                     # the output tensor's verified layout


@dataclass(frozen=True)
class Recipe:
    dims: tuple
    steps: tuple
    seq: tuple = ()                         # the graph's ``seq`` as ((axis, exponent), ...)
    executed: tuple = ()                    # how the executed positions grow (`validate.measure`'s ``positions``)
    depth: tuple = ()                       # ((stream or stack name, base blocks), ...)
    seq_len: int = 8
    batch: int = 2

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @staticmethod
    def from_json(text: str) -> Recipe:
        raw = _tupled(json.loads(text))
        return Recipe(**{**raw, "dims": tuple(DimSpec(**d) for d in raw["dims"]),
                         "steps": tuple(Step(**s) for s in raw["steps"])})


def _tupled(v):
    if isinstance(v, list):
        return tuple(_tupled(x) for x in v)
    if isinstance(v, dict):
        return {k: _tupled(x) for k, x in v.items()}
    return v


def _mono(axes: tuple) -> Mono:
    return Mono.from_dict(dict(axes))


def _ref(v) -> tuple[str, int] | None:
    if isinstance(v, dict) and len(v) == 1:
        (kind, i), = v.items()
        if kind in REF_KINDS:
            return kind, i
    return None


def _leaves(v):
    """The (kind, value) of every reference and dim name an encoded argument holds."""
    if isinstance(v, dict) and len(v) == 1 and next(iter(v)) in (*REF_KINDS, DIM):
        yield next(iter(v.items()))
    elif isinstance(v, (dict, tuple)):
        for x in (v.values() if isinstance(v, dict) else v):
            yield from _leaves(x)


def _fields(step: Step) -> tuple:
    return step.args, step.kwargs, step.attrs, step.layout


def consumes(step: Step, kinds: tuple[str, ...] = REF_KINDS) -> set[int]:
    """The steps a step reads (by references of these kinds)."""
    return {i for kind, i in _leaves(_fields(step)) if kind in kinds}


def dim_names(step: Step) -> set[str]:
    return {name for kind, name in _leaves(_fields(step)) if kind == DIM}


def remap(v, mapping: dict[int, int]):
    """An encoded argument with each reference to step i read as one to step ``mapping[i]``."""
    if (ref := _ref(v)) is not None:
        return {ref[0]: mapping[ref[1]]}
    if isinstance(v, dict):
        return {k: remap(x, mapping) for k, x in v.items()}
    if isinstance(v, tuple):
        return tuple(remap(x, mapping) for x in v)
    return v


def remapped(step: Step, mapping: dict[int, int]) -> Step:
    args, kwargs, attrs, layout = (remap(f, mapping) for f in _fields(step))
    return replace(step, args=args, kwargs=kwargs, attrs=attrs, layout=layout)


def base_sizes(recipe: Recipe) -> dict[str, int]:
    specs, sizes = {d.name: d for d in recipe.dims}, {}

    def size(name: str) -> int:
        if name not in sizes:
            d = specs[name]
            if d.base is not None:
                sizes[name] = d.base
            else:
                parts = [size(n) for n in d.of[1:]]
                sizes[name] = math.prod(parts) if d.of[0] == "prod" else sum(parts)
        return sizes[name]
    for name in specs:
        size(name)
    return sizes


def measure_kwargs(recipe: Recipe) -> dict:
    """The `validate.measure` / `validate.conformance` keyword arguments the recipe's graph needs."""
    return {"base": base_sizes(recipe), "base_depth": dict(recipe.depth), "seq": recipe.seq_len,
            "batch": recipe.batch, "positions": _mono(recipe.executed)}


def axes(recipe: Recipe) -> tuple[str, ...]:
    """The scaling axes the graph can be measured along: those any of its scales grows with (`Graph.scaling_axes`)."""
    return tuple(sorted(build(recipe).scaling_axes))


def _decode(v, values: list, graph: Graph, at: int):
    if (ref := _ref(v)) is not None:
        kind, i = ref
        if not 0 <= i < at or values[i] is None:
            raise RecipeError(f"step {at} reads value {i}, which is no earlier tensor")
        if kind == REF:
            return values[i]
        if values[i].producer is None or values[i].producer.param is None:
            raise RecipeError(f"step {at} reads the parameter of step {i}, which has none")
        return values[i].producer.param.name
    if isinstance(v, dict):
        if set(v) == {DIM}:
            if v[DIM] not in graph.dims:
                raise RecipeError(f"step {at} reads undeclared dim {v[DIM]!r}")
            return graph.dims[v[DIM]]
        if set(v) == {MONO}:
            return Mono.from_dict(v[MONO])
        if set(v) == {OBJECTIVE}:
            return Objective(**v[OBJECTIVE])
        return {k: _decode(x, values, graph, at) for k, x in v.items()}
    if isinstance(v, tuple):
        return tuple(_decode(x, values, graph, at) for x in v)
    return v


def replay(recipe: Recipe) -> tuple[Graph, list]:
    """The recipe's graph and every step's value (its output tensor; None for a declaration such as ``loss``)."""
    graph, values = built(recipe)
    if not graph.loss_inputs:
        raise RecipeError("no loss")
    return graph, values


def built(recipe: Recipe) -> tuple[Graph, list]:
    """`replay`'s graph and values, a loss or not (a recipe being written)."""
    graph = Graph(seq=_mono(recipe.seq))
    sizes = base_sizes(recipe)
    try:
        for d in recipe.dims:
            graph.dim(d.name, base_size=sizes[d.name] if d.exact else None, **dict(d.axes))
    except ValueError as e:
        raise RecipeError(f"dims: {e}") from e
    values: list = []
    for at, step in enumerate(recipe.steps):
        if step.builder not in BUILDERS:
            raise RecipeError(f"step {at}: unknown builder {step.builder!r}")
        method = getattr(graph, step.builder)
        args, kwargs = _decode(step.args, values, graph, at), _decode(step.kwargs, values, graph, at)
        try:
            inspect.signature(method).bind(*args, **kwargs)
        except TypeError as e:
            raise RecipeError(f"step {at} {step.builder}: {e}") from e
        try:
            out = method(*args, **kwargs)
        except REFUSALS as e:
            raise RecipeError(f"step {at} {step.builder}: {e}") from e
        if (step.attrs or step.layout is not None) and out is None:
            raise RecipeError(f"step {at} {step.builder}: attrs or a layout on a step with no output")
        if step.attrs:
            out.producer.attrs.update(_decode(step.attrs, values, graph, at))
        if step.layout is not None:
            out.layout = _decode(step.layout, values, graph, at)
        values.append(out)
    return graph, values


def build(recipe: Recipe) -> Graph:
    """The recipe's graph (deterministic); `RecipeError` for an invalid recipe or a builder refusing its step."""
    return replay(recipe)[0]


# ----- validity ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Outcome:
    """What the engine did with a recipe under one optimizer: "derived", "rejected" (a loud refusal, with its
    message) or "crashed" (any other exception: an engine-bug candidate)."""
    optimizer: str
    status: str
    message: str = ""


def failure(e: Exception) -> tuple[str, str]:
    """(status, message) of a failed derivation or build: "rejected" for an engine refusal, else "crashed"."""
    status = "rejected" if isinstance(e, REFUSALS) else "crashed"
    return status, f"{type(e).__name__}: {e}"


def refusal_family(message: str) -> str:
    """The message with quoted names, identifiers carrying digits and numbers replaced, to group refusals."""
    message = re.sub(r"(['\"]).*?\1", "'_'", message)
    message = re.sub(r"\b\w*\d\w*\b", "N", message)
    return re.sub(r"\s+", " ", message).strip()


def check(recipe: Recipe, optimizers=SWEEP_OPTIMIZERS) -> tuple[Outcome, ...]:
    """Build, then derive under each optimizer (a recipe that does not build is rejected under every one)."""
    try:
        graph = build(recipe)
    except RecipeError as e:
        return tuple(Outcome(o.name, "rejected", f"build: {e}") for o in optimizers)
    except Exception as e:     # a builder crashing on a valid-looking step: an engine-bug candidate, recorded as such
        return tuple(Outcome(o.name, "crashed", f"build: {type(e).__name__}: {e}") for o in optimizers)
    out = []
    for o in optimizers:
        try:
            derive_for(graph, o, init_independent_of=INIT_INDEPENDENT_OF)
            out.append(Outcome(o.name, "derived"))
        except Exception as e:     # recorded, never dropped: a refusal or a crash, told apart by `failure`
            out.append(Outcome(o.name, *failure(e)))
    return tuple(out)


def smoke(recipe: Recipe, optimizer=ADAM) -> Outcome:
    """A one-seed `validate.measure` along width at ratios (1, 2): whether the executor accepts the graph."""
    from tensor_engine import validate
    try:
        graph = build(recipe)
    except RecipeError as e:
        return Outcome(optimizer.name, "rejected", f"build: {e}")
    except Exception as e:     # recorded with its reason, like `check`
        return Outcome(optimizer.name, "crashed", f"build: {type(e).__name__}: {e}")
    try:
        validate.measure(graph, optimizer, "width", (1, 2), seeds=1, **measure_kwargs(recipe))
        return Outcome(optimizer.name, "measured")
    except Exception as e:
        return Outcome(optimizer.name, *failure(e))


# ----- the generator -------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Value:
    """A step value (encoded as a reference)."""
    index: int


@dataclass(frozen=True)
class ParamRef:
    """The parameter of a step value's op (encoded as a reference: by name once built)."""
    index: int


@dataclass(frozen=True)
class DimRef:
    """A declared dim (encoded by name)."""
    name: str


def _encode(v):
    if isinstance(v, Value):
        return {REF: v.index}
    if isinstance(v, ParamRef):
        return {PARAM: v.index}
    if isinstance(v, DimRef):
        return {DIM: v.name}
    if isinstance(v, Mono):
        return {MONO: {a: str(p) for a, p in v.powers}}
    if isinstance(v, Objective):
        return {OBJECTIVE: {item.name: getattr(v, item.name) for item in fields(v)}}
    if isinstance(v, (list, tuple)):
        return tuple(_encode(x) for x in v)
    if isinstance(v, dict):
        return {k: _encode(x) for k, x in v.items()}
    return v


ACTIVATIONS = tuple(sorted(ACTIVATION_TABLE))


class Writer:
    """Accumulates dims and steps; ``w(builder, *args, **kwargs)`` appends a step and returns its value."""

    def __init__(self, rng: random.Random):
        self.rng, self.dims, self.steps, self.bases = rng, [], [], {}
        self.depth: list[tuple[str, int]] = []

    def p(self, probability: float) -> bool:
        return self.rng.random() < probability

    def name(self, stem: str) -> str:
        return f"{stem}{len(self.steps)}"

    def dim(self, stem: str, base: int | None = None, exact: bool = False, of: tuple = (), **axes) -> DimRef:
        name = f"{stem}{len(self.dims)}"
        if of:
            parts = [self.bases[d.name] for d in of[1:]]
            self.bases[name] = math.prod(parts) if of[0] == "prod" else sum(parts)
        else:
            self.bases[name] = base
        self.dims.append(DimSpec(name, base, tuple((a, str(Fraction(p))) for a, p in axes.items()), exact,
                                 (of[0], *(d.name for d in of[1:])) if of else ()))
        return DimRef(name)

    def __call__(self, builder: str, *args, attrs: dict | None = None, layout: tuple | None = None, **kwargs) -> Value:
        self.steps.append(Step(builder, _encode(args), _encode(kwargs), _encode(attrs or {}),
                               None if layout is None else _encode(layout)))
        return Value(len(self.steps) - 1)

    # ----- small helpers shared by the motifs
    def lin(self, x: Value, out, **kwargs) -> Value:
        name = self.name("W")
        y = self("linear", x, out, name, **kwargs)
        return self("bias", y, name + "_b", zero_init=self.p(0.5)) if self.p(0.2) else y

    def act(self, x: Value, fn: str | None = None) -> Value:
        fn = fn or self.rng.choice(ACTIVATIONS)
        # an on-range activation's input bounded first (`primitives.base.entry_tail`): its sub-Gaussian
        # (expectation-only) rule is left out on purpose, as below a width crossover its base constant sets the gate
        # fires on a correct rule (`tests/test_conformance.py`, `assumptions.subgaussian_input`)
        if ACTIVATION_TABLE[fn].on_range is not None or ACTIVATION_TABLE[fn].floored:
            x = self("act", x, "tanh", self.name("act"))
        if ACTIVATION_TABLE[fn].floored:      # a positive floor at every step: a sigmoid of a capped input
            x = self("act", x, "sigmoid", self.name("act"))
        return self("act", x, fn, self.name("act"))

    def width_dim(self, stem: str, base: int) -> DimRef:
        return self.dim(stem, base, width=1)


# ----- branch motifs: (writer, input a with dims (D,), D, trunk ctx) -> a value with dims (D,) ----------------------

def _mlp(w: Writer, a: Value, D: DimRef, ctx) -> Value:
    F = w.width_dim("ff", 2 * w.bases[D.name])
    u = w("linear", a, F, w.name("W"))
    if w.p(0.4):        # a gated unit; sometimes its second map reuses the first's weight (a parameter used twice)
        second = w("linear", a, F, w.name("W"), shared=ParamRef(u.index)) if w.p(0.3) else w.lin(a, F)
        u = w("mul", w.act(u), second, w.name("glu"))
    else:
        u = w.act(u)
    if w.p(0.2):
        u = w("dropout", u, 0.1, w.name("drop"), ratio=w.rng.choice((ONE, None)),
              per=w.rng.choice(("coordinate", "example")))
    return w.lin(u, D)


def _attention(w: Writer, a: Value, D: DimRef, ctx) -> Value:
    grow_heads = w.p(0.5)
    H = w.dim("heads", 2, **({"width": 1} if grow_heads else {}))
    hd = w.dim("hd", 4, **({} if grow_heads else {"width": 1}))
    M = w.dim("m", of=("prod", H, hd), width=1)
    q = w.lin(a, (H, hd))
    if w.p(0.25):       # grouped-query attention: one kv head repeated to the query heads
        KV = w.dim("kv", 1)
        k, v = (w("expand", w.lin(a, (KV, hd)), (H, hd), w.name("rep"), new=()) for _ in range(2))
    else:
        k, v = w.lin(a, (H, hd)), w.lin(a, (H, hd))
    if w.p(0.3):
        kind = w.rng.choice(("rms", "l2"))
        q, k = (w("norm", t, w.name("qk"), over=(hd,), gain_dims=(hd,), kind=kind) for t in (q, k))
    if w.p(0.3):
        q, k = (w("rope", t, w.name("rope"), over=hd) for t in (q, k))
    if w.p(0.5):
        s = w("contract", q, k, hd, w.name("scores"), scale=None, free_axes=("width",))
    else:
        s = w("contract", q, k, hd, w.name("scores"), scale=ONE if grow_heads else Mono.of(width=-1))
    mask = w.rng.choice(("causal", "none"))
    r = w.rng.random()
    if r < 0.15 and not ctx.seq_axis:    # a relative-position table over this recipe's fixed positions
        buckets = w.dim("buckets", 3, exact=True)
        T = ctx.seq_len
        index = tuple(tuple(min(t - s_, 2) if s_ <= t else -1 for s_ in range(T)) for t in range(T))
        s = w("score_bias", s, w.name("biased"), buckets, index, (H,), zero_init=w.p(0.5), param_name=w.name("rel"))
        mask = "causal"
    elif r < 0.3:
        s = w("keymask", s, w.name("window"), "window", count=2)
        mask = "none"
    elif r < 0.4:
        s = w("keymask", s, w.name("topk"), "topk", selector=s, count=2)
        mask = "none"
    if w.p(0.25):
        probs = w("sink_softmax", s, w.name("probs"), sink=w.name("sink"), mask=mask)
    else:
        probs = w("softmax", s, w.name("probs"), mask=mask)
    o = w("reshape", w("attend", probs, v, w.name("attn")), (M,), w.name("merge"))
    return w.lin(o, D)


def _delta(w: Writer, a: Value, D: DimRef, ctx) -> Value:
    heads, dk, dv = w.dim("heads", 2), w.width_dim("dk", 4), w.width_dim("dv", 4)
    hv = w.dim("hv", of=("prod", heads, dv), width=1)
    q, k = (w("norm", w.lin(a, (heads, dk)), w.name("qk"), gain=False, over=(dk,), kind="l2") for _ in range(2))
    v = w.lin(a, (heads, dv))
    beta = w.act(w.lin(a, (heads,)), "sigmoid") if w.p(0.7) else None
    decay = w.rng.choice((None, (heads,), (heads, dk)))
    if decay is not None:
        decay = w.act(w.lin(a, decay), "bounded_decay")
    o = w("delta_rule", q, k, v, decay, beta, w.name("scan"), erase=w.p(0.7))
    return w.lin(w("reshape", o, (hv,), w.name("merge")), D)


def _shortconv(w: Writer, a: Value, D: DimRef, ctx) -> Value:
    h = w.lin(a, w.width_dim("c", w.bases[D.name]))
    y = w.act(w("shortconv", h, w.dim("kernel", 3), w.name("conv"), zero_init=w.p(0.2)), "silu")
    return w.lin(y, D)


def _moe(w: Writer, a: Value, D: DimRef, ctx) -> Value:
    E, K, F = w.dim("experts", 4, exact=True), w.dim("topk", 2, exact=True), w.width_dim("eff", 8)
    logits = w("linear", a, E, w.name("W_router"))
    if w.p(0.5):
        scores = w("feature_softmax", logits, E, w.name("scores"))
    else:
        scores = w.act(logits, w.rng.choice(("sigmoid", "sqrt_softplus", "softplus")))
    gate = w.act(w("grouped", a, E, F, w.name("W_gate")), "silu")
    up = w("grouped", a, E, F, w.name("W_up"))
    y = w("grouped", w("mul", gate, up, w.name("glu")), E, D, w.name("W_down"))
    return w("route", scores, y, E, K, w.name("routed"), normalize=w.p(0.5))


def _mix(w: Writer, a: Value, D: DimRef, ctx) -> Value:
    n, m = w.dim("n", 3), w.width_dim("mv", w.bases[D.name])
    if w.p(0.5):
        weights, values, over = w.act(w.lin(a, n), "sigmoid"), w.lin(a, (n, m)), n
    else:
        weights = w("sinkhorn", w.lin(a, (n, n)), n, n, w.name("B"), eps=w.rng.choice((0, 1e-6)))
        values, over = w.lin(a, (n, n, m)), (n, n)
    return w.lin(w("mix", weights, values, over, w.name("mix")), D)


def _concat(w: Writer, a: Value, D: DimRef, ctx) -> Value:
    base = w.bases[D.name]
    F1, F2 = w.width_dim("f", base), w.width_dim("f", base // 2)
    C = w.dim("cat", of=("sum", F1, F2), width=1)
    return w.lin(w("concat", (w.act(w.lin(a, F1)), w.lin(a, F2)), (C,), w.name("cat")), D)


BRANCHES = {"mlp": (_mlp, 4), "attention": (_attention, 4), "delta_rule": (_delta, 1), "shortconv": (_shortconv, 1),
            "moe": (_moe, 2), "mix": (_mix, 1), "concat": (_concat, 1)}


def _decorated(w: Writer, b: Value, D: DimRef) -> Value:
    """A branch output with optional elementwise extras."""
    if w.p(0.15):
        b = w("gain", b, w.name("g"), w.rng.choice(((D,), ())))
    if w.p(0.15):
        b = w("scale", b, None, w.name("s"), free_axes=("width",)) if w.p(0.5) else w("scale", b, ONE, w.name("s"))
    if w.p(0.1):
        b = w("add", b, w("zero", b, w.name("zero")), w.name("plus0"))
    if w.p(0.1):
        b = w("dropout", b, 0.1, w.name("drop"))
    return b


def _branch(w: Writer, a: Value, D: DimRef, ctx) -> Value:
    motif = w.rng.choices(list(BRANCHES), [weight for _, weight in BRANCHES.values()])[0]
    b = BRANCHES[motif][0](w, a, D, ctx)
    if w.p(0.15):       # a parallel branch reading the same input (fan-out)
        other = w.rng.choice(list(BRANCHES))
        b = w("add", b, BRANCHES[other][0](w, a, D, ctx), w.name("par"))
    return _decorated(w, b, D)


def _norm(w: Writer, D: DimRef, ctx):
    """A block's norm, drawn: (whether it is a plain norm, the tensor it normalises -> its output)."""
    if w.p(0.1):        # AdaNorm: a normalised input times 1 + a map of the embedding (read by every block)
        zero_init = w.p(0.5)

        def ada(h: Value) -> Value:
            scale = w("offset", w.lin(ctx.embedding, D, zero_init=zero_init), w.name("one_plus"), value=1.0)
            return w("mul", w("norm", h, w.name("ln"), gain=False), scale, w.name("ada"))
        return False, ada
    gain, kind = w.p(0.7), w.rng.choice(("rms", "layer"))
    return True, lambda h: w("norm", h, w.name("ln"), gain=gain, kind=kind)


def _prenorm(w: Writer, h: Value, D: DimRef, ctx) -> Value:
    return _norm(w, D, ctx)[1](h)


# ----- trunks: (writer, h with dims (D,), D, ctx, sublayers) -> the trunk's output with dims (D,) -------------------

def _plain(w: Writer, h: Value, D: DimRef, ctx, sublayers: int) -> Value:
    for _ in range(sublayers):
        b = _branch(w, _prenorm(w, h, D, ctx), D, ctx)
        if w.p(0.2):
            h = w("lerp", h, b, w.name("lerp"), w.name("fac"), w.rng.choice(((), (D,))))
        else:
            h = w("add", h, b, w.name("res"))
    return h


def _stream(w: Writer, h: Value, D: DimRef, ctx, sublayers: int) -> Value:
    normalized = ctx.normalized_end = w.p(0.3)
    if normalized:      # nGPT: the stream kept at unit RMS, blocks read it directly
        h = w("norm", h, w.name("embed_norm"), gain=False)
    name = w.name("stream")
    h = w("stream", h, name, Mono.of(depth=1))
    w.depth.append((name, 2))
    scale = w.rng.choice((None, Mono.of(depth=-1), Mono.of(depth=Fraction(-1, 2))))
    # post-norm: blocks read the stream directly, their norm maps it after the add (a generator seeded by the state's
    # repr, hash()-free, so the main draws and the other seeds' recipes stay)
    post = not normalized and random.Random(repr(w.rng.getstate())).random() < 0.25
    for _ in range(sublayers):
        if normalized:
            b = w("norm", _branch(w, h, D, ctx), w.name("bn"), gain=False)
            h = w("residual", h, b, w.name("res"), normalized=w.name("step"))
        else:
            plain, norm = _norm(w, D, ctx)
            after = post and plain
            h = w("residual", h, _branch(w, h if after else norm(h), D, ctx), w.name("res"), scale=scale,
                  free_axes=("depth",))
            if after:
                h = w("stream_map", h, norm(h), w.name("map"))
    ctx.tie = w.p(0.2)
    return h


def _hyper(w: Writer, h: Value, D: DimRef, ctx, sublayers: int) -> Value:
    n = w.dim("copies", 2)
    name = w.name("stream")
    X = w("stream", w("expand", h, (n, D), w.name("copies"), new=(0,)), name, Mono.of(depth=1))
    w.depth.append((name, 2))
    for _ in range(sublayers):
        xh = w("norm", X, w.name("xh"), gain=False)
        A = w.act(w("bias", w("linear", xh, (n,), w.name("W_pre")), w.name("S_pre")), "sigmoid")
        C = w.act(w("bias", w("linear", xh, (n,), w.name("W_post")), w.name("S_post")), "sigmoid")
        B = w("sinkhorn", w("bias", w("linear", xh, (n, n), w.name("W_res")), w.name("S_res")), n, n, w.name("B"),
              eps=0.0)
        read = w("norm", w("mix", A, X, n, w.name("read")), w.name("ln"))
        X = w("hyper_residual", X, B, C, _branch(w, read, D, ctx), w.name("res"),
              scale=w.rng.choice((None, Mono.of(depth=-1))), free_axes=("depth",))
    pre = w.act(w("linear", w("norm", X, w.name("xf"), gain=False), (n,), w.name("W_head_pre")), "sigmoid")
    return w("mix", pre, X, n, w.name("collapse"))


def _depth_stack(w: Writer, h: Value, D: DimRef, ctx, sublayers: int) -> Value:
    name = w.name("stack")
    stack = w("depth_stack", h, name, depth=Mono.of(depth=1))
    w.depth.append((name, 2))
    partial = None
    for _ in range(sublayers):
        read = w("depth_read", stack, w.name("read"), partial=partial, zero_init=w.p(0.7))
        b = _branch(w, w("norm", read, w.name("ln")), D, ctx)
        partial = b if partial is None else w("add", partial, b, w.name("sum"))
    stack = w("depth_push", stack, partial, w.name("push"))
    return w("depth_read", stack, w.name("read_out"))


TRUNKS = {"plain": (_plain, 3), "stream": (_stream, 3), "hyper": (_hyper, 1), "depth_stack": (_depth_stack, 1)}


# ----- heads: (writer, final h, D, ctx) add the main loss ---------------------------------------------------------

def _readout(w: Writer, h: Value, D: DimRef, ctx) -> None:
    final = h if ctx.normalized_end else w("norm", h, w.name("ln_f"))
    if ctx.vocab is not None and w.p(0.3):   # tied to the embedding, used transposed with a derived multiplier
        w("loss", w("linear", final, ctx.vocab, w.name("unembed"), shared=ctx.embed, scale=None,
                    free_axes=("width",)), CROSS_ENTROPY)
    else:
        w("loss", w("linear", final, ctx.vocab or w.dim("classes", 8), w.name("W_out")), CROSS_ENTROPY)


def _pool(w: Writer, h: Value, D: DimRef, ctx) -> None:
    P = w.width_dim("pv", w.bases[D.name])
    pooled = w("pool", w.lin(h, P), w("linear", h, P, w.name("W_z"), zero_init=True), w.dim("block", 2),
               w.name("pooled"))
    w("loss", w("linear", pooled, w.dim("classes", 8), w.name("W_out")), CROSS_ENTROPY)


def _laid_out(w: Writer, h: Value, out: DimRef, ctx) -> Value:
    """A map of ``h`` with its physical layout (batch, positions, out) recorded: the reductions over physical axes
    refuse a tensor without one, and the IR verifies none past a sum (an add, a residual)."""
    return w("linear", h, out, w.name("W"), layout=("batch", Mono.of(seq=1) if ctx.seq_axis else ONE, out))


def _position_mean(w: Writer, h: Value, D: DimRef, ctx) -> None:
    laid = _laid_out(w, h, D, ctx)
    if w.p(0.5):        # a prefix sum or product over the fixed positions
        laid = w("scan", laid, w.name("prefix"), w.rng.choice(("sum", "prod")), 1)
    mean = w("position_reduce", laid, w.name("mean"), keepdim=True)
    w("loss", w("linear", mean, w.dim("classes", 8), w.name("W_out")), CROSS_ENTROPY)


def _spatial(w: Writer, h: Value, D: DimRef, ctx) -> None:
    """The positions read as a 2 x 2 image (`ctx.seq_len` 4), then one of the spatial ops (as their conformance
    graphs)."""
    batch, base = ctx.batch, w.bases[D.name]
    spatial = w("reshape", h, (D,), w.name("spatial"), attrs={"physical_shape": ("batch", D, 2, 2),
                                                             "source_batch_axis": 0})
    out = w.dim("classes", 8)
    kind = w.rng.choice(("pool", "transform", "unfold"))
    if kind == "pool":
        how = w.rng.choice(("avg", "max"))
        pooled = w("spatial_pool", spatial, w.name("spool"), {"kind": how, "kernel_size": 2},
                   input_sizes=(batch, base, 2, 2))
        tokens = w("reshape", pooled, (D,), w.name("tokens"), attrs={"physical_shape": ("batch", 1, D),
                                                                     "source_batch_axis": 0})
        w("loss", w("linear", tokens, out, w.name("W_out")), CROSS_ENTROPY)
        return
    if kind == "transform":
        t = w("spatial_transform", spatial, w.name("nearest"), ("interpolate", (2, 3)),
              input_shape=("batch", D, 2, 2), input_sizes=(batch, base, 2, 2))
        t = w("spatial_transform", t, w.name("crop_pad"), ("pad", (-1, 1, -1, 2), 0.25),
              input_shape=("batch", D, 4, 6), input_sizes=(batch, base, 4, 6))
        tokens = w("reshape", t, (D,), w.name("tokens"), attrs={"physical_shape": ("batch", 30, D),
                                                                "source_batch_axis": 0}, layout=("batch", ONE, D))
    else:
        taps = w.dim("taps", 4)
        windows = w("unfold", spatial, (D, taps), w.name("unfold"), {
            "kind": "spatial", "kernel_size": (2, 2), "dilation": (1, 1), "padding": (0, 0), "stride": (1, 1),
            "split_taps": True})
        tokens = w("reshape", windows, (D, taps), w.name("tokens"), order=(0, 3, 1, 2), layout=("batch", ONE, D, taps))
    w("loss", w("linear", w("position_reduce", tokens, w.name("mean"), keepdim=True), out, w.name("W_out")),
      CROSS_ENTROPY)


# (motif, weight, keeps the position count: auxiliary losses may join it, fixed executed positions)
HEADS = {"readout": (_readout, 8, True, None), "pool": (_pool, 1, False, None),
         "position_mean": (_position_mean, 1, False, None), "spatial": (_spatial, 2, False, 4)}


def _probe(w: Writer, h: Value, D: DimRef, ctx) -> None:
    """An auxiliary head on the detached trunk with an objective of its own."""
    u = w.act(w.lin(w("stop_gradient", h, w.name("detached")), w.width_dim("probe", w.bases[D.name])))
    w("loss", w("linear", u, w.dim("probe_out", 4), w.name("W_probe_out")), CROSS_ENTROPY)


def _feature_reduce(w: Writer, h: Value, D: DimRef, ctx) -> None:
    how = w.rng.choice(("mean", "sum"))
    P = w.width_dim("fr", w.bases[D.name])
    r = w("feature_reduce", _laid_out(w, h, P, ctx), P, w.dim("one", 1, exact=True), w.name(how), how, (2,),
          True)
    w("loss", w("linear", r, w.dim("red_out", 4), w.name("W_red")), CROSS_ENTROPY)


AUX = (_probe, _feature_reduce)


@dataclass
class _Context:
    seq_len: int
    batch: int
    seq_axis: bool
    vocab: DimRef | None = None
    embed: ParamRef | None = None
    embedding: Value | None = None
    normalized_end: bool = False                # the trunk ends normalised (nGPT): no final norm
    tie: bool = False


def random_recipe(rng: random.Random, *, blocks: tuple[int, int] = (1, 3), widths: tuple[int, ...] = (8, 16),
                  seq_axis: float = 0.3, aux: float = 0.15) -> Recipe:
    """A random small graph: an input embedding, a trunk (`TRUNKS`) of ``blocks`` sublayers each a random branch
    (`BRANCHES`), a head (`HEADS`) and sometimes auxiliary losses. ``seq_axis``: the probability that the number of
    positions grows (on an axis ``seq``), where nothing fixes it."""
    w = Writer(rng)
    head = rng.choices(list(HEADS), [h[1] for h in HEADS.values()])[0]
    _, _, keeps_positions, fixed_len = HEADS[head]
    ctx = _Context(seq_len=fixed_len or rng.choice((4, 8)), batch=2,
                   seq_axis=fixed_len is None and head != "position_mean" and rng.random() < seq_axis)
    D = w.width_dim("d", rng.choice(widths))
    if w.p(0.6):
        ctx.vocab = w.dim("vocab", 16)
        x = w("input", "tokens", (ctx.vocab,), "one_hot")
    else:
        x = w("input", "x", (w.dim("in", 8),), "dense")
    h = w("linear", x, D, w.name("embed"))
    ctx.embed = ParamRef(h.index)
    if w.p(0.15):       # a learned absolute position table, added
        grows = {"seq": 1} if ctx.seq_axis else {}
        pos = w("input", "pos", (w.dim("ctx", ctx.seq_len, **grows),), "position_index")
        h = w("add", h, w("linear", pos, D, w.name("pos_embed"), zero_init=w.p(0.5)), w.name("embed_pos"))
    ctx.embedding = h
    trunk = rng.choices(list(TRUNKS), [t[1] for t in TRUNKS.values()])[0]
    h = TRUNKS[trunk][0](w, h, D, ctx, rng.randint(*blocks))
    HEADS[head][0](w, h, D, ctx)
    if keeps_positions:
        for extra in AUX:
            if w.p(aux):
                extra(w, h, D, ctx)
    seq = (("seq", "1"),) if ctx.seq_axis else ()
    recipe = Recipe(tuple(w.dims), tuple(w.steps), seq=seq, executed=seq, depth=tuple(w.depth),
                    seq_len=ctx.seq_len, batch=ctx.batch)
    return tied(recipe) if ctx.tie else recipe


def tied(recipe: Recipe) -> Recipe:
    """The recipe with every parameter of its stream's block shared by all layers (a looped network): one
    ``tie_depth`` step per parameter, naming it by the step that creates it."""
    from tensor_engine import roles
    try:
        graph, values = replay(recipe)
    except RecipeError:
        return recipe       # left untied: `check` records the recipe's own refusal
    shared = {op.param.name for b in roles.blocks(graph).values() for op in b.ops if op.param is not None}
    owners = {}
    for i, v in enumerate(values):
        if v is not None and v.producer is not None and v.producer.param is not None:
            owners.setdefault(v.producer.param.name, i)
    steps = tuple(Step("tie_depth", ({PARAM: owners[name]},)) for name in sorted(shared))
    return replace(recipe, steps=recipe.steps + steps)
