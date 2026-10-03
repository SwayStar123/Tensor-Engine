"""Train an engine graph in the infinite-width limit (Tensor Programs), under the engine's rules.

`LimitModel` runs the network `torch_model.GraphModel` runs (cross-entropy loss, `EngineOptimizer`'s
Adam / Muon / SGD with the engine's per-parameter lr and eps), but every tensor is a `Series` in the
width ratio r: the exact limit of (tensor / r^e) for each order e, sampled over particles. Matrices
whose two sides grow are never materialised: their init part is a `GaussianMatrix` (NETSOR-transpose),
their updates finite-rank or entrywise (`updates.py`). Everything else (embeddings, heads, gains,
biases) is an explicit series of arrays.

What the network *is* comes from the executor's single sources, not from this module: each op's
computation on arrays, its parameter's init and its base constants (its primitive's execution half,
`tensor_engine.primitives`), the inputs' encodings (`torch_ops.ENCODINGS`), the repeated blocks
(`roles.blocks`) and each stream's block count (`torch_model.Shape.blocks`). Which series operation an
op is (a moment over growing dims, a smooth map expanded in r, a fixed linear map, a sum) is its
primitive's `limit`; Gaussian conditioning, parities and the update terms are here. Two properties of a
smooth map, being odd and its degree of positive homogeneity, are probed numerically on the executed
function.

Scope and approximations (each one says where a mismatch with finite width could come from):
* width -> infinity at fixed batch, positions, depth and number of steps (TP's limit);
* backward passes and updates use leading orders (the limit of the gradient and of the update);
* moments are their LLN limits; their r^-1/2 fluctuations are dropped, except that a moment whose LLN limit is
  exactly zero and whose output has fixed dimension (the logits of a muP head, a LoRA's A x with the rank fixed) is
  kept as its fluctuation: a sampled Gaussian term of the series (`series.bilinear`), shared by every later use.
  Other zero-limit moments (growing output) are reported with their fluctuation at init in `Trace.fluctuations`
  (exact at init: coordinates are i.i.d. there); `fluctuations=False` reports all of them there (the LLN-only limit,
  in which a LoRA's adapters never move);
* entrywise updates (Adam) integrate over a fixed sample of coordinates (`sample`);
* a random init (one that differs between two seeds) is assumed sign-symmetric: it is a parity
  source (true of the registry's Gaussian inits).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

import torch
import torch.nn.functional as F

from .. import roles
from ..param_geometry import param_geometry
from .. import torch_ops as ops
from ..calculus import Transform, with_settings
from ..exponents import Envelope, Mono
from ..graph import Graph, Op, Tensor
from ..primitives import of
from ..primitives.base import weight_std
from ..torch_model import Shape
from .gaussian import GaussianMatrix
from .series import Scalar, Series, par_generic, source
from .tape import Layout, Node, Tape
from .updates import Hyper


class _Ones(dict):
    def __missing__(self, key):
        return 1.0


def to_scalar(m, ratios: dict) -> Scalar:
    """A rule (Mono or Envelope) at width ratio r as c * r^e, other axes at their ratios. An envelope
    keeps the term that dominates as r -> infinity."""
    at = _Ones({**ratios, "width": 1.0})
    if isinstance(m, Mono):
        return Scalar(m.value(at), m.get("width"))
    if isinstance(m, Envelope):
        terms = [(t.get("width"), t.value(at)) for t in m.terms]
        pick = min if m.kind == "min" else max
        e = pick(t[0] for t in terms)
        c = pick(t[1] for t in terms if t[0] == e)
        return Scalar(c, e)
    raise TypeError(m)


def transform_of(optimizer, param, geometry, momentum: float | None = None) -> Transform:
    """The transform `EngineOptimizer` runs on this parameter (its ``geometry``) under the engine descriptor
    (unconstrained: the limit has no manifolds; ``momentum`` overrides its own, as `EngineOptimizer`'s), checked to
    have an update rule in the limit (`Transform.limit_rule`)."""
    if optimizer.manifold_for(param, geometry) is not None:
        raise NotImplementedError(f"limit of {optimizer.name}: {param.name} is on a manifold")
    transform = with_settings(optimizer.transform_for(param, geometry), momentum=momentum)
    transform.limit_rule()
    return transform


def mark_init(value: Series, init: Series | None) -> None:
    """Record in each order of ``value`` the part that is the same random variable as at init."""
    if init is None:
        return
    for e, t in value.terms.items():
        t0 = init.terms.get(e)
        if t0 is not None and t0.coef.shape == t.coef.shape and t.init is None:
            t.init = (t0.coef, t0.parity)


def symmetry(fn, shape: tuple, dtype) -> tuple[int | None, bool]:
    """(degree, odd) of an array map, probed on a random input of ``shape``: degree 0 or 1 if fn is
    positively homogeneous of that degree (fn(2x) = 2^d fn(x)), else None; odd if fn(-x) = -fn(x)."""
    x = torch.randn(shape, generator=torch.Generator().manual_seed(0), dtype=dtype)
    y = fn(x)

    def same(a, b):
        return torch.allclose(a, b, rtol=1e-9, atol=1e-12)
    y2 = fn(2 * x)
    degree = 0 if same(y2, y) else 1 if same(y2, 2 * y) else None
    return degree, same(fn(-x), -y)


@dataclass
class Trace:
    """What a limit run recorded. values[t][(tensor, layer)]: Series of the tensor in the forward pass
    before update t+1 (t = 0 is init; t = steps is after the last update). grads[t][(tensor, layer)]:
    its loss gradient at step t. updates[t][param key]: (exponent, RMS coefficient) of the effective
    weight's change at update t+1. fluctuations[(tensor, layer)]: (exponent, RMS coefficient) of the
    init fluctuation of moments whose LLN limit is zero."""
    values: list = field(default_factory=list)
    grads: list = field(default_factory=list)
    updates: list = field(default_factory=list)
    fluctuations: dict = field(default_factory=dict)
    issues: list = field(default_factory=list)


class GrownMatrix:
    """A weight whose two sides grow: Gaussian init (never materialised) plus a list of updates."""

    def __init__(self, key: str, layout: Layout, out_dims, in_dims, scale: Scalar | None, hyper: Hyper,
                 gen: torch.Generator, dtype, sample: int):
        self.key, self.hyper, self.gen, self.sample = key, hyper, gen, sample
        self.c_out, self.base_out, _ = layout.space(out_dims)
        self.c_in, self.base_in, _ = layout.space(in_dims)
        self.scale = scale
        self.gauss = None if scale is None else GaussianMatrix(key, self.c_in, self.c_out,
                                                                self.base_out / self.base_in, gen, dtype)
        self.updates: list = []
        self.step_updates: list[list] = []        # per update: the FiniteRank terms it added
        self.pairs: list = []                     # this step's (D, X) gradient factors, column series
        self.history: list = []                   # per step: its list of (D, X)
        # the transform's update in the limit (`tp.limits`) and its own state term, if any (Adam's)
        self.rule = None if hyper.transform is None else hyper.transform.limit_rule()
        self.own = None if self.rule is None else self.rule.grown_state(self)
        if self.own is not None:
            self.updates.append(self.own)

    def act(self, x: Series, transpose: bool) -> Series:
        """W x (or W^T x) for x a series of (coords, columns) arrays."""
        out = Series()
        if self.gauss is not None:
            for e, t in x.terms.items():
                z, par = (self.gauss.apply_t if transpose else self.gauss.apply)(t.coef, t.parity)
                out.add_term(e + self.scale.exp, z * self.scale.coef, par)
        for u in self.updates:
            out = out + u.apply(x, transpose)
        return out.prune()

    def step(self, t: int) -> list:
        """Apply update t (1-based) from the gradient factors recorded since the last step."""
        self.history.append(self.pairs)
        self.pairs = []
        added = self.rule.grown_step(self, t)
        self.updates.extend(added)
        self.step_updates.append(added)
        return added

    def step_rms(self, t: int):
        """(exponent, RMS coefficient) of the effective weight's change at update t."""
        return self.rule.grown_rms(self, t)


class LimitModel:
    """An engine graph trained in the infinite-width limit (see module docstring).

    ``base``: base size per dim (sizes are base * r^width_exponent, as `Shape`); ``base_depth``: blocks per
    stream; ``ratios``: other axes' ratios (depth, ...), width is the limit's variable. ``virtual``:
    particles per unit of base size of a growing dim; ``sample``: coordinate sample for Adam's
    entrywise updates."""

    def __init__(self, graph: Graph, derivation, rules, optimizer, base: dict, base_depth: dict | None = None,
                 ratios: dict | None = None, *, base_lr: float = 1e-2, base_eps: float | None = 1e-12,
                 betas=(0.9, 0.99), momentum: float | None = None, virtual: int = 64, sample: int = 1024, seed: int = 0,
                 dtype=torch.float64, fluctuations: bool = True):
        self.graph, self.rules, self.optimizer = graph, rules, optimizer
        self.layout = Layout(graph, base, virtual)
        self.ratios = {k: float(v) for k, v in (ratios or {}).items() if k != "width"}
        self.base_depth = dict(base_depth or {})
        self.dtype, self.sample = dtype, sample
        self.gen = torch.Generator().manual_seed(seed)
        self.betas = betas
        self.shape = Shape(self.layout.base, _Ones({**self.ratios, "width": 1.0}), self.base_depth)
        self.blocks = roles.blocks(graph)
        self.in_block = {op: s for s, block in self.blocks.items() for op in block.ops}
        self.factors = {name: to_scalar(m, self.ratios) for name, m in derivation.factors.items()}
        self.hyper = {}
        geometry = param_geometry(graph)
        self.init: dict[str, Scalar | None] = {}     # effective weight's init scale (multiplier folded in)
        for name, p in graph.params.items():
            r = rules[name]
            if not p.trainable:             # frozen: kept at its init, never stepped (`step`)
                self.hyper[name] = Hyper(None, None, None, to_scalar(r.multiplier, self.ratios), betas)
            else:
                lr = Scalar(base_lr) * to_scalar(r.lr, self.ratios)
                eps = None if (base_eps is None or r.eps is None) else Scalar(base_eps) * to_scalar(r.eps, self.ratios)
                self.hyper[name] = Hyper(transform_of(optimizer, p, geometry[name], momentum), lr, eps,
                                         to_scalar(r.multiplier, self.ratios), betas)
            self.init[name] = None if r.init_std is None else to_scalar(r.init_std, self.ratios) * self.hyper[name].mult
        # the executor's context at the base shape (growing dims at their virtual size); factors and multipliers
        # are 1 there because the limit applies them as series scalars (their exponents in r)
        self.ctx = ops.Context(size=self.layout.vsize, base_size=lambda d: self.layout.base[d.name],
                               factor=lambda op: 1.0, init_scale=self._init_coef, multiplier=lambda op: 1.0,
                               base_residuals=self._base_residuals, base_std={})
        self._symmetry: dict[Op, tuple] = {}
        self.params: dict[str, object] = {}
        self.state: dict[str, dict] = {}
        for op in graph.ops:
            if op.param is None:
                continue
            for layer in range(self._copies(op)):
                key = f"{op.param.name}__{layer}"
                if key not in self.params:
                    self.params[key] = self._init(op, key)
                    transform = self.hyper[op.param.name].transform
                    self.state[key] = {} if transform is None else transform.limit_rule().new_state()
        self.tape = Tape(self.layout, dtype, fluctuations)
        self.fluctuations: dict = {}
        self._fluct_step = 0
        self.init_values: dict = {}
        self.param_init = {k: p.value for k, p in self.params.items() if isinstance(p, Node)}

    # ----- setup ----------------------------------------------------------------------------
    def blocks_of(self, stream: str) -> int:
        """Blocks of a stream: its base depth scaled by its own depth axis (`Shape.blocks`)."""
        return self.shape.blocks(self.graph, stream)

    def _copies(self, op: Op) -> int:
        return self.blocks_of(self.in_block[op]) if op in self.in_block else 1

    def _init_coef(self, op: Op) -> float | None:
        init = self.init[op.param.name]
        return None if init is None else init.coef

    def _base_residuals(self, op: Op) -> int:
        stream = self.in_block[op]
        return self.blocks[stream].residuals * self.base_depth[stream]

    def _init(self, op: Op, key: str):
        p, h, init = op.param, self.hyper[op.param.name], self.init[op.param.name]
        shape = tuple(self.layout.vsize(d) for d in p.shape)
        axes = tuple(p.shape)
        grows_out = any(self.layout.grows(d) for d in p.out_dims)
        grows_in = any(self.layout.grows(d) for d in p.in_dims)
        if of(op).applies_matrix and grows_out and grows_in:
            scale = None
            if init is not None:     # relative to entries 1/sqrt(fan-in): weight_std r^e x sqrt(base_in r)
                _, base_in, _ = self.layout.space(p.in_dims)
                scale = Scalar(weight_std(op, self.ctx) * math.sqrt(base_in), init.exp + Fraction(1, 2))
            return GrownMatrix(key, self.layout, p.out_dims, p.in_dims, scale, h, self.gen, self.dtype, self.sample)
        if init is None:
            return Node(Series(), axes, shape, key)
        seed = int(torch.randint(0, 2 ** 62, (1,), generator=self.gen))
        value, again = (self._draw(op, shape, init.coef, s) for s in (seed, seed + 1))
        if not bool(torch.any(value != 0)):
            return Node(Series(), axes, shape, key)
        parity = {} if torch.equal(value, again) else source(key)   # a random init is a parity source
        return Node(Series.of(value, init.exp, parity), axes, shape, key)

    def _draw(self, op: Op, shape: tuple, scale: float, seed: int) -> torch.Tensor:
        """The parameter's init as the executor draws it (`Primitive.init`), at the virtual shape."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return of(op).init(op, list(shape), scale, self.ctx).to(self.dtype)

    def factor(self, op: Op) -> Scalar:
        """The op's fused multiplier: fixed, or derived times its base value (`Primitive.base_factor`)."""
        fixed = op.attrs.get("factor")
        if fixed is not None:
            return to_scalar(fixed, self.ratios)
        s = self.factors[op.output.name]
        return Scalar(of(op).base_factor(op, s.coef, self.ctx), s.exp)

    # ----- forward ----------------------------------------------------------------------------
    def _key(self, t: Tensor, layer: int, block: str | None) -> tuple:
        op = t.producer
        if op is not None and of(op).stream_role == "start" and t.name in self.blocks:
            last = self.blocks[t.name].output.name
            if block == t.name:
                return (t.name, 0) if layer == 0 else (last, layer - 1)
            return (last, self.blocks_of(t.name) - 1)
        if op is not None and op in self.in_block:
            stream = self.in_block[op]
            return (t.name, layer) if block == stream else (t.name, self.blocks_of(stream) - 1)
        return (t.name, 0)

    def forward(self, tokens: torch.Tensor, step: int = 0, inputs: dict | None = None) -> dict:
        """One forward pass on the tape; returns {(tensor, layer): Node}. Graph inputs are built by their
        encoding (`torch_ops.ENCODINGS`) from ``tokens`` (batch, positions), or given in ``inputs`` (name ->
        (batch, positions, *dims)), as `GraphModel.forward`."""
        self.tape.clear()
        self.batch, self.positions = tokens.shape
        values: dict[tuple, Node] = {}
        given = dict(inputs or {})
        for t in self.graph.tensors.values():
            if t.producer is not None:
                continue
            if any(self.layout.grows(d) for d in t.dims):
                raise NotImplementedError(f"input {t.name!r} has a width-growing dim")
            if t.name in given:
                x = given[t.name]
            else:
                build = ops.ENCODINGS[t.encoding].build
                if build is None:
                    raise ValueError(f"input {t.name!r} is {t.encoding}: pass it as inputs={{{t.name!r}: tensor}}")
                x = build(tokens, self.layout.base[t.dims[0].name])
            x = x.to(self.dtype)
            values[(t.name, 0)] = Node(Series.of(x), ("B", "P") + t.dims, tuple(x.shape), t.name)
        done = set()
        self._fluct_step = step
        for op in self.graph.ops:
            if op in done:
                continue
            if op in self.in_block:
                stream = self.in_block[op]
                block = self.blocks[stream].ops
                for layer in range(self.blocks_of(stream)):
                    for bop in block:
                        self._run(bop, values, layer, stream)
                done.update(block)
            else:
                self._run(op, values, 0, None)
        self.values = values
        return values

    # ----- what a primitive's `limit` uses ---------------------------------------------------------------
    @property
    def at_init(self) -> bool:
        """Whether this forward pass is at init (step 0), where fluctuations are recorded."""
        return self._fluct_step == 0

    def param(self, op: Op, layer: int):
        """The op's parameter in this layer (a tape node, or a `GrownMatrix`)."""
        return self.params[f"{op.param.name}__{layer if op in self.in_block else 0}"]

    @staticmethod
    def is_grown(w) -> bool:
        return isinstance(w, GrownMatrix)

    def act_axes(self, dims) -> tuple:
        return ("B", "P") + tuple(dims)

    def fn(self, op: Op):
        """The op's computation on arrays, as the executor runs it (`Primitive.run`), at factor 1:
        fn(*inputs) without a parameter, fn(input, w) with one."""
        run = of(op).run
        if op.param is None:
            return lambda *xs: run(op, list(xs), None, self.ctx)
        return lambda x, w: run(op, [x], w, self.ctx)

    def smooth(self, fn, op: Op, x: Node, axes, name: str, shift=0) -> Node:
        """A single-input smooth map, its degree and oddness probed once per op (`symmetry`)."""
        if op not in self._symmetry:
            self._symmetry[op] = symmetry(fn, x.shape, self.dtype)
        degree, odd = self._symmetry[op]
        return self.tape.smooth(fn, [x], [degree], axes, shift=shift, odd=odd, name=name)

    def _run(self, op: Op, values: dict, layer: int, block: str | None) -> None:
        primitive = of(op)
        if not primitive.executed:
            raise NotImplementedError(f"op kind {op.kind!r} is not executed (its primitive has no `run`)")
        xs = [values[self._key(t, layer, block)] for t in op.inputs]
        out = primitive.limit(op, self, xs, layer, f"{op.output.name}@{layer}")
        key = (op.output.name, layer)
        if self._fluct_step == 0:
            self.init_values[key] = out.value
            self._carry_fluctuation(op, xs, out, layer)
        else:
            mark_init(out.value, self.init_values.get(key))
        values[key] = out

    def _carry_fluctuation(self, op: Op, xs, out: Node, layer: int) -> None:
        """An op linear in a tensor whose LLN limit is zero at init carries its fluctuation
        (`Primitive.limit_fluctuation`)."""
        if not out.value.is_zero:
            return
        src = f"{op.inputs[0].name}@{self._key(op.inputs[0], layer, self.in_block.get(op))[1]}"
        if src not in self.fluctuations:
            return
        carried = of(op).limit_fluctuation(op, self, layer, *self.fluctuations[src])
        if carried is not None:
            self.fluctuations[out.name] = carried

    def moment_fluctuation(self, fn, a: Series, b: Series, summed) -> tuple | None:
        """At init, a moment ``fn(a, b)`` over growing dims whose LLN limit is exactly zero (odd integrand)
        fluctuates by r^-1/2: (1/sqrt n) sum_j a_j b_j -> N(0, base * E[a^2 b^2]) per output entry
        (independent coordinates). (exponent, RMS coefficient) of its leading order."""
        coef, power = self.layout.sum_factor(summed)
        best = None
        for ea, ta in a.terms.items():
            for eb, tb in b.terms.items():
                e = ea + eb + Fraction(power, 2)
                if best is None or e > best[0]:
                    best = (e, (fn(ta.coef ** 2, tb.coef ** 2) * coef).mean().sqrt().item())
        return best

    def grown(self, w: GrownMatrix, x: Node, transpose: bool, out_dims, axes, name) -> Node:
        """W x (or W^T x) of a weight whose two sides grow, recording its gradient factors for the update."""
        m = self.batch * self.positions
        cols = x.value.map(lambda c: c.reshape(m, -1).T)
        out_shape = (self.batch, self.positions) + tuple(self.layout.vsize(d) for d in out_dims)
        value = w.act(cols, transpose).map(lambda c: c.T.reshape(out_shape))
        node = Node(value, axes, out_shape, name)
        x_lead = cols.leading()

        def vjp(g: Series):
            g_cols = g.map(lambda c: c.reshape(m, -1).T)
            w.pairs.append((x_lead, g_cols) if transpose else (g_cols, x_lead))
            back = w.act(g_cols, not transpose)
            return [back.map(lambda c: c.T.reshape(x.shape))]
        return self.tape.record(node, [x], vjp)

    # ----- loss, backward, update ----------------------------------------------------------------
    def backward(self, targets: torch.Tensor) -> None:
        for t in self.graph.loss_inputs:
            key = (t.name, self._final_layer(t))
            node = self.values[key]
            lead = node.value.lead
            if lead is not None and lead > 0:
                raise RuntimeError(f"logits {t.name} grow like r^{lead}")
            base = node.value.coef(0)
            base = node.zeros(self.dtype) if base is None else base
            par = node.value.terms[Fraction(0)].parity if base is not None and Fraction(0) in node.value.terms else {}
            grad = (torch.softmax(base, -1) - F.one_hot(targets, base.shape[-1]).to(self.dtype)) / targets.numel()
            self.tape.backward([(node, Series.of(grad, 0, par_generic(par)))])

    def _final_layer(self, t: Tensor) -> int:
        return self._key(t, 0, None)[1]

    def step(self, t: int) -> dict:
        """Apply update t to every parameter; returns {key: (exponent, RMS coefficient) of the change}."""
        sizes = {}
        for key, p in self.params.items():
            if self.hyper[key.rsplit("__", 1)[0]].transform is None:
                if isinstance(p, GrownMatrix):
                    p.pairs = []
                else:
                    p.grad = None
                sizes[key] = None
            elif isinstance(p, GrownMatrix):
                p.step(t)
                sizes[key] = p.step_rms(t)
            else:
                sizes[key] = self._step_explicit(key, p, t)
        return sizes

    def _step_explicit(self, key: str, node: Node, t: int):
        name = key.rsplit("__", 1)[0]
        h, st = self.hyper[name], self.state[key]
        g = node.grad if node.grad is not None else Series()
        node.grad = None
        delta = h.transform.limit_rule().explicit_step(self, key, node, g, t, h, st)
        node.value = (node.value + delta).prune()
        mark_init(node.value, self.param_init.get(key))
        if delta.is_zero:
            return None
        return delta.lead, delta.terms[delta.lead].coef.pow(2).mean().sqrt().item()

    # ----- training --------------------------------------------------------------------------------
    def train(self, tokens: torch.Tensor, targets: torch.Tensor, steps: int, inputs: dict | None = None) -> Trace:
        trace = Trace()
        self.fluctuations = trace.fluctuations
        for t in range(steps + 1):
            values = self.forward(tokens, step=t, inputs=inputs)
            trace.values.append({k: v.value for k, v in values.items()})
            if t == steps:
                break
            self.backward(targets)
            trace.grads.append({k: v.grad for k, v in values.items() if v.grad is not None})
            trace.updates.append(self.step(t + 1))
            for v in values.values():
                v.grad = None
        self.tape.clear()
        return trace
