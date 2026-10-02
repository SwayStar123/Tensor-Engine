"""Train an engine graph in the infinite-width limit (Tensor Programs), under the engine's rules.

`LimitModel` runs the network `torch_model.GraphModel` runs (cross-entropy loss, `EngineOptimizer`'s
Adam / Muon / SGD with the engine's per-parameter lr and eps), but every tensor is a `Series` in the
width ratio r: the exact limit of (tensor / r^e) for each order e, sampled over particles. Matrices
whose two sides grow are never materialised: their init part is a `GaussianMatrix` (NETSOR-transpose),
their updates finite-rank or entrywise (`updates.py`). Everything else (embeddings, heads, gains,
biases) is an explicit series of arrays.

What the network *is* comes from the executor's single sources, not from this module: each op's
computation on arrays, its parameter's init and its base constants (`torch_ops.EXECUTIONS`), the
inputs' encodings (`torch_ops.ENCODINGS`), the repeated blocks (`roles.blocks`) and each stream's
block count (`torch_model.Shape.blocks`). What is specific to the limit stays here: which series
operation an op kind is (a moment over growing dims, a smooth map expanded in r, a fixed linear map,
a sum), Gaussian conditioning, parities and the update terms. Two properties of a smooth map, being
odd and its degree of positive homogeneity, are probed numerically on the registry's function.

Scope and approximations (each one says where a mismatch with finite width could come from):
* width -> infinity at fixed batch, positions, depth and number of steps (TP's limit);
* backward passes and updates use leading orders (the limit of the gradient and of the update);
* moments are their LLN limits; their r^-1/2 fluctuations are dropped. At init a moment whose LLN
  limit is exactly zero (e.g. the logits of a muP head) is reported with its fluctuation in
  `Trace.fluctuations` (exact at init: coordinates are i.i.d. there);
* entrywise updates (Adam) integrate over a fixed sample of coordinates (`sample`);
* a random init (one that differs between two seeds) is assumed sign-symmetric: it is a parity
  source (true of the registry's Gaussian inits).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable

import torch
import torch.nn.functional as F

from .. import roles
from ..param_geometry import param_geometry
from .. import torch_ops as ops
from ..calculus import Elementwise, Identity, Orthogonal, Transform
from ..exponents import Envelope, Mono
from ..graph import Graph, Op, Tensor
from ..torch_model import Shape
from .gaussian import GaussianMatrix
from .series import Scalar, Series, par_generic, par_merge, source
from .tape import Layout, Node, Tape
from .updates import AdamPairs, FiniteRank, Hyper, adam_direction, leading_common, muon_core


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


def transform_of(optimizer, param, geometry) -> Transform:
    """The transform `EngineOptimizer` runs on this parameter (its ``geometry``) under the engine descriptor
    (unconstrained: the limit has no manifolds), checked to have an update rule in the limit (`limit_rule`)."""
    if optimizer.manifold_for(param, geometry) is not None:
        raise NotImplementedError(f"limit of {optimizer.name}: {param.name} is on a manifold")
    transform = optimizer.transform_for(param, geometry)
    limit_rule(transform)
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
        self.key, self.hyper = key, hyper
        self.c_out, self.base_out, _ = layout.space(out_dims)
        self.c_in, self.base_in, _ = layout.space(in_dims)
        self.scale = scale
        self.gauss = None if scale is None else GaussianMatrix(key, self.c_in, self.c_out,
                                                                self.base_out / self.base_in, gen, dtype)
        self.updates: list = []
        self.step_updates: list[list] = []        # per update: the FiniteRank terms it added
        self.pairs: list = []                     # this step's (D, X) gradient factors, column series
        self.history: list = []                   # per step: its list of (D, X)
        self.rule = None if hyper.transform is None else limit_rule(hyper.transform)
        self.adam = AdamPairs(self.c_in, self.c_out, self.base_in, self.base_out, hyper, sample, gen) \
            if self.rule is not None and self.rule.entrywise else None
        if self.adam is not None:
            self.updates.append(self.adam)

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
        if self.rule.entrywise:
            self.adam.add_step(leading_common(self.history[-1]))
            added = []
        else:
            added = self.rule.grown(self, t)
        self.updates.extend(added)
        self.step_updates.append(added)
        return added

    def step_rms(self, t: int):
        """(exponent, RMS coefficient) of the effective weight's change at update t."""
        if self.rule.entrywise:
            return self._adam_step(t)
        terms = [u.entry_rms() for u in self.step_updates[t - 1]]
        terms = [x for x in terms if x is not None]
        if not terms:
            return None
        top = max(e for e, _ in terms)
        # SGD with momentum: one term per earlier gradient; their sum's RMS from the combined Gram
        us = [u for u in self.step_updates[t - 1] if u.entry_rms() is not None and u.entry_rms()[0] == top]
        d = torch.cat([u.d.terms[u.d.lead].coef for u in us], 1)
        x = torch.cat([u.x.terms[u.x.lead].coef for u in us], 1)
        k = torch.block_diag(*[u.k for u in us])
        a, b = d.T @ d / d.shape[0], x.T @ x / x.shape[0]
        return top, torch.trace(k.T @ a @ k @ b).clamp_min(0).item() ** 0.5

    def _adam_step(self, t: int):
        ad = self.adam
        rows, cols = ad.rows[:256], ad.cols[:256]
        gs, exps = [], []
        for h in ad.hist[:t]:
            if h is None:
                gs.append(None)
                exps.append(None)
            else:
                gs.append(h[0][rows] @ h[1][cols].T)
                exps.append(h[2])
        psi = adam_direction(gs, exps, self.hyper.betas, ad._stored_eps())[t - 1]
        if psi is None:
            return None
        return ad.exp, abs(self.hyper.lr.coef * self.hyper.mult.coef) * psi.pow(2).mean().sqrt().item()


class LimitModel:
    """An engine graph trained in the infinite-width limit (see module docstring).

    ``base``: base size per dim (sizes are base * r^width_exponent, as `Shape`); ``base_depth``: blocks per
    stream; ``ratios``: other axes' ratios (depth, ...), width is the limit's variable. ``virtual``:
    particles per unit of base size of a growing dim; ``sample``: coordinate sample for Adam's
    entrywise updates."""

    def __init__(self, graph: Graph, derivation, rules, optimizer, base: dict, base_depth: dict | None = None,
                 ratios: dict | None = None, *, base_lr: float = 1e-2, base_eps: float | None = 1e-12,
                 betas=(0.9, 0.99), momentum: float = 0.95, virtual: int = 64, sample: int = 1024, seed: int = 0,
                 dtype=torch.float64):
        self.graph, self.rules, self.optimizer = graph, rules, optimizer
        self.layout = Layout(graph, base, virtual)
        self.ratios = {k: float(v) for k, v in (ratios or {}).items() if k != "width"}
        self.base_depth = dict(base_depth or {})
        self.dtype, self.sample = dtype, sample
        self.gen = torch.Generator().manual_seed(seed)
        self.betas, self.momentum = betas, momentum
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
                self.hyper[name] = Hyper(None, None, None, to_scalar(r.multiplier, self.ratios), betas, momentum)
            else:
                lr = Scalar(base_lr) * to_scalar(r.lr, self.ratios)
                eps = None if (base_eps is None or r.eps is None) else Scalar(base_eps) * to_scalar(r.eps, self.ratios)
                self.hyper[name] = Hyper(transform_of(optimizer, p, geometry[name]), lr, eps,
                                         to_scalar(r.multiplier, self.ratios), betas, momentum)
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
                    self.state[key] = {"t": 0, "m": None, "hist": [], "exps": [], "par": None}
        self.tape = Tape(self.layout, dtype)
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
        if op.kind == "linear" and grows_out and grows_in:
            scale = None
            if init is not None:     # relative to entries 1/sqrt(fan-in): weight_std r^e x sqrt(base_in r)
                _, base_in, _ = self.layout.space(p.in_dims)
                scale = Scalar(ops.weight_std(op, self.ctx) * math.sqrt(base_in), init.exp + Fraction(1, 2))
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
        """The parameter's init as the executor draws it (`Execution.init`), at the virtual shape."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return ops.execution(op).init(op, list(shape), scale, self.ctx).to(self.dtype)

    def factor(self, op: Op) -> Scalar:
        """The op's fused multiplier: fixed, or derived times its base value (`Execution.base_factor`)."""
        fixed = op.attrs.get("factor")
        if fixed is not None:
            return to_scalar(fixed, self.ratios)
        s = self.factors[op.output.name]
        return Scalar(ops.execution(op).base_factor(op, s.coef, self.ctx), s.exp)

    # ----- forward ----------------------------------------------------------------------------
    def _key(self, t: Tensor, layer: int, block: str | None) -> tuple:
        op = t.producer
        if op is not None and op.kind == "stream" and t.name in self.blocks:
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

    def _param(self, op: Op, layer: int):
        return self.params[f"{op.param.name}__{layer if op in self.in_block else 0}"]

    def _act_axes(self, dims) -> tuple:
        return ("B", "P") + tuple(dims)

    def _fn(self, op: Op):
        """The op's computation on arrays, as the executor runs it (`torch_ops.EXECUTIONS`), at factor 1:
        fn(*inputs) without a parameter, fn(input, w) with one."""
        if op.param is None:
            return lambda *xs: ops.run(op, list(xs), None, self.ctx)
        return lambda x, w: ops.run(op, [x], w, self.ctx)

    def _smooth(self, fn, op: Op, x: Node, axes, name: str, shift=0) -> Node:
        """A single-input smooth map, its degree and oddness probed once per op (`symmetry`)."""
        if op not in self._symmetry:
            self._symmetry[op] = symmetry(fn, x.shape, self.dtype)
        degree, odd = self._symmetry[op]
        return self.tape.smooth(fn, [x], [degree], axes, shift=shift, odd=odd, name=name)

    def _run(self, op: Op, values: dict, layer: int, block: str | None) -> None:
        if ops.execution(op).run is None:
            raise NotImplementedError(f"op kind {op.kind!r} is not executed (torch_ops.EXECUTIONS)")
        xs = [values[self._key(t, layer, block)] for t in op.inputs]
        tp, k, name = self.tape, op.kind, f"{op.output.name}@{layer}"
        axes = self._act_axes(op.output.dims)
        fn = self._fn(op)
        # which series operation each kind is (the limit's own knowledge); the arrays' computation is fn
        if k == "linear":
            out = self._linear(op, xs[0], layer, name)
            f = self.factor(op)
            if (f.coef, f.exp) != (1.0, 0):
                out = tp.scale(out, f, name)
                if self._fluct_step == 0 and name in self.fluctuations:     # once: forward runs at every step
                    e, c = self.fluctuations[name]
                    self.fluctuations[name] = (e + f.exp, c * abs(f.coef))
        elif k in ("bias", "add"):                      # sums
            other = self._param(op, layer) if k == "bias" else xs[1]
            out = tp.add(xs[0], other, name)
        elif k in ("act", "softmax"):
            out = self._smooth(fn, op, xs[0], axes if k == "act" else xs[0].axes, name)
        elif k == "norm":
            out = self._norm(op, xs[0], layer, axes, name)
        elif k == "gain":
            out = tp.bilinear(fn, xs[0], self._param(op, layer), axes, name=name)
        elif k in ("mul", "attend"):
            out = tp.bilinear(fn, xs[0], xs[1], axes, name=name)
        elif k == "scale":
            out = tp.scale(xs[0], self.factor(op), name)
        elif k in ("reshape", "rope"):                  # fixed linear maps
            out = tp.linear_map(xs[0], fn, axes, name)
        elif k == "contract":
            out = self._contract(op, xs, name)
        elif k == "stream":
            out = xs[0]
        elif k == "residual":
            out = self._residual(op, xs, layer, axes, name)
        else:
            raise NotImplementedError(f"limit of op kind {k!r}")
        key = (op.output.name, layer)
        if self._fluct_step == 0:
            self.init_values[key] = out.value
            self._carry_fluctuation(op, xs, out, layer)
        else:
            mark_init(out.value, self.init_values.get(key))
        values[key] = out

    def _carry_fluctuation(self, op: Op, xs, out: Node, layer: int) -> None:
        """An op linear in a tensor whose LLN limit is zero at init carries its fluctuation (gains, biases,
        fixed scales, reshapes, norms with a deterministic gain over fixed dims are not needed)."""
        if not out.value.is_zero or op.kind not in ("gain", "bias", "scale", "reshape", "rope", "stream"):
            return
        src = f"{op.inputs[0].name}@{self._key(op.inputs[0], layer, self.in_block.get(op))[1]}"
        if src not in self.fluctuations:
            return
        e, c = self.fluctuations[src]
        if op.kind == "gain":
            w = self._param(op, layer).value
            if w.is_zero:
                return
            e, c = e + w.lead, c * w.terms[w.lead].coef.abs().mean().item()
        elif op.kind == "scale":
            f = self.factor(op)
            e, c = e + f.exp, c * abs(f.coef)
        self.fluctuations[out.name] = (e, c)

    def _linear(self, op: Op, x: Node, layer: int, name: str) -> Node:
        p = op.param
        transpose = bool(op.attrs.get("transpose"))
        out_dims, in_dims = (p.in_dims, p.out_dims) if transpose else (p.out_dims, p.in_dims)
        axes = self._act_axes(out_dims)
        w = self._param(op, layer)
        if isinstance(w, GrownMatrix):
            return self._grown(w, x, transpose, out_dims, axes, name)
        summed = tuple(d for d in in_dims if self.layout.grows(d))
        fn = self._fn(op)

        def moment(ww, xx):
            return fn(xx, ww)
        node = self.tape.bilinear(moment, w, x, axes, moment=summed, name=name)
        if summed and self._fluct_step == 0 and node.value.is_zero:
            out = self._moment_fluctuation(moment, w.value, x.value, summed)
            if out is not None:
                self.fluctuations[node.name] = out
        return node

    def _moment_fluctuation(self, fn, a: Series, b: Series, summed) -> tuple | None:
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

    def _grown(self, w: GrownMatrix, x: Node, transpose: bool, out_dims, axes, name) -> Node:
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

    def _norm(self, op: Op, x: Node, layer: int, axes, name) -> Node:
        """The normalisation (the executor's, without its gain), then the gain as a product. An L2 norm
        over growing dims divides by a sum over them: true sum = r^power x coef x the particles' sum."""
        def normalise(a):
            return ops.run(op, [a], None, self.ctx)
        grows = [d for d in op.attrs["over"] if self.layout.grows(d)]
        if op.attrs.get("norm_kind", "rms") == "l2" and grows:
            coef, power = self.layout.sum_factor(grows)
            out = self._smooth(lambda a: normalise(a) / math.sqrt(coef), op, x, axes, name,
                               shift=Fraction(-power, 2))
        else:
            out = self._smooth(normalise, op, x, axes, name)
        if op.param is not None:
            out = self.tape.bilinear(ops.gain, out, self._param(op, layer), axes, name=name)
        return out

    def _contract(self, op: Op, xs, name) -> Node:
        a, b = xs
        axes = ("B", "P", "K") + tuple(op.output.dims)
        grows = tuple(d for d in op.attrs["over"] if self.layout.grows(d))
        fn = self._fn(op)
        node = self.tape.bilinear(fn, a, b, axes, moment=grows, name=name)
        f = self.factor(op)
        if grows and self._fluct_step == 0 and node.value.is_zero:
            best = self._moment_fluctuation(fn, a.value, b.value, grows)
            if best is not None:
                self.fluctuations[name] = (best[0] + f.exp, best[1] * abs(f.coef))
        return self.tape.scale(node, f, name) if (f.coef, f.exp) != (1.0, 0) else node

    def _residual(self, op: Op, xs, layer: int, axes, name) -> Node:
        """x + f branch, or nGPT's h = x + f step (branch - x) renormalised as the executor does (its
        `normalized_residual` with a zero step leaves h unchanged before renormalising)."""
        x, branch = xs
        f = self.factor(op)
        if not op.attrs.get("normalized"):
            return self.tape.add(x, self.tape.scale(branch, f), name)
        step = self._param(op, layer)
        diff = self.tape.add(branch, self.tape.scale(x, Scalar(-1.0)))
        moved = self.tape.scale(self.tape.bilinear(ops.gain, diff, step, axes), f)
        h = self.tape.add(x, moved)
        zero, n_over = torch.zeros((), dtype=self.dtype), len(op.output.dims)
        return self._smooth(lambda a: ops.normalized_residual(a, a, zero, n_over=n_over), op, h, axes, name)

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
        delta = limit_rule(h.transform).explicit(self, key, node, g, t, h, st)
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


# ----- update rules in the limit, by transform class ---------------------------------------------------------
# Validation tooling, not engine logic: the limit computes the infinite-width updates of these transforms only
# (finite-rank SGD and Muon, entrywise Adam; `updates.py`). Each entry is that transform's update in the limit; a
# transform without one is not supported here.

@dataclass(frozen=True)
class LimitRule:
    """``supports``: which instances of the class it covers; ``entrywise``: a grown matrix's update is entrywise in
    the gradient history (`AdamPairs`), else ``grown(matrix, t)`` returns its finite-rank terms; ``explicit(model,
    key, node, g, t, hyper, state)``: the change of an explicitly stored parameter (at most one growing side)."""
    supports: Callable[[Transform], bool]
    entrywise: bool
    grown: Callable | None
    explicit: Callable


def _grown_sgd(m: GrownMatrix, t: int) -> list:
    h, added = m.hyper, []
    b1 = h.betas[0]
    for s, pairs in enumerate(m.history, start=1):
        c = -h.lr.coef * h.mult.coef ** 2 * b1 ** (t - s)
        for d, x in pairs:
            k = torch.eye(d.terms[d.lead].coef.shape[1], dtype=d.terms[d.lead].coef.dtype) * c \
                if not d.is_zero else None
            if k is not None and not x.is_zero:
                added.append(FiniteRank(d, x, k, h.lr.exp + 2 * h.mult.exp, m.base_in, m.base_out))
    return added


def _grown_muon(m: GrownMatrix, t: int) -> list:
    h = m.hyper
    per_step = [leading_common(p) for p in m.history]
    live = [(s, f) for s, f in enumerate(per_step, start=1) if f is not None]
    if not live:
        return []
    top = max(f[2] + f[3] for _, f in live)
    live = [(s, f) for s, f in live if f[2] + f[3] == top]
    ds = torch.cat([f[0] for _, f in live], 1)
    xs = torch.cat([f[1] for _, f in live], 1)
    coefs = torch.cat([torch.full((f[0].shape[1],), (1.0 if s == t else 0.0) + h.momentum ** (t - s + 1),
                                  dtype=ds.dtype) for s, f in live])
    e_d, e_x = live[0][1][2], live[0][1][3]
    pd, px = live[0][1][4], live[0][1][5]
    eps = None if h.eps is None else Scalar(h.eps.coef / h.mult.coef, h.eps.exp - h.mult.exp)
    k, k_exp = muon_core(ds, xs, e_d, e_x, coefs, m.base_in, m.base_out, 1, 1, eps)
    return [FiniteRank(Series.of(ds, e_d, pd), Series.of(xs, e_x, px), -h.lr.coef * h.mult.coef * k,
                       h.lr.exp + h.mult.exp + k_exp, m.base_in, m.base_out)]


def _explicit_sgd(model: LimitModel, key: str, node: Node, g: Series, t: int, h: Hyper, st: dict) -> Series:
    m = g if st["m"] is None else st["m"].scale(h.betas[0]) + g
    st["m"] = m
    return m.scale(-h.lr.coef * h.mult.coef ** 2, h.lr.exp + 2 * h.mult.exp)


def _explicit_adam(model: LimitModel, key: str, node: Node, g: Series, t: int, h: Hyper, st: dict) -> Series:
    lead = g.lead
    st["hist"].append(None if lead is None else g.terms[lead].coef)
    st["exps"].append(lead)
    if lead is not None:
        par = g.terms[lead].parity
        st["par"] = par if st["par"] is None else par_merge(st["par"], par)
    eps = None if h.eps is None else Scalar(h.eps.coef / h.mult.coef, h.eps.exp - h.mult.exp)
    psi = adam_direction(st["hist"], st["exps"], h.betas, eps)[-1]
    return Series() if psi is None else Series.of(psi * (-h.lr.coef * h.mult.coef), h.lr.exp + h.mult.exp,
                                                  st["par"] or {})


def _explicit_muon(model: LimitModel, key: str, node: Node, g: Series, t: int, h: Hyper, st: dict) -> Series:
    """Muon on a weight with at most one growing side: Nesterov momentum, then the quintic iteration
    through the Gram matrix of the fixed side (a moment over the growing side)."""
    m = g if st["m"] is None else st["m"].scale(h.momentum) + g
    st["m"] = m
    u = (g + m.scale(h.momentum)).prune()
    if u.is_zero:
        return Series()
    e = u.lead
    term = u.terms[e]
    p = model.graph.params[key.rsplit("__", 1)[0]]
    rows = math.prod(model.layout.vsize(d) for d in p.out_dims)
    mat = term.coef.reshape(rows, -1)
    eps = None if h.eps is None else Scalar(h.eps.coef / h.mult.coef, h.eps.exp - h.mult.exp)
    grows_out = any(model.layout.grows(d) for d in p.out_dims)
    grows_in = any(model.layout.grows(d) for d in p.in_dims)
    if grows_out:
        _, base_out, _ = model.layout.space(p.out_dims)
        eye = torch.eye(mat.shape[1], dtype=mat.dtype)
        k, k_exp = muon_core(mat, eye, e, Fraction(0), torch.ones(mat.shape[1], dtype=mat.dtype), 1.0, base_out,
                             0, 1, eps)
        orth = mat @ k
    elif grows_in:
        _, base_in, _ = model.layout.space(p.in_dims)
        eye = torch.eye(mat.shape[0], dtype=mat.dtype)
        k, k_exp = muon_core(eye, mat.T, Fraction(0), e, torch.ones(mat.shape[0], dtype=mat.dtype), base_in, 1.0,
                             1, 0, eps)
        orth = k @ mat
    else:
        from ..newton_schulz import orthogonalise
        orth, k_exp = orthogonalise(mat, eps=0.0 if eps is None else eps.coef), -e
    return Series.of(orth.reshape(term.coef.shape) * (-h.lr.coef * h.mult.coef), h.lr.exp + h.mult.exp + e + k_exp,
                     term.parity)


LIMIT_RULES: dict[type, LimitRule] = {
    Identity: LimitRule(lambda t: True, False, _grown_sgd, _explicit_sgd),
    Elementwise: LimitRule(lambda t: t.damped and t.power == 1, True, None, _explicit_adam),
    Orthogonal: LimitRule(lambda t: True, False, _grown_muon, _explicit_muon),
}


def limit_rule(transform: Transform) -> LimitRule:
    rule = LIMIT_RULES.get(type(transform))
    if rule is None or not rule.supports(transform):
        raise NotImplementedError(f"limit of transform {transform}: no update rule in the limit (`LIMIT_RULES`)")
    return rule
