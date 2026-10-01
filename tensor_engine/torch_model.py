"""Run an engine graph as a PyTorch model, with engine-derived hyperparameters applied.

This exists to *validate* the engine against real training (coordinate checks,
transfer sweeps); derivations never depend on it.

Concrete sizes: every dim has a base size, scaled by its growth exponent, e.g. a
``width=1`` dim with base 64 has size ``64 * width/base_width``. A residual stream's
representative block is instantiated ``L`` times with separate parameters.

Sequence semantics: activations have shape ``(batch, seq, *feature_dims)``. The
attention ops pair positions: ``contract`` produces scores for every (query, key)
pair, ``softmax`` normalises over causal keys, ``attend`` sums values over keys.
Inputs are token ids (one-hot over the input dim); an input named "positions" is the one-hot
position index instead (for learned position embeddings). The loss is cross-entropy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as F

from .graph import Graph, Op, Tensor
from .parameterize import Rule
from .solve import Derivation, STREAM_OPS

ACTIVATIONS = {"identity": lambda x: x, "relu": F.relu, "tanh": torch.tanh, "gelu": F.gelu,
               "silu": F.silu, "sigmoid": torch.sigmoid}


@dataclass
class Shape:
    base: Mapping[str, int]          # base size per dim name
    ratios: Mapping[str, float]      # axis -> current/base, e.g. {"width": 4, "depth": 2}
    base_depth: Mapping[str, int]    # stream name -> base number of blocks

    def size(self, graph: Graph, dim_name: str) -> int:
        d = graph.dims[dim_name]
        return max(1, round(self.base[dim_name] * d.size.value(self.ratios)))

    def blocks(self, stream: str) -> int:
        return max(1, round(self.base_depth[stream] * self.ratios.get("depth", 1.0)))


def block_ops(graph: Graph) -> dict[str, list[Op]]:
    """For each stream, the ops of its representative block (repeated L times)."""
    blocks = {}
    for start in [op for op in graph.ops if op.kind == "stream"]:
        name = start.output.name
        residuals = [i for i, op in enumerate(graph.ops) if op.kind == "residual" and op.attrs["stream"] == name]
        first, last = graph.ops.index(start), residuals[-1]
        depends = {start.output}
        ops = []
        for op in graph.ops[first + 1:last + 1]:
            if any(t in depends for t in op.inputs):
                depends.add(op.output)
                ops.append(op)
        blocks[name] = ops
    return blocks


class GraphModel(torch.nn.Module):
    def __init__(self, graph: Graph, derivation: Derivation, rules: Mapping[str, Rule], shape: Shape,
                 base_std: Mapping[str, float] | None = None, unit: bool = False, seq_len: int | None = None):
        """``unit``: unit scaling. Stored matrices start with unit entries and a forward multiplier
        carries 1/sqrt(base fan-in) (use with the `UnitInit` gauge, whose rules move the width
        dependence into the multiplier too); with ``seq_len``, nonlinear ops (activations, attention's
        average) are also divided by their theoretical init RMS for unit inputs (`constants.py`), so
        every tensor starts at unit scale."""
        super().__init__()
        self.graph, self.shape, self.rules, self.unit = graph, shape, rules, unit
        self.base_std = dict(base_std or {})
        self.op_scale: dict[tuple[Op, int], float] = {}   # unit scaling: (op, layer) -> output scale
        self.base_multiplier = {op.param.name: self._base_gain(op)
                                for op in graph.ops if unit and op.kind == "linear"}
        self.blocks = block_ops(graph)
        self.in_block = {op: s for s, ops in self.blocks.items() for op in ops}
        self.factors = {name: m.value(shape.ratios) for name, m in derivation.factors.items()}
        self.params = torch.nn.ParameterDict()
        base_std = self.base_std
        for op in graph.ops:
            if op.param is None:
                continue
            copies = shape.blocks(self.in_block[op]) if op in self.in_block else 1
            for layer in range(copies):
                key = self.key(op.param.name, layer)
                if key not in self.params:   # shared parameters are created at their first use
                    self.params[key] = self._init(op, rules[op.param.name], base_std)
        if unit and seq_len is not None:
            self.op_scale = self.unit_op_scales(seq_len)

    def _base_gain(self, op: Op) -> float:
        """The base constant that makes a linear op's output O(1) for O(1) weights: 1/sqrt(base fan-in) for
        dense inputs (CLT), 1 for one-hot inputs (graph inputs: token / position ids select one column)."""
        if op.inputs and op.inputs[0].producer is None:
            return 1.0
        return 1 / math.sqrt(math.prod(self.shape.base[d.name] for d in op.param.in_dims))

    # ----- init-time scale theory ---------------------------------------------------------------
    def weight_std(self, op: Op) -> float:
        """Entry std of the effective weight (multiplier x stored) at init, from the rules."""
        rule, p = self.rules[op.param.name], op.param
        if rule.init_std is None:
            return 0.0
        base = self.base_std.get(p.name, 1.0 if self.unit else self._base_gain(op))
        return base * rule.init_std.value(self.shape.ratios) * self.multiplier(p.name)

    def _size(self, dims) -> int:
        return math.prod(self.shape.size(self.graph, d.name) for d in dims)

    def predicted_rms(self, seq_len: int, unit_inputs: bool = False, input_rho: float | None = None,
                      with_rho: bool = False, make_unit: bool = False):
        """RMS of every tensor at init (block tensors per layer), from the rules and the constants of
        `constants.py`, under their stated assumptions (Gaussian pre-activations, independent product
        inputs, i.i.d. scores). Each tensor also carries its cross-position correlation rho, which
        attention and non-zero-mean nonlinearities create and later layers inherit. One-hot token
        inputs select one embedding row, so an embedding's output RMS is its weight std;
        ``input_rho``: the chance two positions hold the same token (default 1/vocab, random tokens).
        ``unit_inputs``: every op sees unit-RMS, uncorrelated inputs (unit scaling's op constants).
        ``make_unit``: set each activation's and attention's output scale (per layer) so its predicted
        output is exactly unit (unit scaling's op constants).
        Returns {name: [rms per layer]}, or {name: [(rms, rho) per layer]} with ``with_rho``."""
        from .constants import act_corr, act_rms, attend_out
        state: dict[Tensor, tuple[float, float]] = {}
        out: dict[str, list] = {}
        scores: dict[Tensor, float] = {}

        def mix(a, b):   # sum of two independent tensors: RMS and correlation combine by power
            (ra, pa), (rb, pb) = a, b
            power = ra * ra + rb * rb
            return math.sqrt(power), ((ra * ra * pa + rb * rb * pb) / power if power > 0 else 0.0)

        def run(op, layer):
            xs = [(1.0, 0.0) if unit_inputs else state[t] for t in op.inputs]
            (x, rho), k = xs[0], op.kind
            if k == "linear":
                fi = self._size(op.param.out_dims if op.attrs.get("transpose") else op.param.in_dims)
                one_hot = op.inputs[0].producer is None
                y = (self.weight_std(op) * (1.0 if one_hot else x * math.sqrt(fi)) * self.factor(op), rho)
            elif k in ("bias", "reshape", "stream", "expand"):
                y = (x, rho)
            elif k == "rope":
                y = (x, 0.0)          # a different rotation at every position
            elif k == "act":
                y = (act_rms(op.attrs["fn"], x), act_corr(op.attrs["fn"], x, rho))
            elif k == "norm":
                gain = self.rules[op.param.name].init_std.value(self.shape.ratios) if op.param is not None else 1.0
                y = (gain, rho)
            elif k == "gain":
                y = (x * self.rules[op.param.name].init_std.value(self.shape.ratios), rho)
            elif k == "add":
                y = mix(xs[0], xs[1])
            elif k == "mul":
                y = (x * xs[1][0], rho * xs[1][1])
            elif k == "scale":
                y = (x * self.factor(op), rho)
            elif k == "contract":
                y = (x * xs[1][0] * math.sqrt(self._size(op.attrs["over"])) * self.factor(op), 0.0)
            elif k == "softmax":
                scores[op.output] = x
                y = (float("nan"), 0.0)   # probabilities: not a unit-scale tensor
            elif k == "attend":
                y = attend_out(seq_len, scores[op.inputs[0]], xs[1][0], xs[1][1])
            elif k == "residual" and op.attrs.get("normalized"):
                y = (1.0, mix(xs[0], (self.factor(op) * xs[1][0], xs[1][1]))[1])
            elif k == "residual":
                y = mix(xs[0], (self.factor(op) * xs[1][0], xs[1][1]))
            else:
                raise NotImplementedError(k)
            if make_unit and k in ("act", "attend") and y[0] > 0:
                self.op_scale[(op, layer)] = 1.0 / y[0]
            y = (y[0] * self.op_scale.get((op, layer), 1.0), y[1])
            state[op.output] = y
            out.setdefault(op.output.name, []).append(y if with_rho else y[0])

        for t in self.graph.tensors.values():
            if t.producer is None:
                size = self._size(t.dims)
                state[t] = (1.0, 1.0 / size if input_rho is None else input_rho)
        done: set[Op] = set()
        for op in self.graph.ops:
            if op in done:
                continue
            if op in self.in_block:
                stream = self.graph.tensors[self.in_block[op]]
                ops = self.blocks[self.in_block[op]]
                last = [o for o in ops if o.kind == "residual"][-1].output
                for layer in range(self.shape.blocks(self.in_block[op])):
                    for block_op in ops:
                        run(block_op, layer)
                    state[stream] = state[last]
                done.update(ops)
            else:
                run(op, 0)
        return out

    def unit_op_scales(self, seq_len: int) -> dict[tuple[Op, int], float]:
        """Unit scaling's op constants: divide each activation's and attention's output (per layer)
        by its predicted init RMS, correlations across positions included, so it starts at unit scale."""
        self.op_scale = {}
        self.predicted_rms(seq_len, make_unit=True)
        return self.op_scale

    @staticmethod
    def key(name: str, layer: int) -> str:
        return f"{name}__{layer}"

    def _init(self, op: Op, rule: Rule, base_std: Mapping[str, float]) -> torch.nn.Parameter:
        p = op.param
        shape = [self.shape.size(self.graph, d.name) for d in p.shape]
        if rule.init_std is None:
            return torch.nn.Parameter(torch.zeros(shape))
        scale = rule.init_std.value(self.shape.ratios)
        if op.kind in ("norm", "gain"):
            return torch.nn.Parameter(torch.ones(shape) * scale)        # gains start at their scale
        if op.kind == "bias":
            return torch.nn.Parameter(torch.zeros(shape))
        if op.kind == "residual":
            # a normalised residual's step (nGPT's alpha): at the base shape the steps of all the
            # stream's blocks sum to ~1, as for nGPT's alpha ~ 1/n_layers
            stream = self.in_block[op]
            per_block = sum(o.kind == "residual" for o in self.blocks[stream])
            base = base_std.get(p.name, 1 / (per_block * self.shape.base_depth[stream]))
            return torch.nn.Parameter(torch.ones(shape) * base * scale)
        std = base_std.get(p.name, 1.0 if self.unit else self._base_gain(op))
        return torch.nn.Parameter(torch.randn(shape) * std * scale)

    def multiplier(self, name: str) -> float:
        return self.rules[name].multiplier.value(self.shape.ratios) * self.base_multiplier.get(name, 1.0)

    def factor(self, op: Op) -> float:
        fixed = op.attrs["factor"]
        if fixed is not None:
            return fixed.value(self.shape.ratios)
        value = self.factors[op.output.name]
        if op.kind == "contract":
            # derived factors are exponents relative to the base shape; a contraction's base value is
            # unit scaling's: 1/sqrt(size summed over), so a product of unit entries stays unit (CLT)
            value /= math.sqrt(math.prod(self.shape.base[d.name] for d in op.attrs["over"]))
        return value

    # ----- execution ----------------------------------------------------------------------------
    def forward(self, tokens: torch.Tensor, record: bool = False, retain_grad: bool = False):
        """Returns logits for each loss input and, if ``record``, every tensor (block tensors per layer).

        With ``retain_grad`` the recorded tensors stay in the autograd graph and keep their
        gradients after ``backward()``, for gradient diagnostics.
        """
        self._retain = retain_grad
        values: dict[Tensor, torch.Tensor] = {}
        recorded: dict[str, list[torch.Tensor]] = {}
        for inp in (t for t in self.graph.tensors.values() if t.producer is None):
            size = self.shape.size(self.graph, inp.dims[0].name)
            if inp.name == "positions":
                ids = torch.arange(tokens.shape[1], device=tokens.device).expand_as(tokens)
                values[inp] = F.one_hot(ids, size).float()
            else:
                values[inp] = F.one_hot(tokens, size).float()
        done: set[Op] = set()
        for op in self.graph.ops:
            if op in done:
                continue
            if op in self.in_block:
                stream = self.graph.tensors[self.in_block[op]]
                ops = self.blocks[self.in_block[op]]
                last = [o for o in ops if o.kind == "residual"][-1].output
                for layer in range(self.shape.blocks(self.in_block[op])):
                    for block_op in ops:
                        self._run(block_op, values, layer, recorded if record else None)
                    values[stream] = values[last]   # the next block reads this block's output
                done.update(ops)
            else:
                self._run(op, values, 0, recorded if record else None)
        return [values[t] for t in self.graph.loss_inputs], recorded

    def _run(self, op: Op, values, layer: int, recorded) -> None:
        xs = [values[t] for t in op.inputs]
        k = op.kind
        if op.param is not None:
            w = self.params[self.key(op.param.name, layer)] * self.multiplier(op.param.name)
        if k == "linear":
            n_out, n_in = len(op.param.out_dims), len(op.param.in_dims)
            matrix = w.flatten(n_out).flatten(0, n_out - 1) if n_out > 1 else w.flatten(1)   # (out, in)
            if op.attrs.get("transpose"):
                x = xs[0].flatten(-n_out) if n_out > 1 else xs[0]
                y = x @ matrix
                out = y.unflatten(-1, w.shape[n_out:]) if n_in > 1 else y
            else:
                x = xs[0].flatten(-n_in) if n_in > 1 else xs[0]
                y = x @ matrix.T
                out = y.unflatten(-1, w.shape[:n_out]) if n_out > 1 else y
            out = out * self.factor(op)
        elif k == "bias":
            out = xs[0] + w
        elif k == "act":
            out = ACTIVATIONS[op.attrs["fn"]](xs[0])
        elif k == "norm":
            n = len(op.attrs["over"])
            dims = tuple(range(-n, 0))
            out = xs[0] * torch.rsqrt(xs[0].pow(2).mean(dims, keepdim=True) + 1e-12)
            if op.param is not None:
                out = out * w
        elif k == "gain":
            out = xs[0] * w          # w varies along a suffix of x's dims
        elif k == "add":
            out = xs[0] + xs[1]
        elif k == "mul":
            out = xs[0] * xs[1]
        elif k == "scale":
            out = xs[0] * self.factor(op)
        elif k == "reshape":
            out = xs[0].reshape(*xs[0].shape[:2], *[self.shape.size(self.graph, d.name) for d in op.output.dims])
        elif k == "rope":
            out = _rope(xs[0], len(xs[0].shape) - 2 - (len(op.output.dims) - 1))
        elif k == "contract":
            n = len(op.attrs["over"])
            q, kk = xs[0].flatten(-n) if n > 1 else xs[0], xs[1].flatten(-n) if n > 1 else xs[1]
            # (B, Tq, *lead, d) x (B, Tk, *lead, d) -> (B, Tq, Tk, *lead)
            out = torch.einsum("bq...d,bk...d->bqk...", q, kk) * self.factor(op)
        elif k == "softmax":
            T = xs[0].shape[1]
            mask = torch.ones(T, T, dtype=torch.bool, device=xs[0].device).tril()
            mask = mask.view(1, T, T, *([1] * (xs[0].dim() - 3)))
            out = torch.softmax(xs[0].masked_fill(~mask, float("-inf")), dim=2)
        elif k == "attend":
            p, v = xs   # p: (B, Tq, Tk, *lead), v: (B, Tk, *lead, *rest)
            extra = v.dim() - (p.dim() - 1)
            p = p.reshape(*p.shape, *([1] * extra))
            out = (p * v.unsqueeze(1)).sum(2)
        elif k == "stream":
            out = xs[0]
        elif k == "residual" and op.attrs.get("normalized"):
            h = xs[0] + self.factor(op) * w * (xs[1] - xs[0])
            out = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-12)
        elif k == "residual":
            out = xs[0] + self.factor(op) * xs[1]
        else:
            raise NotImplementedError(k)
        if (op, layer) in self.op_scale:
            out = out * self.op_scale[(op, layer)]
        values[op.output] = out
        if recorded is not None:
            if self._retain and out.requires_grad:
                out.retain_grad()
            recorded.setdefault(op.output.name, []).append(out if self._retain else out.detach())


def _rope(x: torch.Tensor, lead: int, base: float = 10000.0) -> torch.Tensor:
    """Rotate-half RoPE over the last dim of x (B, T, *heads, d); ``lead`` = number of dims between
    T and the last."""
    T, d = x.shape[1], x.shape[-1]
    inv = base ** (-torch.arange(0, d, 2, device=x.device, dtype=x.dtype) / d)
    angles = torch.arange(T, device=x.device, dtype=x.dtype)[:, None] * inv[None]      # (T, d/2)
    cos, sin = angles.cos(), angles.sin()
    shape = (1, T) + (1,) * lead + (d // 2,)
    cos, sin = cos.view(shape), sin.view(shape)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def param_groups(model: GraphModel, base_lr: float, base_eps: float | None = None, optimizer=None) -> list[dict]:
    """One group per parameter with its scaled lr (and eps). With an engine ``optimizer`` descriptor,
    also how the parameter is updated, for `torch_optim.EngineOptimizer`."""
    from .torch_optim import update_config
    groups = []
    for key, p in model.params.items():
        name = key.rsplit("__", 1)[0]
        rule = model.rules[name]
        group = {"params": [p], "name": key, "lr": base_lr * rule.lr.value(model.shape.ratios)}
        if base_eps is not None and rule.eps is not None:
            group["eps"] = base_eps * rule.eps.value(model.shape.ratios)
        if optimizer is not None:
            param = model.graph.params[name]
            stream_dims = {d for op in model.graph.ops if op.kind == "stream" for d in op.output.dims}
            group.update(update_config(optimizer, param, param.is_matrix, stream_dims), out_ndim=len(param.out_dims))
        groups.append(group)
    return groups


def loss_fn(logits: list[torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
    (y,) = logits
    return F.cross_entropy(y.flatten(0, 1), targets.flatten())
