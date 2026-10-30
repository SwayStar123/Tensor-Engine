"""linear: y = factor * W x, contracting trailing feature dims with a weight matrix (also convolutions and tied uses)."""
from __future__ import annotations

import math
from dataclasses import replace

from .. import provenance, rules
from ..assumptions import (TRAINED_GAIN_READING, USES_RANK, SIMPLE_GIA_CHECK, TESTED_USE_NONCANCELLATION,
                           VANISHING_Z_DOT, GradientScale, Stated, Structure)
from ..claims import (LINEAR_BACKWARD_ALIGNED, LINEAR_BACKWARD_RANDOM, LINEAR_INIT_COHERENT, LINEAR_INIT_FORWARD,
                      LINEAR_LOOKUP, LINEAR_ZERO_INIT_GROWN, ROUTED_EFFECTIVE_POSITIONS, SPARSE_ALIGNED_SUM)
from ..exponents import ONE, Mono, mono_max
from ..graph import Dim, Graph, Tensor, as_dims, total_size
from ..param_geometry import is_lookup_input
from ..lipschitz import OpBound, feature_axes, no_rule, trailing
from .base import (POSITION, Accumulation, Primitive, Sums, base_std, derived_factor, passes, sequence_uses,
                   weight_gradient, weight_std)
from .route import support_stated

def read_fans(op) -> tuple:
    """(fan_in, fan_out) a use reads (`Graph.fans`, the stored fans as used) with a lookup's fan-in replaced by the one
    nonzero term its sum has: a one-hot input selects one weight entry per output (claims.LINEAR_LOOKUP), so the rules
    read the layer as a sum over fan-in 1 of an O(1) input, whether or not the one-hot dim grows."""
    fi, fo = Graph.fans(op)
    return (fi * LINEAR_LOOKUP.value("fan_in") if _selects(op) else fi), fo


def summed_side(op) -> tuple:
    """The dims a linear use sums over (its input side as used: a transposed shared weight sums its out dims)."""
    p = op.param
    return p.out_dims if op.attrs.get("transpose") else p.in_dims


def executes_plain_linear(op) -> bool:
    """Whether this primitive use takes the ``torch_ops.linear`` execution branch."""
    return op.kind == Linear.kind and op.attrs.get("kernel") is None and "embedding" not in op.attrs


ROUTED_SIGN_COHERENCE = Stated(
    "routed sign coherence",
    "a routed member's sign update has coherence Theta(1 / M) over the M = 1 + Binomial(P - 1, k / N) positions "
    "selecting it (widened by O(1) through a fixed positional window), as a dense sign update has over its P positions "
    "(claims.ROUTED_EFFECTIVE_POSITIONS: Lean proves M's law, this step is stated)")

def spatial(op, ctx) -> dict:
    """A convolution's executed spatial attributes (`torch_ops.convolution`)."""
    attrs = op.attrs.get("spatial")
    if attrs is None:
        raise NotImplementedError(f"{op.kind} convolution {op.output.name}: spatial attributes were not recorded")
    return {key: ctx.size(value) if isinstance(value, Dim) else value for key, value in attrs.items()}


class Linear(Primitive):
    kind = "linear"
    sums = Sums.DECLARED
    equivariant = True
    affine = True
    output_factor = True
    applies_matrix = True

    claims = ("LINEAR_ZERO_INIT_GROWN", "LINEAR_INIT_COHERENT", "LINEAR_INIT_FORWARD", "LINEAR_LOOKUP",
              "LINEAR_BACKWARD_RANDOM", "LINEAR_BACKWARD_ALIGNED", "SPARSE_ALIGNED_SUM", "ROUTED_EFFECTIVE_POSITIONS")

    builders = ("linear", "conv")

    def output_layout(self, op):
        x = op.inputs[0]
        layout = x.physical_layout
        if layout is not None and len(layout) >= len(x.dims):
            feature_start = len(layout) - len(x.dims)
            if layout[feature_start:] == x.dims:
                return (*layout[:feature_start], *op.output.dims)
        return None

    def local_along(self, op, dim, index):
        return dim not in summed_side(op)

    def stated(self, op, assumptions=None):
        """Conditions behind the random-matrix readings and sign-update gains."""
        update = ()
        if assumptions is not None and _structure(op, assumptions) == Structure.SIGN:
            update = (TESTED_USE_NONCANCELLATION,) + ((ROUTED_SIGN_COHERENCE,) if "support_over" in op.attrs else ())
        if op.param.zero_init:
            return self.assumes + update
        coherent = assumptions is not None and rules.init_coherent(op, assumptions)
        forward = () if _selects(op) or coherent else (VANISHING_Z_DOT,)
        return self.assumes + forward + (SIMPLE_GIA_CHECK,) + update

    # ----- builders (`Graph` methods) ------------------------------------------------------------------------------
    @staticmethod
    def linear(graph: Graph, x: Tensor, out: Dim | tuple[Dim, ...], name: str, shared: str | None = None,
               scale: Mono | None = ONE, free_axes: tuple[str, ...] | None = None, zero_init: bool = False,
               positions: Mono | None = None, uses: Mono | None = None,
               over: tuple[Dim, ...] | None = None, parameter_transpose: bool | None = None) -> Tensor:
        """Contract trailing feature dims with a weight matrix of shape ``out + over`` (default: all feature dims).

        ``shared`` reuses an existing parameter (weight sharing / tying) instead of creating
        one; it may be used as declared or transposed (e.g. tied input/output embeddings).
        ``scale`` is a multiplier fused into this use; ``None`` lets the engine derive it (only
        meaningful for a shared parameter: otherwise it duplicates the weight's own scale).
        ``positions``: P_eff, the independent positions this use's weight gradient sums over per step (default:
        the graph's ``positions``).
        ``uses``: the hard count of this parameter use (default: the graph's ``uses``).
        """
        out = as_dims(out)
        positions = graph.positions if positions is None else positions
        over = x.dims if over is None else over
        if not over or x.dims[-len(over):] != over:
            raise ValueError(f"{name}: linear contraction must use trailing feature dims, got {over}")
        prefix = x.dims[:-len(over)]
        for dim in prefix:
            positions += dim.size
        uses = graph._parameter_uses(x, over, uses, name)
        if shared is None:
            p = graph._param(name, out, over, zero_init=zero_init)
            return graph._op(Linear.kind, (x,), prefix + out, name, param=p, transpose=False,
                             factor=scale, free_axes=free_axes, positions=positions, uses=uses)
        p = graph.params[shared]
        if parameter_transpose is not None:
            transpose = parameter_transpose
        elif (p.out_dims, p.in_dims) == (out, over):
            transpose = False
        elif (p.in_dims, p.out_dims) == (out, over):
            transpose = True
        else:
            raise ValueError(f"shared parameter {shared} has shape {p.shape}, not usable as {over} -> {out}")
        return graph._op(Linear.kind, (x,), prefix + out, name, param=p, transpose=transpose,
                         factor=scale, free_axes=free_axes, positions=positions, uses=uses)

    @staticmethod
    def conv(graph: Graph, x: Tensor, out: Dim | tuple[Dim, ...], kernel: Dim, name: str, zero_init: bool = False,
             positions: Mono | None = None, uses: Mono | None = None) -> Tensor:
        """Convolution: a linear map from (x's feature dims x a fixed-size kernel window) to ``out``,
        applied at every spatial position (positions are implicit, like token positions)."""
        p = graph._param(name, as_dims(out), x.dims + (kernel,), zero_init=zero_init)
        return graph._op(Linear.kind, (x,), p.out_dims, name, param=p, transpose=False, factor=ONE, kernel=kernel,
                         positions=graph.positions if positions is None else positions,
                         uses=graph._parameter_uses(x, x.dims, uses, name))

    def capture_law(self, op, laws, scales):
        return laws[0]  # W x carries its input's frame or mean (iid W at init)

    # ----- theory --------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        x = xs[0]
        fi, fo = read_fans(op)
        k, a = ctx.factor(op), ctx.assumptions
        if p.sigma is None:
            # zero init: exactly zero at init; downstream ops see the size it grows to (claims.LINEAR_ZERO_INIT_GROWN)
            return [term for gain in rules.update_gains(fi, fo, _structure(op, a), _positions(op), _rank(op, a))
                    for term in LINEAR_ZERO_INIT_GROWN.exponent(grown=p.grown, gain=gain, x=x, factor=k)]
        if rules.init_coherent(op, a):
            # the input carries this weight's own row (weight reuse): a coherent sum (claims.LINEAR_INIT_COHERENT)
            return LINEAR_INIT_COHERENT.exponent(sigma=p.sigma, fan_in=fi, x=x, factor=k)
        return LINEAR_INIT_FORWARD.exponent(sigma=p.sigma, fan_in=fi, x=x, factor=k)

    def delta(self, op, xs, dxs, p, ctx):
        a = ctx.assumptions
        x, dx = xs[0], dxs[0]
        mu = p.mu if p else None
        fi, fo = read_fans(op)
        k = ctx.factor(op)                                                    # fused multiplier of this use
        updates = [gain + k for gain in rules.update_gains(fi, fo, _structure(op, a), _positions(op), _rank(op, a))]
        random = rules._sum(p.sigma, rules.propagation_gain(fi, fo, rules.built_share(a, op)), dx, k)   # random part of W @ dx
        if ctx.channel == rules.Channel.SHARED and random is not None:
            ctx.emit(rules.Channel.LOCAL, random)    # a random W rotates a shared change into a local one
            random = None
        return rules._keep(*(rules._sum(mu, u, x) for u in updates),           # dW @ x
                           random,
                           *(rules._sum(p.grown, u, dx) for u in updates))     # grown part of W @ dx: aligned

    def backward(self, op, xs, g, p, factor, a):
        fi, fo = read_fans(op)
        structure = _structure(op, a)
        terms = []
        if p.sigma is not None:                     # random part: CLT over fan_out (claims.LINEAR_BACKWARD_RANDOM)
            terms += LINEAR_BACKWARD_RANDOM.exponent(sigma=p.sigma, fan_out=fo, g=g, factor=factor)
        over = op.attrs.get("support_over")
        if over not in (op.param.in_dims if op.attrs.get("transpose") else op.param.out_dims):
            over = None                             # not a dim this backward sums over (e.g. a batched group's)
        if p.grown is not None and (a.gradient_scale == GradientScale.TRAINING or p.sigma is None):
            # grown part: acts on g like an update acts on x, with the fans swapped
            if over is not None:
                # g vanishes outside the active blocks of a routed dim (`Graph.route`): a sum over the active blocks,
                # each block's rows acting on its own gradient (for Muon's flat structure too: the whole matrix's
                # spectral bound needs g along its top singular directions, which spread over every block, so a
                # gradient on k of N blocks overlaps them by (k / N)^1/2 and the bound overcounts by (N / k)^1/2)
                terms += sparse_grown(op, g, p, factor, a, fi, fo - over.size, over.size, op.attrs["support"])
            elif structure == Structure.ALIGNED:      # claims.LINEAR_BACKWARD_ALIGNED
                terms += LINEAR_BACKWARD_ALIGNED.exponent(grown=p.grown, fan_out=fo, g=g, factor=factor)
            else:
                terms += [g + factor + p.grown + gain
                          for gain in rules.update_gains(fo, fi, structure, _backward_positions(op), _rank(op, a))]
        return [mono_max(terms)]

    def param_activation(self, op, xs, a, factor=ONE):
        return xs[0] + factor                       # a fused multiplier scales this use's gradient contribution

    # ----- structure -----------------------------------------------------------------------------------------------
    def param_roles(self, op):
        p = op.param
        out, summed = ("in", "out") if self.param_transposed(op) else ("out", "in")
        return ("diag",) * len(p.group_dims) + (out,) * len(p.out_dims) + (summed,) * len(p.in_dims)

    def param_transposed(self, op):
        return bool(op.attrs.get("transpose"))

    def homogeneous(self, op):
        return (0, "param")  # W x: degree one in x and in W

    def carried(self, op):
        return ()                           # a new coordinate space

    # ----- structural zeros: y = W x, dx = W^T g, dW = g x^T --------------------------------------------------------
    def invariance(self, op, out, copies):
        # W (x + c) = W x + W c: a position-wide shift stays one
        return [passes(out, {POSITION})] + [passes(out)] * (op.param is not None)

    def forward_zero(self, op, z, pz):
        return z[0] or pz

    def backward_zero(self, op, z, pz):
        return [bool(pz)], z[0]

    def changes(self, op, d, z0, z1, dp, pz0):
        return (dp and not z1[0]) or (not pz0 and d[0])        # dW x1 + W0 dx

    # ----- parities ------------------------------------------------------------------------------------------------
    def init_parity(self, op, xs, sweep):
        p, x = op.param, xs[0]
        src = provenance.source(p.name)
        if p.zero_init:
            return {}
        if provenance.kind_of(p) == "nn":
            transpose = bool(op.attrs.get("transpose"))
            # Flipping a source flips W x with x (exact). In the limit Z-hat^{Wx} is a leaf of W's Gaussian family,
            # whose law depends on its inputs only through deterministic Gram entries: the own-values flip (key~)
            # of another source fixes every W-leaf and W's own negates them all, so x's ~ keys are reset (`source`)
            y = provenance.par_mul(provenance.without_own(x), src)
            if (p.name, not transpose) in sweep.hist:          # x passed through the other side: Z-dot term,
                sweep.out.zdot.append(op.output.name)          # a combination of the vectors fed to it
                fed = sweep.fed[(p.name, not transpose)]
                leaf = provenance.par_mul(provenance.without_own(fed), src)
                y = provenance.par_merge(y, provenance.zdot_parity(fed, x, leaf))
            key = (p.name, transpose)
            sweep.fed[key] = provenance.par_merge(sweep.fed[key], x) if key in sweep.fed else dict(x)
            sweep.hist = sweep.hist | {key}
            return y
        if provenance.grows(summed_side(op)):                  # a moment of the weight's vectors with x
            coherent = not provenance.odd_product(src, x)
            reason = f"input shares source {p.name}" if coherent else f"input independent of {p.name}"
            sweep.out.contractions.append(provenance.Contraction(op.output.name, self.kind, coherent, coherent, reason))
            return {}                                          # an LLN limit is deterministic
        return provenance.par_mul(x, src)                      # columns times fixed-size inputs

    def change_coherence(self, op, trained, assumptions):
        if provenance.kind_of(op.param) == "nn" or not provenance.grows(summed_side(op)) or op.param.zero_init:
            return None
        x = op.inputs[0].name
        derived = "built" if trained[x] else "independent"
        reason = ("input changes by updates whose gradient passed through W^T" if trained[x] else "input not trained")
        configured = "independent" if rules.built_share(assumptions, op) is None else "built"
        return provenance.ChangeCoherence(op.output.name, "propagation", derived, configured, reason)

    def sum_rule(self, op, d):
        """W x over fan-in, W^T g over fan-out (and `gradient_members`) and the weight gradient. A one-hot input
        selects a column: no forward sum, and its weight gradient is a row's (`_row_gradient`). A routed use's output
        gradient is nonzero on k of the N members (`Graph.route`; the others add exact zeros): its sums count the
        nonzero terms, k / N of them, and the input gradient's gain is read over their RMS, (N / k)^1/2 the RMS over
        all that the backward rule reads."""
        if _selects(op):
            return (_row_gradient(op, d),) if op.param.trainable else ()
        fi, fo = read_fans(op)
        x, y, s = op.inputs[0].name, op.output.name, d.scales[op.param.name]
        entry = s.trained
        factor = derived_factor(op, d)
        trained = (TRAINED_GAIN_READING,)
        over = op.attrs.get("support_over")
        share = ONE if over is None else op.attrs["support"] - over.size
        routed = support_stated(op)
        sums = [Accumulation("forward", fi, d.trained(y) - factor - entry - d.trained(x), trained)]
        if op.inputs[0].producer is not None and d.grad.get(x) is not None:    # a graph input's gradient is not formed
            p = d.params[op.param.name]
            contribution, = self.backward(op, [d.trained(x)], p.grad_out, s, factor, d.assumptions)
            members = self.gradient_members(op)
            summed = members + (op.param.in_dims if op.attrs.get("transpose") else op.param.out_dims)
            active = share if over in summed else ONE
            sums.append(Accumulation("input gradient", fo + total_size(members) + active,
                                     contribution - factor - entry - p.grad_out + active / 2,
                                     trained + (self.assumes if members else ()) + (routed if over in summed else ())))
        if op.param.trainable:
            gradient = weight_gradient(op, d, _positions(op), share)
            sums.append(replace(gradient, assumes=gradient.assumes + routed))
        return tuple(sums)

    def gradient_members(self, op) -> tuple:
        """Member dims (`Param.group_dims`) the input gradient sums over besides the fan-out (the gain resting on the
        primitive's `assumes`): none for one matrix."""
        return ()

    # ----- Lipschitz certificate: ||k M u|| <= |k| ||M|| ||u|| in RMS -> RMS (a lookup: l1 -> RMS, a column's RMS) ------
    def lipschitz_layouts(self, op):
        return True                    # checks a convolution's channel axis

    def lipschitz(self, op, xs, weight, ctx):
        # u: x, or a convolution's patch of K slots (zero padded), RMS(u) <= RMS(x); stacked matrices: each member's
        if op.attrs.get("kernel") is not None:
            if op.param.group_dims:
                return no_rule(op, "no bound derived: a grouped convolution's output holds its (group, out) dims in "
                                   "one channel axis, which no layout places")
            if feature_axes(op.inputs[0]) != (-3,) or feature_axes(op.output) != (-3,):
                return no_rule(op, "no bound derived: no layout places its channels on the axis conv2d reads")
        elif any(feature_axes(t) != trailing(t) for t in (op.inputs[0], op.output)):
            return no_rule(op, "no bound derived: its rule reads features on the trailing axes")
        k, read = abs(ctx.factor(op)), "l1" if _selects(op) else "rms"
        x = xs[0].size_in(read)
        return OpBound((read,), (k * weight,), k * weight * x, weight=k * x)

    def constants(self, op, step):
        if op.attrs.get("kernel") is not None:
            from .dependence import convolution_constants
            return convolution_constants(step, **spatial(op, step.ctx))
        import torch
        cols = len(op.param.out_dims) if op.attrs.get("transpose") else len(op.param.in_dims)
        silent = (step.constants[0] == 0).flatten(-cols).all(-1)       # every input feature an exact zero
        silent = silent.reshape(*silent.shape, *[1] * (len(step.out_shape) - silent.dim()))
        return torch.where(silent, 0.0, float("nan")).expand(step.out_shape).to(torch.float64)

    def demand(self, op, step, out):
        from .dependence import convolution, einsum
        if op.attrs.get("kernel") is not None:
            x, w = convolution(step, out, **spatial(op, step.ctx))
            return [x], w.reshape(step.w_shape)
        # y = W x within each position (``transpose``: W^T x): every output reads every input feature, and W's
        # entry (o, i) is read where a demanded output o meets an input feature i that is not an exact zero
        n_out, n_in = len(op.param.out_dims), len(op.param.in_dims)
        transpose = bool(op.attrs.get("transpose"))
        rows, cols = (n_in, n_out) if transpose else (n_out, n_in)      # the output's and the input's feature dims
        y, x = out.flatten(-rows), step.nonzero(0).flatten(-cols)
        read = y.any(-1, keepdim=True).expand(x.shape).reshape(step.shapes[0])
        w = einsum("...i,...o->oi", x, y) if transpose else einsum("...o,...i->oi", y, x)
        padding = op.attrs.get("embedding", {}).get("padding_idx")
        if padding is not None:             # the padding entry's gradient is zeroed (`torch_ops.embedding`)
            w[:, padding] = False
        return [read], (w.T if transpose else w).reshape(step.w_shape)

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        transpose = op.attrs.get("execution_transpose", op.attrs.get("transpose"))
        if op.attrs.get("kernel") is not None:
            attrs = spatial(op, ctx)
            return torch_ops.convolution(xs[0], w, ctx.factor(op), **attrs)
        if "embedding" in op.attrs:
            return torch_ops.embedding(xs[0], w, ctx.factor(op), transpose=bool(transpose),
                                       **op.attrs.get("embedding", {}))
        assert executes_plain_linear(op)
        return torch_ops.linear(xs[0], w, len(op.param.out_dims), len(op.param.in_dims), ctx.factor(op),
                                transpose=bool(transpose))

    def predict(self, op, xs, ctx):
        x, rho = xs[0]
        fan_in = ctx.numel(summed_side(op))
        return weight_std(op, ctx) * (1.0 if _selects(op) else x * math.sqrt(fan_in)) * ctx.factor(op), rho

    def base_gain(self, op, ctx):
        """1/sqrt(base fan-in of this use) for dense inputs (CLT), 1 for one-hot graph inputs (token / position ids
        select one column)."""
        if _selects(op):
            return 1.0
        return 1 / math.sqrt(math.prod(ctx.base_size(d) for d in summed_side(op)))

    # ----- the infinite-width limit --------------------------------------------------------------------------------
    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..init_law import InitLaw
        from ..step_constants import GradientLaw, StepRule, dense_columns, mixed_gaussian
        if op.attrs.get("transpose") or op.attrs.get("kernel") is not None or op.param.group_dims:
            raise NotImplementedError(f"first-step coefficients of {op.output.name}: a transposed (tied), convolutional or "
                                      "grouped use")
        ctx, p, x = sc.ctx, op.param, xs[0]
        factor, sigma, selects = ctx.factor(op), weight_std(op, ctx), _selects(op)
        rows, fan_in = ctx.numel(p.out_dims), ctx.numel(summed_side(op))
        scale = ctx.init_scale(op)
        stored = 0.0 if scale is None else base_std(op, ctx) * scale

        def backward(g):
            # claims.LINEAR_BACKWARD_RANDOM: E (k W^T delta)_j^2 = k^2 sigma^2 Sum_i E delta_i^2 (Gaussian: a sum over the
            # outputs); a one-hot input has no gradient
            orthogonal_rows = rows if ctx.init_law == InitLaw.ORTHOGONAL else None
            return (replace(g, rms=0.0, abs_mean=0.0, kurt=0.0) if selects else
                    mixed_gaussian(g, factor ** 2 * sigma ** 2 * rows * g.rms ** 2, fan_in, orthogonal_rows),)

        def gradient(g):
            uses = sc.uses(op, x)
            columns = sc.lookup_columns(op.inputs[0], uses, g) if selects else dense_columns(fan_in, uses, x)
            return GradientLaw(rows, columns, factor * ctx.multiplier(op), g, uses, True, None if selects else x, stored,
                               not selects, 0.0 if selects else sc.pair_correlation(x),
                               sc.coherence(op, x, g, None if selects else fan_in))
        return StepRule(backward, gradient=gradient, inherit=True)

    def limit(self, op, model, xs, layer, name):
        out = _product(op, model, xs[0], layer, name)
        f = model.factor(op)
        if (f.coef, f.exp) != (1.0, 0):
            out = model.tape.scale(out, f, name)
            if model.at_init and name in model.fluctuations:     # once: forward runs at every step
                e, c = model.fluctuations[name]
                model.fluctuations[name] = (e + f.exp, c * abs(f.coef))
        return out


def sparse_grown(op, g, p, factor, a, fi, block_fo, blocks, active) -> list:
    """The grown part's backward when the output gradient g (RMS over all coordinates) is supported on ``active`` of
    ``blocks`` blocks of ``block_fo`` output coordinates each (a routed dim, `Graph.route`): within a block the grown
    rows act on its own dense gradient like an update with the fans swapped (`rules.update_gains`), and the blocks'
    contributions add aligned over the active ones only (claims.SPARSE_ALIGNED_SUM): (active + blocks) / 2, not
    blocks, over g's RMS."""
    summed = SPARSE_ALIGNED_SUM.exponent(active=active, total=blocks, x=g)
    gains = rules.update_gains(block_fo, fi, _structure(op, a), _backward_positions(op), _rank(op, a))
    return [s + p.grown + factor + gain for s in summed for gain in gains]


def _selects(op) -> bool:
    """Whether the op's input is a one-hot graph input, so the map selects one weight column."""
    return is_lookup_input(op.inputs[0])


def _product(op, model, x, layer: int, name: str):
    """W x at factor 1: a Gaussian matrix with its updates (both sides grow), or a moment over the growing side."""
    p = op.param
    transpose = bool(op.attrs.get("transpose"))
    out_dims, in_dims = (p.in_dims, p.out_dims) if transpose else (p.out_dims, p.in_dims)
    model.validate_axes(x, op.inputs[0], op, name)
    axes = model.act_axes(op.output)
    w = model.param(op, layer)
    if model.is_grown(w):
        return model.grown(w, x, transpose, op.output.dims, axes, name, op.attrs.get("batched"))
    summed = tuple(d for d in in_dims if model.layout.grows(d))
    fn = model.fn(op)

    def moment(ww, xx):
        return fn(xx, ww)
    node = model.tape.bilinear(moment, w, x, axes, moment=summed, name=name)
    if summed and model.at_init and node.value.is_zero:
        out = model.moment_fluctuation(moment, w.value, x.value, summed)
        if out is not None:
            model.fluctuations[node.name] = out
    return node


def _structure(op, a):
    """Update structure of op's parameter: optimizers can differ per parameter (e.g. HyperP: Muon for hidden
    matrices, Adam for the head)."""
    return dict(a.structures).get(op.param.name, a.update_alignment)


def _row_gradient(op, d) -> Accumulation:
    """A lookup's weight gradient: the one-hot contraction gives id t's row the output gradients at the positions
    holding t (the other positions add exact zeros): `weight_gradient` over the share of an example's uses one id
    holds, its encoding's law (`torch_ops.Encoding.row_share`: a position index once per sequence, a token id 1 /
    size of them under `UNIFORM_IDS`)."""
    from ..torch_ops import ENCODINGS
    x = op.inputs[0]
    encoding = ENCODINGS[x.encoding]
    s = weight_gradient(op, d, _positions(op), encoding.row_share(x.size, sequence_uses(op)))
    return replace(s, what="row gradient", assumes=s.assumes + encoding.row_stated)


def _positions(op):
    """P_eff, the independent positions the weight gradient sums over per step (dilutes sign-like updates): a routed
    member's parameter sums over the positions selecting it (claims.ROUTED_EFFECTIVE_POSITIONS)."""
    if "action_positions" in op.attrs:
        return op.attrs["action_positions"]
    positions = op.attrs.get("positions", ONE)
    over = op.attrs.get("support_over")
    if over is None:
        return positions
    return mono_max(ROUTED_EFFECTIVE_POSITIONS.exponent(positions=positions, top=op.attrs["support"],
                                                        members=over.size))


def _backward_positions(op):
    """Declared P_eff for the transposed action."""
    return op.attrs.get("backward_action_positions", _positions(op))


def _rank(op, a):
    """Cap R on the rank of op's parameter's "flat" updates (None: R >= every fan; `USES_RANK`: this use's
    hard outer-product count, an unconditional bound on the rank of their sum)."""
    cap = dict(a.update_ranks).get(op.param.name)
    return op.attrs.get("uses", ONE) if cap == USES_RANK else cap
