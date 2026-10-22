"""dropout: inverted dropout y = m x / q, a fresh random mask m every step (keep probability q = 1 - p).

Write y = x (1 + r xi) with xi of mean 0 and variance 1 and r^2 = p / q, the *noise ratio* r: the op's ``factor``.
Its exponent is what the engine derives (fixed: a given scaling of r, ONE = a constant rate; None: derived), its O(1)
base value comes from the base rate ``p`` and is not derived (like a base learning rate). The executed rate is
p = r^2 / (1 + r^2) with r = r0 x factor, r0 = sqrt(p / (1 - p)).

The output's mean is the input (claims.DROPOUT_FORWARD), so its exponents and every change pass through; the mask
adds a fresh-per-step noise of relative size r (claims.DROPOUT_NOISE), injected into a noise channel
(`rules.NOISE_CHANNELS`) which every other op propagates with its change rules under `rules.noise_assumptions`:
independent through every sum for a per-coordinate mask (claims.DROPOUT_NOISE_SUM), as the signal within a block for
a per-example mask (``per="example"``: drop-path, the mask shared over positions and features).

Desideratum (the engine's choice for a derived ratio, stated): the mask's noise at its own output is at most its
signal, r = O(1); maximal, so r = Theta(1): a constant rate. Where the noise then fades (e.g. muP logits, the stream
of a depth-alpha > 1/2 residual stack) is reported by `solve.Derivation.noise_ratio`.
"""
from __future__ import annotations

import math

from .. import rules
from ..assumptions import Stated
from ..claims.dropout import DROPOUT_FORWARD, DROPOUT_NOISE
from ..capture import averaged
from ..exponents import ONE, Mono, mono_max
from ..graph import Graph, Tensor
from .base import Primitive

PER = ("coordinate", "example")

MASK_INDEPENDENCE = Stated(
    "fresh masks",
    "a dropout mask is drawn fresh every step, independently per block and of the inputs and weights; per coordinate "
    "(independent across coordinates, positions and examples) or per example (one value per example, shared over "
    "its positions and features). Scales are second moments: for a growing ratio r (keep probability -> 0) the kept "
    "entries are rare and large, and an RMS reading of 'entries O(1)' says less")

MASK_INDEPENDENT_GRADIENT = Stated(
    "mask-independent gradient",
    "the backward rule reads the input gradient m g / q with claims.DROPOUT_FORWARD, which needs the mask independent "
    "of the output gradient g; in a real backward pass g = dL/dy depends on the mask through the downstream "
    "computation, so this is an approximation (exact for a loss linear in y, and asymptotically when the mask's "
    "effect on g is spread over many coordinates)")


class Dropout(Primitive):
    kind = "dropout"

    claims = ("DROPOUT_FORWARD", "DROPOUT_NOISE")
    assumes = (MASK_INDEPENDENCE, MASK_INDEPENDENT_GRADIENT)

    builders = ("dropout",)

    @staticmethod
    def dropout(graph: Graph, x: Tensor, p: float = 0.1, name: str | None = None, ratio: Mono | None = ONE,
                per: str = "coordinate", free_axes: tuple[str, ...] | None = None) -> Tensor:
        """Inverted dropout with base rate ``p`` (at the base shape). ``ratio``: how the noise ratio
        r = sqrt(p / (1 - p)) scales (ONE: a constant rate; None: derived by the engine, varying only along
        ``free_axes``). ``per``: "coordinate" (dropout) or "example" (one mask per example: drop-path)."""
        if per not in PER:
            raise ValueError(f"per must be one of {PER}, not {per!r}")
        if not 0 <= p < 1:
            raise ValueError(f"dropout rate {p} is not in [0, 1)")
        return graph._op(Dropout.kind, (x,), x.dims, name or f"dropout({x.name})", factor=ratio, p=p, per=per,
                         free_axes=free_axes)

    def capture_law(self, op, laws, scales):
        return averaged(laws[0])             # fresh masks: a dictionary's mean stays, its finite support does not

    # ----- theory: mean passes, noise of relative size r is injected -----------------------------------------------
    def forward(self, op, xs, p, ctx):
        r = ctx.factor(op)
        if not isinstance(r, Mono):
            # a derived ratio (an LP variable): the desideratum, noise at most the signal at the op's own output
            ctx.require_le(r, ONE, f"{op.output.name}: the mask's noise is at most its signal (r = O(1))")
        return DROPOUT_FORWARD.exponent(x=xs[0], ratio=r)

    def delta(self, op, xs, dxs, p, ctx):
        r = ctx.factor(op)
        if ctx.channel in rules.NOISE_CHANNELS:
            # input noise is masked as the input is (second moment times 1 + r^2, claims.DROPOUT_FORWARD), and the
            # op's own channel gets the fresh noise of the input at its trained scale (which bounds its change, so
            # this also holds the masked part of a change, r dx: noise, independent over blocks)
            passed = [] if dxs[0] is None else DROPOUT_FORWARD.exponent(x=dxs[0], ratio=r)
            return passed + (DROPOUT_NOISE.exponent(x=xs[0], ratio=r) if ctx.channel == self.noise_channel(op) else [])
        # a change: its mean passes with factor exactly 1 (a fresh mask has mean 1, claims.DROPOUT_FRESH_PAIR); its
        # masked part r dx is fresh noise, counted in the noise channel above
        return rules._keep(dxs[0])

    def backward(self, op, xs, g, p, factor, a):
        # m g / q: the same identity; its terms are a max for the one input (a list entry per input)
        return [mono_max(DROPOUT_FORWARD.exponent(x=g, ratio=factor))]

    def noise_channel(self, op):
        return rules.Channel.NOISE if op.attrs["per"] == "coordinate" else rules.Channel.EXAMPLE_NOISE

    def homogeneous(self, op):
        return (0,)  # m x / q

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]                       # the mask's mean is 1

    # ----- structural zeros: m x / q -------------------------------------------------------------------------------
    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0]                        # odd in x; the mask is independent of every source

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        if not ctx.training:
            return xs[0]
        x = xs[0]
        if op.attrs.get("attention_layout") and x.ndim >= 4:
            order = (0, *range(3, x.ndim), 1, 2)
            inverse = tuple(order.index(i) for i in range(x.ndim))
            return torch_ops.dropout(x.permute(order).contiguous(), rate(op, ctx)).permute(inverse)
        return torch_ops.dropout(x, rate(op, ctx), per_example=op.attrs["per"] == "example")

    def predict(self, op, xs, ctx):
        if op.inputs[0] in ctx.notes:
            if ctx.training:
                raise NotImplementedError("prediction of dropout on attention probabilities: dropped softmax weights "
                                          "are not supported by the attention moment rules")
            ctx.notes[op.output] = ctx.notes[op.inputs[0]]
        x, rho = xs[0]
        if not ctx.training:
            return x, rho
        q = 1 - rate(op, ctx)
        # E[y^2] = E[x^2] / q; across positions a per-coordinate mask keeps the covariance (independent masks), a
        # per-example mask scales it by 1 / q as well
        return x / math.sqrt(q), (rho * q if op.attrs["per"] == "coordinate" else rho)

    def first_step(self, op, xs, y, sc):
        from dataclasses import replace

        import numpy as np

        from ..step_constants import StepRule
        from ..use_kernels import Uses
        x = xs[0]
        if not sc.ctx.training:
            return StepRule(lambda g: (g,), abs_mean=x.abs, kurt=x.kurt, inherit=True)
        if op.attrs["per"] != "coordinate":
            raise NotImplementedError("first-step coefficients of dropout with one mask per example: the mask scales a whole "
                                      "example's gradient at once, so the gradient entries are not independent given the mask")
        if op.inputs[0] in sc.ctx.notes:
            raise NotImplementedError("first-step coefficients of dropout on attention probabilities: attend reads the "
                                      "softmax's weights (`ctx.notes`), not the dropped ones")
        q = 1.0 - rate(op, sc.ctx)

        def masked(stat):
            """m x / q with independent per-coordinate masks (claim DROPOUT_FORWARD): the second moment is divided by q, the
            fourth by q^3 (kurtosis / q), E|y| = E|x|; the covariance of two uses is unchanged, so their correlation is
            multiplied by q (the diagonal stays 1)."""
            u = sc.uses_of(stat)
            within = q * u.within + (1.0 - q) * np.eye(sc.seq_len)
            across = q * u.across
            return replace(stat, rms=stat.rms / math.sqrt(q), abs_mean=stat.abs, kurt=stat.kurt / q, rho=q * stat.rho,
                           rho_across=q * (stat.rho if stat.rho_across is None else stat.rho_across),
                           uses=Uses(within, across))
        out = masked(x)
        return StepRule(lambda g: (masked(g),), abs_mean=out.abs_mean, kurt=out.kurt, uses=out.uses)

    def limit(self, op, model, xs, layer, name):
        """The mask is a fresh i.i.d. random vector of the program at every forward pass (Tensor Programs allow initial
        vectors with i.i.d. coordinates; independent of every Gaussian matrix, so even under every parity flip), and the
        op multiplies by it: m / q = 1 + rho xi with xi of mean 0 and variance 1 and the noise ratio rho = rho_0 c r^e
        (the op's factor c r^e). A constant ratio (e = 0) is the mask itself. For a fading ratio (e < 0), put
        p_r = rho^2 / (1 + rho^2). On each of a fixed number of examples, the mask is 1 + rho^2 except on an event of
        probability p_r = rho^2 + O(rho^4), where it is zero. Thus it converges in probability to
        1 + rho^2 (the first correction has order r^(2e)); its rare deviation has pointwise size Theta(1), L1 size
        Theta(r^(2e)), and L2 size Theta(r^e), but no random term survives in the fixed-batch TP limit. We retain the
        exact typical-path correction. This theorem does not cover a coordinate mask: the number of trials grows with
        the tensor, and its rare events can have a Poisson or LLN aggregate depending on that growth, so that case stays
        explicit rather than being replaced by a fixed-law particle. A per-example mask is one value per example, a global random variable of the limit, not
        averaged by a law of large numbers; a per-coordinate one is drawn per particle, which is the exact law of
        large numbers over coordinates."""
        import torch
        from ..tp.series import Series
        from ..tp.tape import Node
        x, f = xs[0], model.factor(op)
        rho = math.sqrt(op.attrs["p"] / (1 - op.attrs["p"])) * f.coef
        if not model.ctx.training or rho == 0:
            return x
        if f.exp < 0 and op.attrs["per"] == "example":
            shape = (x.shape[0],) + (1,) * (len(x.shape) - 1)
            ones = torch.ones(shape, dtype=model.dtype)
            mask = Series.of(ones) + Series.of(ones).scale(rho * rho, 2 * f.exp)
            return model.tape.bilinear(lambda a, m: a * m, x, Node(mask, x.axes, shape), x.axes, name=name)
        if f.exp != 0:
            case = "coordinate rare events" if f.exp < 0 else "a growing noise ratio"
            raise NotImplementedError(f"dropout {op.output.name}: width-varying noise ratio r^{f.exp} has no supported "
                                      f"fixed-particle series limit for {case}")
        keep = 1 / (1 + rho * rho)                       # q = 1 - p, with p = rho^2 / (1 + rho^2)
        shape = x.shape if op.attrs["per"] == "coordinate" else (x.shape[0],) + (1,) * (len(x.shape) - 1)
        drawn = (torch.rand(shape, generator=model.gen, dtype=model.dtype) < keep).to(model.dtype)
        mask = Series.of(drawn / keep)
        return model.tape.bilinear(lambda a, m: a * m, x, Node(mask, x.axes, shape), x.axes, name=name)

    # ----- the torch frontend ----------------------------------------------------------------------------------------
    def traced(self):
        """The functions that are dropout: ``F.dropout`` and the engine's `drop_path`, plus the drop-path functions of
        libraries the model has already imported (timm's, torchvision's: found in ``sys.modules``, never imported here)."""
        import torch.nn.functional as F
        return (F.dropout, drop_path) + tuple(external_drop_paths().values())

    def trace(self, builder, node, args):
        """A call is identity unless it drops: training mode and a rate p > 0 (read per build; the noise ratio
        sqrt(p / (1 - p)) may scale with the axes if p does). A per-coordinate mask (``F.dropout``, ``nn.Dropout``) or a
        per-example one (drop-path: stochastic depth); a mask shared by the whole batch (torchvision's mode "batch") and
        a drop-path without the 1 / q rescaling are not inverted dropout and are refused."""
        import torch.nn.functional as F
        from ..frontend import FrontendError

        def arg(index, key, default=None):
            return builder.literal(node, index, key, default)

        external = {fn: name for name, fn in external_drop_paths().items()}
        per = "coordinate" if node.target is F.dropout else "example"
        if node.target is F.dropout or node.target is drop_path:
            rates, training = arg(1, "p", 0.5), arg(2, "training", True)
        elif external[node.target] == "timm":
            rates, training = arg(1, "drop_prob", 0.0), arg(2, "training", False)
            if set(arg(3, "scale_by_keep", True)) != {True}:
                raise FrontendError(f"{node.name}: drop_path without scale_by_keep does not preserve the mean (not "
                                    "inverted dropout)")
        else:
            rates, training = arg(1, "p"), arg(3, "training", True)
            if set(arg(2, "mode")) != {"row"}:
                raise FrontendError(f"{node.name}: stochastic depth with one mask for the whole batch (mode 'batch') is "
                                    "not per-example dropout; only mode 'row' is supported")
        return self.dropped(builder, node, args[0], rates, training, per)

    @staticmethod
    def dropped(builder, node, x, rates, training, per: str, name: str | None = None):
        """``x`` through the dropout the call (or module) is in each build: ``rates`` and ``training`` per build, base
        first (the op is named ``name``, default the node's). Identity when no build drops."""
        from ..frontend import FrontendError, Value
        if len(set(training)) != 1:
            raise FrontendError(f"{node.name}: the training flag differs between builds")
        if not training[0] or all(p == 0 for p in rates):
            return x
        if any(not 0 < p < 1 for p in rates):
            raise FrontendError(f"{node.name}: dropout rates {rates} must all be in (0, 1) (or all 0)")
        ratio = builder.factor(*(math.sqrt(p / (1 - p)) for p in rates))
        return Value(builder.g.dropout(x.tensor, float(rates[0]), name=name or node.name, ratio=ratio, per=per),
                     list(x.axes))


def external_drop_paths() -> dict:
    """The drop-path functions of the libraries the model has already imported, by library: timm's
    ``drop_path(x, drop_prob, training, scale_by_keep)`` and torchvision's ``stochastic_depth(input, p, mode, training)``
    (looked up in ``sys.modules``: this module never imports them)."""
    import sys
    out = {}
    for name, module, function in (("timm", "timm.layers.drop", "drop_path"),
                                   ("torchvision", "torchvision.ops.stochastic_depth", "stochastic_depth")):
        found = getattr(sys.modules.get(module), function, None)
        if found is not None:
            out[name] = found
    return out


def drop_path(x, p: float = 0.5, training: bool = True):
    """Stochastic depth: one inverted-dropout mask per example (dim 0), shared over its positions and features, as the
    engine's per-example dropout executes it. Identity unless ``training`` and ``p > 0``."""
    from .. import torch_ops
    return torch_ops.dropout(x, p, per_example=True) if training and p > 0 else x


def rate(op, ctx) -> float:
    """The executed dropout rate: p = r^2 / (1 + r^2) with r = r0 x the op's factor, r0 from the base rate."""
    p0 = op.attrs["p"]
    r = math.sqrt(p0 / (1 - p0)) * ctx.factor(op)
    return r * r / (1 + r * r)
