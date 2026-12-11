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

import functools
import math
from dataclasses import replace
from typing import Literal, get_args

from .. import rulelang, rules
from ..assumptions import Stated
from ..capture import averaged
from ..errors import FirstStepRefused, LimitRefusal
from ..exponents import ONE, Mono
from ..graph import Graph, Tensor
from ..lipschitz import factor, scaled
from ..rulelang import DX, G, K, NOTHING, X, And, Cat, Do, Flag, If, Or, Require, Str, StrIn, claim, present, str_eq
from ..index_maps import IndexMap, Map
from .base import (first_order, CARRIES, NARROWED, ZERO, Dependence, Primitive, Sums, own_first, rescaled, same_axes,
                   weights_logits)

NOISE_CHANNEL = {"coordinate": rules.Channel.NOISE, "example": rules.Channel.EXAMPLE_NOISE}   # mask granularity -> channel
Per = Literal["coordinate", "example"]
PER = get_args(Per)
NOISE = StrIn(Str("channel"), tuple(c.value for c in rules.NOISE_CHANNELS))
# the context's channel is the one the op's own mask injects its noise into (`Dropout.noise_channel`)
OWN_CHANNEL = functools.reduce(Or, (And(str_eq(Str("per"), per), str_eq(Str("channel"), channel.value))
                                    for per, channel in NOISE_CHANNEL.items()))

MASK_INDEPENDENCE = Stated(
    "fresh masks",
    "a dropout mask is drawn fresh every step, independently per block and of the inputs and weights; per coordinate "
    "(independent across coordinates, positions and examples) or per example (one value per example, shared over "
    "its positions and features). Scales are second moments: for a growing ratio r (keep probability -> 0) the kept "
    "entries are rare and large, and an RMS reading of 'entries O(1)' says less",
    consequence=("dropout_forward", "dropout_noise", "dropout_fresh_pair"))

MASK_INDEPENDENT_GRADIENT = Stated(
    "mask-independent gradient",
    "the backward rule reads the input gradient m g / q with claims.DROPOUT_FORWARD, which needs the mask independent "
    "of the output gradient g; in a real backward pass g = dL/dy depends on the mask through the downstream "
    "computation, so this is an approximation (exact for a loss linear in y, and asymptotically when the mask's "
    "effect on g is spread over many coordinates)",
    consequence=("dropout_forward",))


class Dropout(Primitive):
    kind = "dropout"
    reads_moments = True
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_profile = CARRIES  # `Stat.profile`: a per-coordinate mask
    elementwise = True
    layout_preserving = True

    def keeps_entries(self, op):
        return False

    def index_map(self, op):
        return IndexMap((Map(passes=True),), None)      # a fresh mask per entry

    def axis_links(self, op):
        return same_axes(op, [0])

    assumes = (MASK_INDEPENDENCE, MASK_INDEPENDENT_GRADIENT)

    builders = ("dropout",)

    sums = Sums.NONE  # elementwise

    @staticmethod
    def dropout(graph: Graph, x: Tensor, p: float = 0.1, name: str | None = None, ratio: Mono | None = ONE,
                per: Per = "coordinate", free_axes: tuple[str, ...] | None = None) -> Tensor:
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
    rule_set = rulelang.RuleSet(
        "dropout",
        # a derived ratio (an LP variable): the desideratum, noise at most the signal at the op's own output
        forward=Do(If(Flag("factor_unknown"), Require(K, "{name}: the mask's noise is at most its signal (r = O(1))"),
                      NOTHING),
                   claim("DROPOUT_FORWARD", x=X, ratio=K)),
        # input noise is masked as the input is (second moment times 1 + r^2, claims.DROPOUT_FORWARD), and the op's own
        # channel gets the fresh noise of the input at its trained scale (which bounds its change, so this also holds
        # the masked part of a change, r dx: noise, independent over blocks). A change: its mean passes with factor
        # exactly 1 (a fresh mask has mean 1, claims.DROPOUT_FRESH_PAIR); its masked part is the noise above
        delta=If(NOISE,
                 Cat(present("DROPOUT_FORWARD", x=DX, ratio=K),
                     If(OWN_CHANNEL, claim("DROPOUT_NOISE", x=X, ratio=K), NOTHING)),
                 DX),
        # m g / q: the same identity
        backward=(claim("DROPOUT_FORWARD", x=G, ratio=K),))
    claims = rule_set.claims()

    def noise_channel(self, op):
        return NOISE_CHANNEL[op.attrs["per"]]

    def rescaling(self, op):
        return rescaled(op, {0: 1})  # m x / q

    def hidden_after(self, op, hidden):
        return NARROWED if hidden == ZERO else None     # a zero weight stays 0, a dropped one joins it; -inf 0 is NaN

    def linear_inputs(self, op):
        return (0,)

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        return Dependence()     # a mask drawn independently of every source

    def logits(self, op):
        return weights_logits(op.inputs[0])    # the mask's departure is independent of every source

    def own_gains(self, op):
        return own_first()                  # the mask's mean is 1, independent of the rows

    # ----- structural zeros: m x / q -------------------------------------------------------------------------------
    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0]                        # odd in x; the mask is independent of every source

    def constants(self, op, step):
        return step.constants[0].where(step.constants[0] == 0, float("nan"))     # a random mask keeps zeros only

    # ----- execution -----------------------------------------------------------------------------------------------
    def lipschitz_layouts(self, op):
        return True                    # entrywise

    def lipschitz(self, op, xs, weight, ctx):
        # for one mask (the same draw at both points) m x / q scales each entry by 0 or 1 / q; eval mode: the identity
        p0 = op.attrs["p"]                # 1 / (1 - p) = 1 + r^2, r = r0 x the factor (`rate`)
        return scaled(xs[0], 1 + p0 / (1 - p0) * factor(ctx, op) ** 2 if ctx.training else 1.0)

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
                raise FirstStepRefused("prediction of dropout on attention probabilities: dropped softmax weights "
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
        from .. import lost
        from ..along import Along, fixed_size
        from ..step_constants import StepRule
        from ..use_kernels import Uses
        import numpy as np

        x = xs[0]
        if not sc.ctx.training:
            return StepRule(lambda g: (g,), abs_mean=x.abs, kurt=x.kurt, inherit=True, structured=True, along=x.along)
        if op.attrs["per"] != "coordinate":
            raise FirstStepRefused("first-step coefficients of dropout with one mask per example: the mask scales a whole "
                                   "example's gradient at once, so the gradient entries are not independent given the mask")
        if op.inputs[0] in sc.ctx.notes:
            raise FirstStepRefused("first-step coefficients of dropout on attention probabilities: attend reads the "
                                   "softmax's weights (`ctx.notes`), not the dropped ones")
        q = 1.0 - rate(op, sc.ctx)
        rows = fixed_size(op.output.dims, sc.ctx)

        def along(a):
            if q == 1 or a is None:
                return a
            mean = None if a.mean is None else math.sqrt(q) * a.mean
            if a.cov is None:
                return Along(mean)
            if a.mean is None:
                return None
            return Along(mean, q * a.cov + (1.0 - q) * np.diag(np.diag(a.cov) + a.mean ** 2))

        def masked(stat):
            """m x / q with independent per-coordinate masks (claim DROPOUT_FORWARD): the second moment is divided by q, the
            fourth by q^3 (kurtosis / q), E|y| = E|x|; the covariance of two uses is unchanged, so against the variances
            (each divided by q) it is multiplied by q, and each position's variance stays its share."""
            u = sc.uses_of(stat)
            within = q * u.within + (1.0 - q) * np.diag(np.diag(u.within))
            across = q * u.across_matrix
            return replace(stat, rms=stat.rms / math.sqrt(q), abs_mean=stat.abs, kurt=stat.kurt / q, rho=q * stat.rho,
                           rho_across=q * (stat.rho if stat.rho_across is None else stat.rho_across),
                           uses=Uses(within, across), score_rows=None, shared_scale=stat.shared_scale if q == 1 else ())
        out = masked(x)

        def backward(g):
            unknown = g.lost is not None and g.lost.unknown     # carried: the mask keeps it underived
            moments = g.lost if q == 1 or unknown else lost.only_if_empty(g.lost)
            if (q != 1 and not unknown and g.lost is not None and not g.lost.empty and not g.lost.own_only
                    and not g.lost.stored):
                pair = np.full((rows, rows), q)
                np.fill_diagonal(pair, q + (1.0 - q))
                moments = lost.transformed(g.lost, lambda a: a * (pair / math.sqrt(q)))
                if moments.deficit is not None:
                    moments = replace(moments, deficit=moments.deficit * (pair / q))
            out = replace(masked(g), along=along(g.along))
            return (out.with_lost(moments, "the dropout mask does not transport these lost directions"),)
        return StepRule(backward, abs_mean=out.abs_mean, kurt=out.kurt, uses=out.uses,
                        structured=True, along=along(x.along),
                        **({} if q == 1 else _dropped(xs[0], q)))

    def limit(self, op, model, xs, layer, name):
        """For fixed-batch per-example dropout with ``e < 0``, the no-drop path has mask ``1 + rho^2``; retain its
        ``r^(2e)`` correction. Reject coordinate masks because their growing trial count needs a separate aggregate
        limit."""
        import torch
        from ..tp.series import Series, WINDOW
        x, f = xs[0], model.factor(op)
        rho = math.sqrt(op.attrs["p"] / (1 - op.attrs["p"])) * f.coef
        if not model.ctx.training or rho == 0:
            return x
        if f.exp < 0 and op.attrs["per"] == "example":
            if 2 * f.exp < -WINDOW:
                raise LimitRefusal(
                    f"dropout {op.output.name}: fading per-example correction r^{2 * f.exp} exceeds the "
                    f"series window r^-{WINDOW}"
                )
            shape = (x.shape[0],) + (1,) * (len(x.shape) - 1)
            ones = torch.ones(shape, dtype=model.dtype)
            mask = Series.of(ones) + Series.of(ones).scale(rho * rho, 2 * f.exp)
            return _masked(model, x, mask, shape, name)
        if f.exp != 0:
            case = "coordinate rare events" if f.exp < 0 else "a growing noise ratio"
            raise LimitRefusal(f"dropout {op.output.name}: width-varying noise ratio r^{f.exp} has no supported "
                               f"fixed-particle series limit for {case}")
        keep = 1 / (1 + rho * rho)                       # q = 1 - p, with p = rho^2 / (1 + rho^2)
        shape = x.shape if op.attrs["per"] == "coordinate" else (x.shape[0],) + (1,) * (len(x.shape) - 1)
        noise = torch.rand(shape, generator=model.stream(f"op {op.output.name}"), dtype=model.dtype)
        drawn = (noise < keep).to(model.dtype)
        mask = Series.of(drawn / keep)
        return _masked(model, x, mask, shape, name)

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
        from ..errors import FrontendError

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
        from ..errors import FrontendError
        if len(set(training)) != 1:
            raise FrontendError(f"{node.name}: the training flag differs between builds")
        if not training[0] or all(p == 0 for p in rates):
            return x
        if any(not 0 < p < 1 for p in rates):
            raise FrontendError(f"{node.name}: dropout rates {rates} must all be in (0, 1) (or all 0)")
        ratio = builder.factor(*(math.sqrt(p / (1 - p)) for p in rates))
        return replace(x, tensor=builder.g.dropout(x.tensor, float(rates[0]), name=name or node.name, ratio=ratio,
                                                   per=per))       # an entrywise mask keeps the layout

    # ----- validation ------------------------------------------------------------------------------------------------
    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase, powered_seeds
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES,          # 11 seeds needed: width-adam's own W_out
                               kwargs=(("base", {"in": 16, "hidden": 64, "out": 8}), ("seq", 8), ("batch", 2),
                                       ("seeds", powered_seeds(11))))


def conformance_graph() -> Graph:
    """A relu MLP with a constant-rate dropout after each hidden activation."""
    from ..model_zoo.models import dropout_mlp
    return dropout_mlp()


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


def _dropped(x, kept: float) -> dict:
    """A mask's atoms: entries at 0 on top of the input's per-entry mass, no floor; a row at its atom stays there only
    as the zero row (floor 0)."""
    from ..step_constants import PointMass
    held = 0.0 if x.atom is None else x.atom.mass
    return {"atom": PointMass(1.0 - kept * (1.0 - held), zero=x.atom is None or x.atom.zero),
            "row_atom": None if x.row_atom is None else PointMass(x.row_atom.mass, zero=x.row_atom.zero)}


def _masked(model, x, mask, shape: tuple, name: str):
    """x times a fixed mask series, exact (no sampled mean): a drawn mask, or the fading per-example branch's
    deterministic no-drop mask 1 + rho^2 r^(2e) in place of a draw (its rare drops are not drawn: `limit`'s
    approximation)."""
    from ..tp.tape import Node
    return model.tape.bilinear(lambda a, m: a * m, x, Node.leaf(mask, x.axes, shape), x.axes, name=name)
