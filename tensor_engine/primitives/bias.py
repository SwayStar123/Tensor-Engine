"""bias: x + b with a learned vector b, shared across the dims of x it does not vary along."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from .. import lineage, provenance, rulelang
from ..along import Along, checked_entries, fixed_dims, structured, summand_cosines
from ..assumptions import UNCORRELATED_COPY_GRADIENTS
from ..capture import shifted
from ..errors import DerivationError, FirstStepRefused
from ..exponents import ONE, Mono
from ..graph import Dim, Graph, Tensor
from ..lipschitz import OpBound, const, feature_axes, layout_of, no_rule, trailing
from ..rulelang import COPIES, DX, G, ONE_, UPDATE, X, Else, Need, Var, broadcast_pick, claim, present
from .base import (ALL, CARRIES, KEPT, KEYS, MASKED, PARAM, POSITION, POSITION_WISE, RELEASED, SHIFTS, SUBGAUSSIAN,
                   Dependence, Primitive, Sums, Tail, equal, heavier, mix, own_first, pairwise_contractions,
                   param_along, param_axes, passes, per_entry_support, released_zeros_stated, rescaled, same_axes,
                   scaled_tail, sign_symmetric_draw, stored_std, suffix_axes, unknown_value, weight_gradient,
                   weight_std, use_positions)
from ..netsor import Identity, Outside
from ..param_geometry import slice_bounds


def _random_bias_along(op, x, std: float, ctx):
    """The along of x + b for a zero-mean b of entry std ``std``, independent per coordinate of its own dims and
    shared along the output's other fixed axes: second moments add (x's mean diluted)."""
    out_fixed = fixed_dims(op.output.dims)
    shared = [d for d in out_fixed if d not in op.param.shape]
    if not structured(x.along) and not shared:
        mean = x.along.mean
        return Along(None if mean is None else mean * x.rms / math.hypot(x.rms, std))
    size = math.prod(ctx.size(d) for d in out_fixed)
    if x.along is None or x.along.mean is None or not checked_entries(size):
        return None
    grid = np.indices([ctx.size(d) for d in out_fixed]).reshape(len(out_fixed), -1)
    own = grid[[i for i, d in enumerate(out_fixed) if d not in shared]]
    same = np.all(own[:, :, None] == own[:, None, :], axis=0).astype(float)      # entries sharing b's coordinate
    ms = x.rms ** 2 + std ** 2
    second = (x.rms ** 2 * x.along.second(size) + std ** 2 * same) / ms
    mean = x.along.mean * x.rms / math.sqrt(ms)
    return Along(mean, second - mean ** 2)


class AddedParameter(Primitive):
    """x + b, b read at each output entry (broadcast or gathered): the rules `Bias` and `ScoreBias` share."""
    flip_sum = True             # x + b
    sums = Sums.DECLARED
    elementwise = True
    layout_preserving = True
    equivariant = True
    affine = True

    def output_layout(self, op):
        return op.inputs[0].physical_layout

    def sum_rule(self, op, d):
        """The weight gradient over its uses (`weight_gradient`), P_eff the graph's positions."""
        return (weight_gradient(op, d, use_positions(op, d.graph)),) if op.param.trainable else ()

    def entry_tail(self, op, tails):
        # x + b: b zero, or independent init entries (sub-Gaussian of O(1) variance) along the dims b varies along,
        # shared over the rest and over all of them if tied (`param_along`), joined with x's tail as operands with
        # disjoint random sources only are (`heavier`); a pretrained b has no init law
        if op.param.pretrained is not None:
            return None
        b = Tail(SUBGAUSSIAN, param_along(op, op.attrs.get("bias_dims", op.param.shape)))
        return scaled_tail(op, tails[0] if op.param.zero_init else heavier(op, tails[0], b))

    # ----- theory --------------------------------------------------------------------------------------------------
    # x + b: zero init, downstream sees its grown size (claims.ADD_FORWARD); its gradient sums over its copies
    # (claims.BROADCAST_BACKWARD_SUM), their noise read uncorrelated
    rule_set = rulelang.RuleSet(
        "bias", forward=claim("ADD_FORWARD", a=X, b=Else(Var("sigma"), Need(Var("grown"), "grown"))),
        delta=present("ADD_BOUND", a=DX, b=UPDATE),
        backward=(claim("ADD_BACKWARD", g=G),),
        param_activation=broadcast_pick(claim("BROADCAST_BACKWARD_SUM", copies=COPIES, mean=ONE_, noise=ONE_),
                                        (UNCORRELATED_COPY_GRADIENTS,)))

    def param_roles(self, op):
        return ("out",) * len(op.param.shape)               # added: it indexes the output only

    def rescaling(self, op):
        return rescaled(op, {0: 1, PARAM: 0}, equal(0, PARAM))     # x + b

    def carried(self, op):
        return op.inputs

    def stated(self, op, assumptions=None):
        return released_zeros_stated(self, op, assumptions)

    def hidden_after(self, op, hidden):
        return KEPT if hidden == MASKED else RELEASED       # -inf + b = -inf for a finite b; 0 + b is not 0 (stated)

    def dependence(self, op):
        # its input plus its own parameter: no operand pair (todo 10.1: a random bias is no lineage source)
        return Dependence()

    def own_gains(self, op):
        return own_first()                  # a bias independent of the rows

    # ----- structural zeros: x + b ------------------------------------------------------------------------------------
    def forward_zero(self, op, z, pz):
        return z[0] and pz

    def backward_zero(self, op, z, pz):
        return [False], False

    def changes(self, op, d, z0, z1, dp, pz0):
        return d[0] or dp

    def init_parity(self, op, xs, sweep):
        # x's parity where b is zero or a sign-symmetric draw read once (mean zero over it); a draw others also read
        # is a source of its own (`lineage` keeps its entries); any other b breaks x's oddness, and x's law. Under the
        # data's flips alone (`Sweep.data`) a draw is one value every position shares: a shift
        if sweep.data and _draw(op, sweep):
            return provenance.par_generic(xs[0])
        if _reread_draw(op, sweep):
            return provenance.par_merge(xs[0], provenance.source(op.param.name))
        if _shifts(op, sweep):
            return provenance.par_generic(xs[0])
        # a draw broadcast along an output axis no stored axis is added along (`_stored_axes`) adds one entry at several
        # coordinates: no one coordinate's own values flip it
        if not _draw(op, sweep):
            return xs[0]
        broadcast = set(range(len(op.output.dims))) - set(self._stored_axes(op)[1])
        return provenance.own_mixed(xs[0]) if broadcast else xs[0]

    def lineage(self, op, ins, sweep):
        # a draw is read as its own entries (a later copy or reread of them correlates them): each stored axis on the
        # output axis it is added along (`axis_links`), copies along the others, leading ones none indexes gathered (a
        # table read at fixed rows), a sliced one in its block of the stored parameter
        read = super().lineage(op, ins, sweep)
        if not _draw(op, sweep):
            return read
        stored, to = self._stored_axes(op)
        gathered = next((k for k, t in enumerate(to) if t is not None), len(to))
        along = tuple(to[gathered:])
        if None in along:
            raise DerivationError(f"bias {op.output.name!r}: stored axes {stored} added along output axes {to}: the "
                             "unlinked ones must lead (gathered rows)")
        bias = lineage.source(op.param.name, op.output.dims, along=along,
                              block=op.attrs.get("param_slice") or lineage.WHOLE, gathered=stored[:gathered])
        return lineage.merged([read, bias])

    def _stored_axes(self, op) -> tuple[tuple, list]:
        """The stored dims read (a sliced bias: its slice's) and the output axis each is added along (None: none)."""
        stored = op.attrs["bias_dims"] if op.attrs.get("param_slice") is not None else op.param.out_dims
        to = [None] * len(stored)
        for group in self.axis_links(op):
            outs = [s[1] for s in group if s[0] == "out"] or [s[2] for s in group if s[0] == "in"]  # x's axes are y's
            for slot in group:
                if slot[0] in ("param", "attr") and len(outs) == 1:
                    to[slot[2]] = outs[0]                   # a bias_dims or out_dims slot
        return tuple(stored), to

    def law(self, op, ins, sweep):
        return None if _shifts(op, sweep) else ins[0]      # plus zero or an independent Gaussian vector

    # ----- execution --------------------------------------------------------------------------------------------------
    def netsor(self, op, ctx):
        if not op.param.zero_init:
            return Outside(f"bias {op.output.name!r}: {op.param.name!r} is randomly initialised")
        return Identity()

    def channel_law(self, op, inner):
        """A zero-init bias is the identity at init."""
        return inner() if op.param.zero_init and op.param.pretrained is None else None

    def init(self, op, shape, scale, ctx):
        """Zero, as in practice, unless the graph declares the bias randomly initialised (zero_init=False)."""
        import torch
        return torch.zeros(shape) if op.param.zero_init else super().init(op, shape, scale, ctx)

    limit_masked = True

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent, coef


class Bias(AddedParameter):
    kind = "bias"
    first_step_profile = CARRIES  # `Stat.profile`: elementwise

    def gradient_support(self, op):
        # an unsliced bias receives the backward signal at every stored coordinate
        return None if op.attrs.get("param_slice") is not None else per_entry_support(op, frozenset({"param_slice"}))

    def axis_links(self, op):
        links = same_axes(op, [0])
        if op.attrs.get("param_slice") is not None:     # a slice of a larger stored bias: its axis is another space
            dims = [("attr", "bias_dims", j) for j in range(len(op.attrs["bias_dims"]))]   # x's suffix it adds to
            return links + suffix_axes(len(op.inputs[0].dims), dims)
        return links + suffix_axes(len(op.inputs[0].dims), param_axes(op, "out_dims"))

    builders = ("bias",)

    def copy_flow(self, op, copies, shared):
        keep = super().copy_flow(op, copies, shared)
        if shared or op.attrs.get("param_slice") is None:
            return keep
        rank = len(op.output.dims)              # a sliced bias indexes the axes its bias_dims link, not by a param slot
        return keep - set(range(rank - len(op.attrs["bias_dims"]), rank))

    def position_map(self, op):
        return POSITION_WISE

    @staticmethod
    def bias(graph: Graph, x: Tensor, name: str, dims: tuple[Dim, ...] | None = None, zero_init: bool = True,
             param_name: str | None = None, param_slice: tuple[Fraction, Fraction] | None = None,
             param_dims: tuple[Dim, ...] | None = None, uses: Mono = ONE) -> Tensor:
        """Add a learned vector, optionally backed by a slice of shared storage. ``uses``: its hard uses per entry of
        ``x`` outside the broadcast feature dims (a trace's batch x positions; `Graph._parameter_uses` adds those)."""
        expected = graph._suffix(x, dims)
        stored = expected if param_dims is None else param_dims
        if (param_dims is None) != (param_slice is None):
            raise ValueError(f"bias {name}: param_dims and param_slice must be specified together")
        if param_slice is not None:
            start, end = param_slice
            if (len(expected) != 1 or len(stored) != 1 or expected[0].size != stored[0].size
                    or not Fraction(0) <= start < end <= Fraction(1)):
                raise ValueError(f"bias {name}: invalid parameter slice {param_slice} for {stored} -> {expected}")
        p = graph._param(param_name or name, stored, zero_init=zero_init, shared=param_name is not None)
        attrs = {"bias_dims": expected} if param_slice is not None else {}
        return graph._op(Bias.kind, (x,), x.dims, name, param=p, param_slice=param_slice,
                         uses=graph._parameter_uses(x, expected, name=name) + uses, **attrs)

    @staticmethod
    def _slice_bounds(op, stored_size: int, expected_size: int) -> tuple[int, int]:
        owner = f"bias {op.output.name}: parameter {op.param.name!r} "
        lo, hi = slice_bounds(op.attrs["param_slice"], stored_size, owner)
        if hi - lo != expected_size:
            start, end = op.attrs["param_slice"]
            raise ValueError(f"{owner}slice {start}:{end} has size {hi - lo}, expected {expected_size}")
        return lo, hi

    def validate_shape(self, op, ctx) -> None:
        if op.attrs.get("param_slice") is not None:
            self._slice_bounds(op, ctx.size(op.param.out_dims[0]), ctx.size(op.attrs["bias_dims"][0]))

    def capture_law(self, op, laws, scales):
        return shifted(laws[0])

    rule_set = AddedParameter.rule_set      # owned here: its claims are Bias's (`claim_readers`, `rulelang.lean`)
    claims = rule_set.claims()

    def coherence_sign(self, op, own):
        # db adds its own update (`Transform.keeps_sign`); a shifted x fed to a trained matrix: no sign rule for x . x'
        return f"{op.output.name} feeds a trained matrix and has no sign rule" if own else None

    # ----- structural zeros: x + b ---------------------------------------------------------------------------------
    def invariance(self, op, out, copies):
        # a shift of x is a shift of x + b of the same kind; a change of b is a shift the same at every position
        implicit_keys = bool(pairwise_contractions(op.inputs[0]))  # seen through pair-keeping ops
        # an implicit-keys producer has no key axis to index; an explicit one is the output's last axis, which a
        # bias (indexed by a suffix of the output's dims) covers exactly when it has dims
        key_constant = implicit_keys or not op.attrs.get("bias_dims", op.param.out_dims)
        invisible = POSITION in out or (KEYS in out and key_constant)
        return [passes(out, SHIFTS), ALL if invisible else passes(out)]

    # ----- execution -----------------------------------------------------------------------------------------------
    def lipschitz_layouts(self, op):
        return True                    # entrywise, or a channel axis it checks

    def lipschitz(self, op, xs, weight, ctx):
        axis, layout = op.attrs.get("channel_axis"), layout_of(op.inputs[0])
        added = trailing(op.inputs[0]) if axis is None else (
            None if layout is None else (axis % len(layout) - len(layout),))
        if feature_axes(op.inputs[0]) != added:
            return no_rule(op, "no bound derived: no layout shows the axes it adds along are the feature axes")
        # every entry of the (sliced) bias is repeated equally often over a slot, so the slot RMS is the bias's RMS
        return OpBound(("rms",), (const(1.0),), xs[0].size_in("rms") + weight, weight=const(1.0))

    def weight_norm(self, op, w, ctx):
        if op.attrs.get("param_slice") is not None:          # its slice is its block
            lo, hi = self._slice_bounds(op, len(w), ctx.size(op.attrs["bias_dims"][0]))
            w = w[lo:hi]
        return super().weight_norm(op, w, ctx)

    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        if op.attrs.get("param_slice") is not None:
            axis = op.attrs.get("channel_axis", -1)
            lo, hi = self._slice_bounds(op, len(w), xs[0].shape[axis])
            w = w[lo:hi]
        return torch_ops.bias(xs[0], w, op.attrs.get("channel_axis"))

    def predict(self, op, xs, ctx):
        """x + m b, b drawn once (entry std sigma): independent of x and the same at every position (`mix`). A known
        deterministic b (a traced constant or kept tensor, of RMS sigma) gives the same moments exactly where x is
        zero-mean over the draw (`Context.zero_mean`: E (x + b)^2 = E x^2 + b^2); refused otherwise, and for a
        pretrained b, whose values the rules do not carry."""
        std = _init_std(op, ctx)[1]
        if std and not sign_symmetric_draw(op):
            _refuse_shift(op, ctx)
        return xs[0] if std == 0.0 else mix(xs[0], (std, 1.0))

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..step_constants import (Column, GradientLaw, Stat, StepRule, mix_uses, raised, sum_kurtosis,
                                      summand_gradient)
        ctx, p = sc.ctx, op.param
        positions = xs[0].positions
        ones = Stat(1.0, 1.0, 1.0, 1.0, 1.0, sc.constant_uses(positions), positions=positions)
        rows = ctx.numel(p.shape)
        uses = sc.uses(op, xs[0]) * ctx.numel(op.output.dims) / rows
        stored, std = _init_std(op, ctx)
        if std and not sign_symmetric_draw(op):
            raise FirstStepRefused(f"first-step coefficients of {op.output.name}: its bias {p.name} is a "
                                   f"{unknown_value(op)} at init, read as an independent zero-mean draw")

        def gradient(g):                                            # claims.BROADCAST_BACKWARD_SUM, x = 1
            return GradientLaw(rows, (Column(1, uses, uses ** 0.5),), ctx.multiplier(op), g, uses, False, ones,
                               stored, coherence=sc.coherence(op, ones, g))
        if std == 0.0:                                              # claims.ADD_BACKWARD
            return StepRule(lambda g: (g,), abs_mean=xs[0].abs, gradient=gradient, kurt=xs[0].kurt, inherit=True,
                            structured=True, along=xs[0].along, atom=xs[0].atom, row_atom=xs[0].row_atom)
        # x plus an independent zero-mean Gaussian b shared by every use: uses mixed by energy (the constant's all
        # correlated), the kurtosis exact; E|y| a Gaussian's of the predicted RMS (exact for a Gaussian or zero x, else
        # read as `add` reads a sum); entries independent along fixed axes where x's are, x's mean diluted
        b = Stat(abs(std), 1.0, uses=sc.constant_uses(positions), positions=positions)
        # the gradient's radial share is along the output, of which x is one summand (b zero-mean: no cross term)
        cosine = summand_cosines([(xs[0].along, xs[0].rms), (Along(0.0), abs(std))])[0]
        return StepRule(lambda g: (summand_gradient(g, cosine),), gradient=gradient,
                        kurt=sum_kurtosis(xs[0], b), uses=mix_uses(sc, [(xs[0], xs[0].rms ** 2), (b, std ** 2)]),
                        structured=True, along=_random_bias_along(op, xs[0], std, ctx),
                        **raised(xs[0], std * std))     # by the init's mean square

    def limit(self, op, model, xs, layer, name):
        parameter = model.param(op, layer)
        if op.attrs.get("param_slice") is not None:
            size = model.shape.size(model.graph, op.param.out_dims[0].name)
            expected = model.shape.size(model.graph, op.attrs["bias_dims"][0].name)
            lo, hi = self._slice_bounds(op, size, expected)
            parameter = model.fixed_map(parameter, lambda value: value[lo:hi],
                                              (op.attrs["bias_dims"][0],), f"{name}.parameter_slice")
        return model.tape.add(xs[0], parameter, name)


def _init_std(op, ctx) -> tuple[float, float]:
    """(stored, effective) entry std of the bias at init (`stored_std`, `weight_std`); 0 for a zero-init one
    (`Bias.init`)."""
    return (0.0, 0.0) if op.param.zero_init else (stored_std(op, ctx), weight_std(op, ctx))


def _refuse_shift(op, ctx) -> None:
    """Refuse a deterministic bias's moments unless its values are known (not pretrained) and its input is zero-mean
    over the draw (`Context.zero_mean`): then x + b's RMS and correlation are `mix`'s with b's power exactly."""
    if op.param.pretrained is not None:
        raise DerivationError(f"{op.output.name}: its bias {op.param.name} is a pretrained value, whose RMS the rules "
                              "do not carry")
    if ctx.zero_mean is None or not ctx.zero_mean(op.inputs[0].name):
        raise DerivationError(f"{op.output.name}: its bias {op.param.name} is a {unknown_value(op)} at init on an "
                              "input not certified zero-mean: E (x + b)^2 reads E x b")


def _shifts(op, sweep) -> bool:
    """Whether the bias is neither zero nor a sign-symmetric draw at init (a traced "const" or "rescaled" law, a
    pretrained value)."""
    p = op.param
    return p.name not in sweep.out.zero and not sign_symmetric_draw(op)


def _draw(op, sweep) -> bool:
    """Whether the bias is a sign-symmetric draw at init (neither zero nor `_shifts`)."""
    return op.param.name not in sweep.out.zero and not _shifts(op, sweep)


def _reread_draw(op, sweep) -> bool:
    """Whether the bias is a `_draw` whose entries another read also sees (`provenance.reread_params`): a flip of x and
    of b together is then no symmetry ((A x + b) b keeps b^2 under A's flip), so b is a source."""
    return _draw(op, sweep) and op.param.name in sweep.out.reread
