"""bias: x + b with a learned vector b, shared across the dims of x it does not vary along; or, indexed, a learned
table whose row each (query, key) entry of a pairwise tensor reads through a fixed index table (a learned score bias,
e.g. T5's relative-position buckets)."""
from __future__ import annotations

from fractions import Fraction

from .. import rulelang
from ..capture import shifted
from ..graph import Dim, Graph, Tensor
from ..lipschitz import OpBound, const, feature_axes, layout_of, no_rule, trailing
from ..rulelang import COPIES, DX, G, NOTHING, ONE_, X, Else, Flag, If, Need, Var, broadcast_pick, claim, present
from .base import ALL, KEYS, POSITION, SHIFTS, Primitive, UnsupportedFirstStepError, passes, visible_keys
from .dependence import param_copies, pointwise


class Bias(Primitive):
    kind = "bias"
    elementwise = True
    layout_preserving = True
    equivariant = True
    affine = True

    builders = ("bias",)

    def output_layout(self, op):
        return op.inputs[0].physical_layout

    @staticmethod
    def bias(graph: Graph, x: Tensor, name: str, dims: tuple[Dim, ...] | None = None, zero_init: bool = True,
             param_name: str | None = None, param_slice: tuple[Fraction, Fraction] | None = None,
             param_dims: tuple[Dim, ...] | None = None, table: Dim | None = None,
             index: tuple[tuple[int, ...], ...] | None = None) -> Tensor:
        """Add a learned vector, optionally backed by a slice of shared storage. With ``table`` (a fixed dim) and
        ``index``: b is stored (table, *dims) and the (query q, key k) entry of the pairwise ``x`` reads row
        ``index[q][k]`` (-1: none, an entry the attention masks)."""
        p = graph.params.get(param_name) if param_name else None
        expected = () if table is not None and dims == () else graph._suffix(x, dims)   # a table shared by every dim
        stored = expected if param_dims is None else param_dims
        if (param_dims is None) != (param_slice is None):
            raise ValueError(f"bias {name}: param_dims and param_slice must be specified together")
        if (table is None) != (index is None) or table is not None and param_slice is not None:
            raise ValueError(f"bias {name}: table and index are specified together, without a parameter slice")
        attrs = {}
        if table is not None:
            if table.size.powers:
                raise ValueError(f"bias {name}: the index table's rows {table} must be a fixed dim")
            rows = {row for keys in index for row in keys}
            if len({len(keys) for keys in index}) != 1 or min(rows) < -1 or (
                    table.base_size is not None and max(rows) >= table.base_size):
                raise ValueError(f"bias {name}: index must be a rectangular (query, key) table of rows of {table}")
            stored = (table, *expected)
            attrs["index_table"] = tuple(tuple(int(row) for row in keys) for keys in index)
        if param_slice is not None:
            start, end = param_slice
            if (len(expected) != 1 or len(stored) != 1 or expected[0].size != stored[0].size
                    or not Fraction(0) <= start < end <= Fraction(1)):
                raise ValueError(f"bias {name}: invalid parameter slice {param_slice} for {stored} -> {expected}")
        if p is not None and p.out_dims != stored:
            raise ValueError(f"bias {name}: shared parameter {p.name!r} has shape {p.out_dims}, expected {stored}")
        if p is None:
            p = graph._param(param_name or name, stored, zero_init=zero_init)
        if param_slice is not None:
            attrs["bias_dims"] = expected
        return graph._op(Bias.kind, (x,), x.dims, name, param=p, param_slice=param_slice,
                         uses=graph._parameter_uses(x, expected, name=name), **attrs)

    @staticmethod
    def _slice_bounds(op, stored_size: int, expected_size: int) -> tuple[int, int]:
        start, end = op.attrs["param_slice"]
        if ((stored_size * start.numerator) % start.denominator
                or (stored_size * end.numerator) % end.denominator):
            raise ValueError(f"bias {op.output.name}: parameter {op.param.name!r} slice {start}:{end} "
                             f"has non-integral endpoints at stored size {stored_size}")
        lo = stored_size * start.numerator // start.denominator
        hi = stored_size * end.numerator // end.denominator
        if hi - lo != expected_size:
            raise ValueError(f"bias {op.output.name}: parameter {op.param.name!r} slice {start}:{end} "
                             f"has size {hi - lo}, expected {expected_size}")
        return lo, hi

    def validate_shape(self, op, ctx) -> None:
        index = op.attrs.get("index_table")
        if index is not None and max(row for keys in index for row in keys) >= ctx.size(op.param.out_dims[0]):
            raise ValueError(f"bias {op.output.name}: index table reads beyond the {op.param.out_dims[0]} rows")
        if op.attrs.get("param_slice") is not None:
            self._slice_bounds(op, ctx.size(op.param.out_dims[0]), ctx.size(op.attrs["bias_dims"][0]))

    def capture_law(self, op, laws, scales):
        return shifted(laws[0])

    # ----- theory --------------------------------------------------------------------------------------------------
    # x + b: zero init, downstream sees its grown size (claims.ADD_FORWARD); its gradient sums over its copies
    # (claims.BROADCAST_BACKWARD_SUM)
    rule_set = rulelang.RuleSet(
        "bias", forward=claim("ADD_FORWARD", a=X, b=Else(Var("sigma"), Need(Var("grown"), "grown"))),
        delta=present("ADD_BOUND", a=DX, b=If(Flag("has_param"), Var("mu"), NOTHING)),
        backward=(claim("ADD_BACKWARD", g=G),),
        param_activation=broadcast_pick(claim("BROADCAST_BACKWARD_SUM", copies=COPIES, mean=ONE_, noise=ONE_)))
    claims = rule_set.claims()

    def param_roles(self, op):
        return ("out",) * len(op.param.shape)               # added: it indexes the output only

    def carried(self, op):
        return op.inputs

    def visible_keys(self, op):
        return visible_keys(op.inputs[0])       # a finite shift keeps a key restriction's -inf entries

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]

    # ----- structural zeros: x + b ---------------------------------------------------------------------------------
    def invariance(self, op, out, copies):
        # a shift of x is a shift of x + b of the same kind; a change of b is a shift the same at every position
        from . import of                  # cycle: primitives imports bias
        producer = op.inputs[0].producer
        implicit_keys = producer is not None and of(producer).bilinear_score
        # an implicit-keys producer has no key axis to index; an explicit one is the output's last axis, which a
        # bias (indexed by a suffix of the output's dims) covers exactly when it has dims
        index = op.attrs.get("index_table")
        if index is None:
            key_constant = implicit_keys or not op.attrs.get("bias_dims", op.param.out_dims)
            invisible = POSITION in out or (KEYS in out and key_constant)
        else:                             # a change of b is constant along the keys where each query reads one row
            key_constant = all(len(set(keys)) == 1 for keys in index)
            invisible = (POSITION in out and len({row for keys in index for row in keys}) == 1
                         or KEYS in out and key_constant)
        return [passes(out, SHIFTS), ALL if invisible else passes(out)]

    def forward_zero(self, op, z, pz):
        return z[0] and pz

    def backward_zero(self, op, z, pz):
        return [False], False

    def changes(self, op, d, z0, z1, dp, pz0):
        return d[0] or dp

    def init_parity(self, op, xs, sweep):
        return xs[0]                        # b is deterministic at init

    # ----- execution -----------------------------------------------------------------------------------------------
    def lipschitz_layouts(self, op):
        return True                    # entrywise, or a channel axis it checks

    def lipschitz(self, op, xs, weight, ctx):
        if "index_table" in op.attrs:
            return no_rule(op, "no bound derived: an index table repeats its rows unequally over a slot")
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

    def demand(self, op, step, out):
        import torch
        return pointwise(step, out), param_copies(step, out, [torch.zeros(step.shapes[0], dtype=torch.float64)])

    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        if op.attrs.get("param_slice") is not None:
            axis = op.attrs.get("channel_axis", -1)
            lo, hi = self._slice_bounds(op, len(w), xs[0].shape[axis])
            w = w[lo:hi]
        if "index_table" in op.attrs:
            return torch_ops.indexed_bias(xs[0], w, op.attrs["index_table"])
        return torch_ops.bias(xs[0], w, op.attrs.get("channel_axis"))

    def predict(self, op, xs, ctx):
        return xs[0]

    def init(self, op, shape, scale, ctx):
        """Zero, as in practice, unless the graph declares the bias randomly initialised (zero_init=False)."""
        import torch
        return torch.zeros(shape) if op.param.zero_init else super().init(op, shape, scale, ctx)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..step_constants import Column, GradientLaw, Stat, StepRule
        if "index_table" in op.attrs:
            raise UnsupportedFirstStepError(op.kind, op, "an index table's rows see unequal pair counts, and a random "
                                                         "table makes the scores of a row dependent")
        ctx, p = sc.ctx, op.param
        positions = xs[0].positions
        ones = Stat(1.0, 1.0, 1.0, 1.0, 1.0, sc.constant_uses(positions), positions=positions)
        rows = ctx.numel(p.shape)
        uses = sc.uses(op, xs[0]) * ctx.numel(op.output.dims) / rows

        def gradient(g):                                            # claims.BROADCAST_BACKWARD_SUM, x = 1
            return GradientLaw(rows, (Column(1, uses, uses ** 0.5),), ctx.multiplier(op), g, uses, False, ones,
                               coherence=sc.coherence(op, ones, g))
        return StepRule(lambda g: (g,), abs_mean=xs[0].abs, gradient=gradient, kurt=xs[0].kurt, inherit=True)  # claims.ADD_BACKWARD

    def limit(self, op, model, xs, layer, name):
        if "index_table" in op.attrs:
            raise NotImplementedError(f"bias {op.output.name}: an index table over (query, key) pairs has no tape rule")
        parameter = model.param(op, layer)
        if op.attrs.get("param_slice") is not None:
            size = model.shape.size(model.graph, op.param.out_dims[0].name)
            expected = model.shape.size(model.graph, op.attrs["bias_dims"][0].name)
            lo, hi = self._slice_bounds(op, size, expected)
            parameter = model.fixed_map(parameter, lambda value: value[lo:hi],
                                              (op.attrs["bias_dims"][0],), f"{name}.parameter_slice")
        return model.tape.add(xs[0], parameter, name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent, coef
