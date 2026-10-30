"""grouped: a stack of independent matrices, y[g] = W[g] x (broadcast input) or y[g] = W[g] x[g] (batched input).

The parameter has dims group + out + in (`Param.group_dims`); each member is its own (out x in) matrix, so its fans,
its init, its update geometry (Muon orthogonalises per member, a sphere is per member) are a member's. This covers
mixture-of-experts experts (with `route`), a block-diagonal (grouped) projection, and per-head blocks of a projection
written as a group over heads (per-head Muon): the same function as a linear map, with a different matrix structure.

Every rule is the linear map's on one member (`primitives.linear`: the fans exclude the group), except the backward of
a broadcast use: its input's gradient sums the members' contributions, dx = sum_g W_g^T dy_g. Written as one stacked
(G out x in) matrix this is a linear backward, so its random part reads claims.LINEAR_BACKWARD_RANDOM with the stacked
fan-out G x out. Its grown part (the members' accumulated updates) acts along the shared input's directions, aligned
across members (stated); when only k of the G members receive a gradient at a position (a routed group: `Graph.route`
sets the op's ``support`` = k from the dims), that aligned sum is supported on the k active members
(claims.SPARSE_ALIGNED_SUM): (k + G) / 2 over the gradient's RMS taken over all members, not G. A batched use sums
nothing over the members (each member's input gradient is its own output gradient's): the linear map's rule.
"""
from __future__ import annotations

from dataclasses import replace

from ..assumptions import GradientScale, Stated
from ..claims import LINEAR_BACKWARD_RANDOM, SPARSE_ALIGNED_SUM
from ..exponents import ONE, Mono, mono_max
from ..graph import Dim, Graph, Tensor, as_dims
from .linear import Linear, sparse_grown, spatial

ALIGNED_MEMBERS = Stated(
    "aligned members",
    "a broadcast group's members' grown parts (their accumulated updates) act on the output gradient along the shared "
    "input's past directions, so their contributions to the input's gradient are aligned across the members that "
    "receive a gradient (a coherent sum over them, claims.SPARSE_ALIGNED_SUM attained); members trained on unrelated "
    "inputs would add incoherently")


class Grouped(Linear):
    kind = "grouped"

    claims = ("LINEAR_BACKWARD_RANDOM", SPARSE_ALIGNED_SUM.name.upper())  # plus the linear map's per-member claims
    assumes = (ALIGNED_MEMBERS,)

    builders = ("grouped", "grouped_conv")

    @staticmethod
    def grouped(graph: Graph, x: Tensor, group: Dim, out: Dim | tuple[Dim, ...], name: str, zero_init: bool = False,
                positions: Mono | None = None, uses: Mono | None = None) -> Tensor:
        """A stack of independent matrices of shape (group, *out, *in), one per member of ``group``. Batched if x's
        leading dim is ``group`` (y[g] = W[g] x[g], x dims (group, *in)), else broadcast (y[g] = W[g] x, x dims
        (*in)). Output dims (group, *out). ``positions``: P_eff of the weight gradient; ``uses``: its hard use count
        (both default to the graph's)."""
        out = as_dims(out)
        batched = bool(x.dims) and x.dims[0] == group
        in_dims = x.dims[1:] if batched else x.dims
        if not in_dims:
            raise ValueError(f"grouped {name}: the input has no feature dims to contract")
        p = graph._param(name, out, in_dims, zero_init=zero_init, group_dims=(group,))
        return graph._op(Grouped.kind, (x,), (group,) + out, name, param=p, transpose=False, factor=ONE,
                         batched=batched,
                         positions=graph.positions if positions is None else positions,
                         uses=graph._parameter_uses(x, x.dims, uses, name))

    @staticmethod
    def grouped_conv(graph: Graph, x: Tensor, group: Dim, out: Dim, inp: Dim, kernel: Dim, name: str,
                     zero_init: bool = False, positions: Mono | None = None, uses: Mono | None = None) -> Tensor:
        """Independent maps with member fan-in ``inp * kernel``; spatial positions are implicit."""
        p = graph._param(name, (out,), (inp, kernel), zero_init=zero_init, group_dims=(group,))
        return graph._op(Grouped.kind, (x,), (group, out), name, param=p, transpose=False, factor=ONE,
                         batched=True, kernel=kernel,
                         positions=graph.positions if positions is None else positions,
                         uses=graph._parameter_uses(x, x.dims, uses, name))

    def capture_law(self, op, laws, scales):
        return laws[0]

    def sum_rule(self, op, d):
        """The linear map's per member; a broadcast use's input gradient also sums over the members (dx = sum_g W_g^T
        dy_g: G x fan-out terms, its gain from this backward rule, `ALIGNED_MEMBERS`)."""
        sums = super().sum_rule(op, d)
        if op.attrs["batched"]:
            return sums
        return tuple(replace(s, length=op.param.group + s.length, assumes=s.assumes + (ALIGNED_MEMBERS,))
                     if s.what == "input gradient" else s for s in sums)

    # ----- theory: the linear map's per member; a broadcast use's backward sums over the members --------------------
    def backward(self, op, xs, g, p, factor, a):
        if op.attrs["batched"]:
            return super().backward(op, xs, g, p, factor, a)   # dx[g] = W_g^T dy[g]: no sum over the members
        fi, fo = op.param.fan_in, op.param.fan_out
        members = op.param.group
        over = op.attrs.get("support_over")
        active = members if over is None else op.attrs["support"]
        if over is not None and over not in op.param.group_dims:
            raise NotImplementedError(f"{op.output.name}: routed over {over}, not over its group")
        terms = []
        if p.sigma is not None:     # the stacked matrix's random part: CLT over its G x out rows
            terms += LINEAR_BACKWARD_RANDOM.exponent(sigma=p.sigma, fan_out=members + fo, g=g, factor=factor)
        if p.grown is not None and (a.gradient_scale == GradientScale.TRAINING or p.sigma is None):
            # each member's grown part on its own gradient (the linear map's action, fans swapped, per member: its own
            # update structure), then an aligned sum over the active members of a gradient whose RMS is over all
            terms += sparse_grown(op, g, p, factor, a, fi, fo, members, active)
        return [mono_max(terms)]

    def carried(self, op):
        return ()                           # a new coordinate space per member

    def constants(self, op, step):
        if "kernel" in op.attrs:
            from .dependence import convolution_constants
            return convolution_constants(step, **spatial(op, step.ctx))
        import math
        from .dependence import zero_unless
        n_group, n_out, n_in = (len(d) for d in (op.param.group_dims, op.param.out_dims, op.param.in_dims))
        G = math.prod(step.w_shape[:n_group])
        x = step.nonzero(0)
        lead = step.out_shape[:len(step.out_shape) - n_group - n_out]
        if op.attrs["batched"]:     # a member's outputs are zero where its own input is
            reached = x.reshape(*lead, G, -1).any(-1)
        else:
            reached = x.reshape(*lead, -1).any(-1, keepdim=True).expand(*lead, G)
        return zero_unless(reached.reshape(*lead, *step.w_shape[:n_group], *[1] * n_out), step.out_shape)

    def demand(self, op, step, out):
        from .dependence import convolution, einsum
        if "kernel" in op.attrs:
            x, w = convolution(step, out, **spatial(op, step.ctx))
            return [x], w.reshape(step.w_shape)
        # y[..., g, o] = sum_i W[g, o, i] x[..., (g,) i] (`torch_ops.grouped`): every output of a member reads every
        # input feature it multiplies; W[g, o, i] is read where a demanded output meets an input not an exact zero
        import math
        n_group, n_out, n_in = (len(d) for d in (op.param.group_dims, op.param.out_dims, op.param.in_dims))
        G, O = math.prod(step.w_shape[:n_group]), math.prod(step.w_shape[n_group:n_group + n_out])
        y = out.reshape(*out.shape[:out.dim() - n_group - n_out], G, O)
        x = step.nonzero(0)
        if op.attrs["batched"]:
            x = x.reshape(*x.shape[:x.dim() - n_group - n_in], G, -1)
            read, w = y.any(-1, keepdim=True).expand(x.shape), einsum("...go,...gi->goi", y, x)
        else:
            x = x.reshape(*x.shape[:x.dim() - n_in], -1)
            read, w = y.any((-2, -1))[..., None].expand(x.shape), einsum("...go,...i->goi", y, x)
        return [read.reshape(step.shapes[0])], w.reshape(step.w_shape)

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        if "kernel" in op.attrs:
            from .. import torch_ops
            attrs = spatial(op, ctx)
            return torch_ops.convolution(xs[0], w, ctx.factor(op), **attrs)
        from .. import torch_ops
        p = op.param
        return torch_ops.grouped(xs[0], w, len(p.group_dims), len(p.out_dims), len(p.in_dims),
                                 op.attrs["batched"], ctx.factor(op))

    # ----- frontend ------------------------------------------------------------------------------------------------
    def traced(self):
        return (grouped_linear,)

    def trace(self, builder, node, args):
        from ..frontend import Axis, FrontendError, Value
        x, weight = args[0], args[1]
        if not (isinstance(weight, Value) and weight.kind == "param"):
            raise FrontendError(f"{node.name}: grouped_linear's weight must be a parameter (G, out, in)")
        w_node = node.args[1]
        shapes = builder.shapes(w_node)
        if len(shapes[0]) != 3:
            raise FrontendError(f"{node.name}: grouped_linear's weight must have shape (G, out, in)")
        group, out, inp = (builder.dim(*(s[k] for s in shapes)) for k in range(3))
        feats = builder.feat_dims(x.axes)
        (batched,) = set(builder.literal(node, 2, "batched", False))
        if batched and not (len(x.axes) >= 2 and x.axes[-2].role == "feat" and x.axes[-2].dim == group):
            raise FrontendError(f"{node.name}: batched, but the input's axis before its features is not the group")
        if not feats or feats[-1] != inp:
            raise FrontendError(f"{node.name}: the input's last feature axis is not the weight's fan-in")
        name = weight.param
        builder.record_param(name, builder.params[0][name])
        if name in builder.g.params:
            raise FrontendError(f"{node.name}: grouped weight {name} used twice (tied grouped weights are not supported)")
        x_tensor = x.tensor
        lead = (group, inp) if batched else (inp,)
        if feats != lead:
            raise FrontendError(f"{node.name}: grouped_linear's input must have feature axes {lead}, not {feats}")
        uses = builder.parameter_uses(node.name, feature_axis=(-2, -1))
        y = builder.g.grouped(x_tensor, group, out, name, zero_init=builder.is_zero(name), uses=uses)
        axes = x.axes[:-1] + [Axis("feat", out)] if batched else x.axes[:-1] + [Axis("feat", group), Axis("feat", out)]
        return Value(y, axes)

    # ----- validation ----------------------------------------------------------------------------------------------
    def conformance_case(self):
        from ..validate import ConformanceCase
        return ConformanceCase(
            graph=grouped_block, axes=("width", "groups"), optimizers=("adam", "muon", "hyperp"), tol=0.25,
            kwargs=(("ratios", (1, 2, 4)), ("base", GROUPED_BASE), ("batch", 2), ("seq", 64), ("seeds", 3),
                    ("gradient_scale", "init")),
            expected=GROUPED_EXPECTED)


GROUPED_BASE = {"vocab": 64, "d_model": 32, "heads": 4, "head_dim": 16, "merged": 64}
GROUPED_EXPECTED: tuple = (
    (("delta", "unembed"),
     "not grouping: the head's per-step change approaches its width-independent limit from below at these widths, as "
     "in the dense transformer (tests/test_conformance.py, test_transformer_width)"),
    (("param", "ln_f"),
     "not grouping: the final norm gain's gradient deviates the same way in the dense block (-1.25 to -1.5 for -1)"),
)


def grouped_block():
    """A pre-norm block whose projection is a stack of per-head matrices: a broadcast group (each head its own
    (head_dim x d_model) matrix: per-head Muon), an elementwise nonlinearity, a batched group (a block-diagonal
    (head_dim x head_dim) map per head), the heads merged and projected back into a residual add. Axes: width (d_model,
    head_dim) and groups (the number of heads, at a fixed head_dim)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads", groups=1), g.dim("head_dim", width=1)
    merged = g.dim("merged", width=1, groups=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    q = g.act(g.grouped(g.norm(h, "ln"), heads, head_dim, "W_q"), "silu", "q_act")
    o = g.reshape(g.grouped(q, heads, head_dim, "W_block"), (merged,), "merge")
    h = g.add(h, g.linear(o, d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


def grouped_linear(x, weight, batched: bool = False):
    """A stack of independent matrices weight (G, out, in): y[..., g, :] = weight[g] @ x[..., :] (broadcast: every
    member reads the same x) or, with ``batched``, weight[g] @ x[..., g, :] (x has the group axis just before its
    features: each member reads its own input). Output (..., G, out)."""
    from .. import torch_ops
    return torch_ops.grouped(x, weight, 1, 1, 1, batched)
