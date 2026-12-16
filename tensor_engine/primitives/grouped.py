"""grouped: a stack of independent matrices, y[g] = W[g] x (broadcast input) or y[g] = W[g] x[g] (batched input).

The parameter has dims group + out + in (`Param.group_dims`); each member is its own (out x in) matrix, so its fans,
its init, its update geometry (Muon orthogonalises per member, a sphere is per member) are a member's. This covers
mixture-of-experts experts (with `route`), a block-diagonal (grouped) projection, and per-head blocks of a projection
written as a group over heads (per-head Muon): the same function as a linear map, with a different matrix structure.

Every rule is the linear map's on one member (`primitives.linear`: the fans exclude the group), except two readings of a
broadcast use. Its input's gradient sums the members' contributions, dx = sum_g W_g^T dy_g (claims.GROUPED_MEMBER_SUM
of each member's claims.LINEAR_BACKWARD_RANDOM): CLT where `provenance.copy_sums` reads the members' terms mean zero,
else coherent (``coherent_members``). Its
init's action on an input change reads claims.PROPAGATION_SPLIT on the stacked matrix: W_h's coherent term W_h W_h^T
dy_h reaches only the members dy reaches, the other members' terms are independent of W_h, so a routed group's
(`Graph.route` sets the op's ``support`` = k from the dims) is read on its k active members, k x out rows, the bound for
an RMS over them or over all members (the route selects on its scores, not on W). Its grown part (the members'
accumulated updates) acts along the shared input's directions, aligned across members (claims.SPARSE_ALIGNED_SUM's
regime), supported on the k active members of a routed group: (k + G) / 2 over the gradient's RMS taken over all
members, not G. A batched use sums nothing over the members (each member's input gradient is its own output gradient's):
the linear map's rule.
"""
from __future__ import annotations

import functools
import math
from dataclasses import replace

from .. import rulelang
from ..assumptions import UNCORRELATED_COPY_GRADIENTS
from ..exponents import ONE, Mono
from ..graph import Dim, Graph, Tensor, as_dims
from ..index_maps import IndexMap, Map, keys_of, position_wise
from ..objectives import CROSS_ENTROPY
from ..rulelang import NOTHING, G, K, Absent, Cat, Do, Flag, If, Need, Sum, Term, Under, Var, claim
from ..defn import matrix
from .base import ForwardSum, first_order, declared_positions, param_axes, weight_std
from .linear import MatrixUse, selects_rows, covers, read_fans, spatial, summed_side

MEMBERS = Need(Var("group"), "the parameter's group")
ACTIVE = Need(Var("active_members"), "the members a routed group's gradient reaches")
# W_h sum_g W_g^T dy_g = W_h W_h^T dy_h + CLT cross terms: PROPAGATION_SPLIT on the rows dy reaches (active)
PROPAGATION_FAN_OUT = If(Flag("batched"), matrix.FAN_OUT, Sum(ACTIVE, Var("param_fan_out")))
BUILT, CLT, SPLIT_DELTA, DELTA = matrix.delta(PROPAGATION_FAN_OUT)
# the members' random parts summed over the whole group, coherent or CLT: the gradient's RMS is over all members, so
# k active ones add to the CLT G / 2 exactly (coherent: G bounds sqrt(k G), claims.SPARSE_ALIGNED_SUM); each member's
# grown part on its own gradient, aligned over the active members (`matrix.routed_grown`). The active members are
# read first: a group routed over another dim is not supported.
MEMBER = claim("LINEAR_BACKWARD_RANDOM", sigma=matrix.SIGMA, fan_out=Var("param_fan_out"), g=G, factor=K)
MEMBER_SUM = claim("GROUPED_MEMBER_SUM", members=MEMBERS, mean=MEMBER, noise=MEMBER)
BROADCAST_BACKWARD = Do(ACTIVE, Cat(
    If(Absent(matrix.SIGMA), NOTHING,
       If(Flag("coherent_members"), Term(MEMBER_SUM, 0),
          Under((UNCORRELATED_COPY_GRADIENTS,), Term(MEMBER_SUM, 1), MEMBERS))),
    If(matrix.GROWN_ACTS, matrix.routed_grown(ACTIVE, MEMBERS, Var("param_fan_out"), Var("param_fan_in")), NOTHING)))


class Grouped(MatrixUse):
    kind = "grouped"
    assumes = ()
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_excluded = "a stack of member matrices: its first-step law is not derived"

    def predict(self, op, xs, ctx):
        x, rho = xs[0]
        fan_in = ctx.numel(summed_side(op))
        return weight_std(op, ctx) * (1.0 if selects_rows(op) else x * math.sqrt(fan_in)) * ctx.factor(op), rho

    def index_map(self, op):
        # a convolution reads windows (covering its input at stride 1), some of an image's further position axes;
        # contracted dims are features (positions are not in `Tensor.dims`)
        if "kernel" in op.attrs:
            return IndexMap((Map(("window", covers(op)), keys_of(op)),), None)
        # each member's matrix sums its input dims (read in full); the others pass by coordinate unless a summed dim
        # is also an output's
        decl = position_wise(op, origins=() if op.param.zero_init else (0,))
        read = tuple(d for d in op.inputs[0].dims if d in summed_side(op))
        passes = not set(read) & set(op.output.dims)
        return replace(decl, inputs=tuple(replace(m, passes=passes, whole=read) for m in decl.inputs))

    def local_along(self, op, dim, index):
        return dim not in summed_side(op)

    def forward_sums(self, op):
        # W x over the fan-in a use reads (a grouped use's per member); a one-hot input selects a column: none
        if selects_rows(op):
            return ()
        side = "out_dims" if self.param_transposed(op) else "in_dims"
        return (ForwardSum("forward", read_fans(op)[0], False, tuple(param_axes(op, side))),)

    builders = ("grouped", "grouped_conv")

    def keeps_entries(self, op):
        return False

    def axis_links(self, op):
        # output (group, *out); weight (group | out | in); a conv's kernel window is no axis of x
        out = [[("out", 1 + j), ("param", "out_dims", j)] for j in range(len(op.output.dims) - 1)]
        x = op.inputs[0].dims
        lead = 1 if op.attrs["batched"] else 0           # batched: x (group, *in); else x (*in)
        links = [[("out", 0), ("param", "group_dims", 0), *((("in", 0, 0),) if lead else ())]]
        return links + [[("in", 0, lead + j), ("param", "in_dims", j)] for j in range(len(x) - lead)] + out

    @staticmethod
    def grouped(graph: Graph, x: Tensor, group: Dim, out: Dim | tuple[Dim, ...], name: str, zero_init: bool = False,
                positions: Mono | None = None, uses: Mono | None = None, base_uses: int | None = None,
                param_name: str | None = None) -> Tensor:
        """A stack of independent matrices of shape (group, *out, *in), one per member of ``group``. Batched if x's
        leading dim is ``group`` (y[g] = W[g] x[g], x dims (group, *in)), else broadcast (y[g] = W[g] x, x dims
        (*in)). Output dims (group, *out). ``positions``: P_eff of the weight gradient; ``uses``: its hard use count
        (both default to the graph's); ``base_uses``: as `Linear.linear`'s; ``param_name``: the declared weight read again."""
        out = as_dims(out)
        batched = bool(x.dims) and x.dims[0] == group
        in_dims = x.dims[1:] if batched else x.dims
        if not in_dims:
            raise ValueError(f"grouped {name}: the input has no feature dims to contract")
        p = graph._param(param_name or name, out, in_dims, zero_init=zero_init, group_dims=(group,),
                         shared=param_name is not None)
        return graph._op(Grouped.kind, (x,), (group,) + out, name, param=p, transpose=False, factor=ONE,
                         batched=batched,
                         **declared_positions(graph, x, positions),
                         uses=graph._parameter_uses(x, x.dims, uses, name, base_uses))

    @staticmethod
    def grouped_conv(graph: Graph, x: Tensor, group: Dim, out: Dim, inp: Dim, kernel: Dim, name: str,
                     zero_init: bool = False, positions: Mono | None = None, uses: Mono | None = None,
                     base_uses: int | None = None, param_name: str | None = None) -> Tensor:
        """Independent maps with member fan-in ``inp * kernel`` on x (group, inp): member g reads x[g]; spatial
        positions are implicit. ``param_name``: the declared weight read again."""
        if x.dims != (group, inp):
            raise ValueError(f"grouped_conv {name}: the input's dims {x.dims} are not (group, inp)")
        p = graph._param(param_name or name, (out,), (inp, kernel), zero_init=zero_init, group_dims=(group,),
                         shared=param_name is not None)
        return graph._op(Grouped.kind, (x,), (group, out), name, param=p, transpose=False, factor=ONE,
                         batched=True, kernel=kernel,
                         **declared_positions(graph, x, positions),
                         uses=graph._parameter_uses(x, x.dims, uses, name, base_uses))

    # ----- theory: the linear map's per member; a broadcast use's backward and change rule are the stacked matrix's -
    propagation_fan_out = PROPAGATION_FAN_OUT

    rule_set = rulelang.RuleSet(
        "grouped", forward=matrix.FORWARD, delta=DELTA,
        # batched: dx[g] = W_g^T dy[g], no sum over the members (the linear map's rule)
        backward=(If(Flag("batched"), matrix.BACKWARD, BROADCAST_BACKWARD),), param_activation=matrix.PARAM_ACTIVATION)
    claims = rule_set.claims()

    def forward_zero(self, op, z, pz):
        return z[0] or pz

    def backward_zero(self, op, z, pz):
        return [bool(pz)], z[0]

    def changes(self, op, d, z0, z1, dp, pz0):
        return (dp and not z1[0]) or (not pz0 and d[0])        # dW x1 + W0 dx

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
        from ..errors import FrontendError
        from ..frontend import Axis, Value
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
        name = builder.parameter_owner(weight.param, builder.params[0][weight.param])
        builder.record_param(name, builder.params[0][name])
        x_tensor = x.tensor
        lead = (group, inp) if batched else (inp,)
        if feats != lead:
            raise FrontendError(f"{node.name}: grouped_linear's input must have feature axes {lead}, not {feats}")
        counts = builder.use_counts(node.name, feature_axis=(-2, -1))
        y = builder.g.grouped(x_tensor, group, out, builder.use_name(name, node.name), zero_init=builder.is_zero(name),
                              uses=builder.factor(*counts), base_uses=counts[0], param_name=name)
        axes = x.axes[:-1] + [Axis("feat", out)] if batched else x.axes[:-1] + [Axis("feat", group), Axis("feat", out)]
        return Value(y, axes)

    # ----- validation ----------------------------------------------------------------------------------------------
    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase, Deviation
        from ..calculus import ADAM
        from .depth_read import HEAD_CHANGE, final_gain_mean
        kwargs = (("ratios", (1, 2, 4)), ("base", GROUPED_BASE), ("batch", 2), ("seq", 64), ("seeds", 10),
                  ("gradient_scale", "init"))
        # HyperP's normalised sphere step reads the rank the vocabulary caps in the limit, from 2-4x along width here
        # (`calculus.read_rank`): tests/test_rank_reading.py runs it along groups and past the crossovers
        return ConformanceCase(
            graph=grouped_block, allowance=SMALL_SIZES, axes=("width", "groups"), optimizers=("adam", "muon"),
            kwargs=kwargs,
            deviations=functools.cache(lambda: (Deviation("delta", "unembed", "upper", HEAD_CHANGE, axis="width"),
                                                *final_gain_mean(grouped_block(), ADAM, dict(kwargs)))))


GROUPED_BASE = {"vocab": 64, "d_model": 32, "heads": 4, "head_dim": 16, "merged": 64}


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
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def grouped_linear(x, weight, batched: bool = False):
    """A stack of independent matrices weight (G, out, in): y[..., g, :] = weight[g] @ x[..., :] (broadcast: every
    member reads the same x) or, with ``batched``, weight[g] @ x[..., g, :] (x has the group axis just before its
    features: each member reads its own input). Output (..., G, out)."""
    from .. import torch_ops
    return torch_ops.grouped(x, weight, 1, 1, 1, batched)
