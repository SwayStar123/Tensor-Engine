"""The rule language's vocabulary: what a rule reads from its op, parameter, context and assumptions, by name, resolved
lazily (a rule reads only what it uses). The Lean semantics reads the same names (`Rules/Lang.lean`: `Env.var`,
`Env.attr`, `Env.str`, `Env.flag`; `tests/test_rulelang.py` checks the lists agree)."""
from __future__ import annotations

from typing import Callable

from .. import rules
from ..assumptions import Coherence, GradientScale
from ..claims import LINEAR_LOOKUP_ROWS
from ..exponents import ONE, Mono, is_mono, leading, mono_max, mono_min
from ..graph import as_dims, total_size
from ..param_geometry import LOOKUP_ENCODINGS, is_lookup_input, lookup_ids, sequence_uses
from ..errors import DerivationError


def _param_part(part: str):
    def read(env):
        if env.p is None:
            raise DerivationError(f"{env.op.kind} {env.op.output.name}: no parameter scales ({part})")
        return getattr(env.p, part)
    return read


def _routed_output(env):
    return routed_output(env.op)


def routed_output(op):
    """The size of the routed dim (`Graph.route`'s ``support_over``) when it is one of the output dims of the use."""
    over = op.attrs.get("support_over")
    p = op.param
    return over.size if over is not None and over in (p.in_dims if op.attrs.get("transpose") else p.out_dims) else None


def _active_members(env):
    """The members of a broadcast group its gradient reaches: the routed support (`Graph.route`) when routed over the
    group, else every member."""
    op = env.op
    over = op.attrs.get("support_over")
    if over is None:
        return op.param.group
    if over not in op.param.group_dims:
        raise DerivationError(f"{op.output.name}: routed over {over}, not over its group")
    return op.attrs["support"]


def _support_over_size(env):
    """The size of the group a routed use selects its members from (`Graph.route`'s ``support_over``, always set with
    its ``support``: a use carrying one without the other is malformed)."""
    over = env.op.attrs.get("support_over")
    if over is not None and "support" not in env.op.attrs:
        raise KeyError(f"{env.op.output.name}: attrs[support] (routed over {over.name})")
    return None if over is None else over.size


def _required(value, what):
    if value is None:
        raise KeyError(what)
    return value


def read_share(op) -> Mono:
    """The mean-loss gradient of a lookup use's row read in a step over one use's (`claims.LINEAR_LOOKUP_ROWS`): the
    share of an example's uses holding its id (`param_geometry.LookupLaw`), at least the one use reading it,
    max(1 / size, 1 / uses) for a token id (any id law at a fixed size, `FIXED_ID_LAW`; `UNIFORM_GROWTH` where it
    grows; an envelope where the two grow along different axes) and, for a position index, 1 where the size or the uses
    are fixed and 1 / uses where both grow (`DISTINCT_POSITIONS`). The rule model reads it as the op's input
    (`readShare`)."""
    return lookup_share(op.inputs[0], sequence_uses(op))


def lookup_share(t, uses: Mono):
    """`read_share` of lookup input ``t`` read by ``uses`` uses per example: the share of them holding one id, at least
    the one use reading it; what it rests on is the encoding's `LookupLaw.stated`."""
    share = LOOKUP_ENCODINGS[t.encoding].share(lookup_ids(t), uses)
    return mono_max(LINEAR_LOOKUP_ROWS.exponent(share=share, uses=uses))


def _read_share(env):
    return read_share(env.op)


def _inserts_constant(env):
    from ..primitives.spatial_transform import inserts_constant
    return inserts_constant(env.op.attrs["transform"])


def _subgaussian_input(env):
    from ..primitives.act import subgaussian_read
    return subgaussian_read(env.op)


def _chart(env):
    from ..defn.regions import profile
    from ..defn.memo import term_for
    from ..primitives import of
    x, = env.op.inputs
    return profile(term_for(of(env.op), env.op).out, x)


def _nonpositive_input(env):
    from ..primitives.act import nonpositive_read
    return nonpositive_read(env.op)


def _dominant_input_size(env):
    """The leading order of the inputs' summed sizes (`leading`)."""
    return leading([t.size for t in env.op.inputs], f"{env.op.kind} {env.op.output.name}")


def earliest(op, t, a) -> bool:
    """Whether the op is read at the earliest layer of the block of the stream ``t`` is a view of
    (`Assumptions.earliest`: the op and the stream's start)."""
    from ..graph import Graph
    return a is not None and op.output.name in a.earliest and Graph.stream_of(t).name in a.earliest


def attr(env, name: str):
    """The op's attribute as the evaluation reads it: a stream op's ``depth`` (its stream's blocks so far) is O(1) at
    its block's earliest layer."""
    return ONE if name == "depth" and earliest(env.op, env.op.output, env.a) else env.op.attrs.get(name)


def _stack_depth(env):
    """The depth so far of the residual stream or depth stack input 0 is a view of (absent if it is neither): O(1) at
    the op's block's earliest layer."""
    from ..primitives.depth_stack import stack_depth
    try:
        depth = stack_depth(env.op.inputs[0])
    except ValueError:
        return None
    return ONE if earliest(env.op, env.op.inputs[0], env.a) else depth


def current_item(env) -> int:
    if env.item is None:
        raise ValueError(f"{env.op.kind} {env.op.output.name}: an Item read outside an Each")
    return env.item


def slot_index(op, name: str) -> int | None:
    """The input the op names ``name`` (`attrs["slots"]`), None if it has none."""
    slots = op.attrs.get("slots", ())
    return slots.index(name) if name in slots else None


UNREAD = "unread"      # `moment` where the context evaluates no graph binding the op


def _moment(env) -> str:
    """The moment premise the core shows at the op on the graph the context evaluates ("": none, the op is not bound
    to that graph, or no core), `UNREAD` where it evaluates no graph (a standalone call)."""
    from .. import core, measurable, provenance
    graph, op = getattr(env.ctx, "graph", None), env.op
    if graph is None:
        return UNREAD
    if not (core.available() and op.output.producer is op and graph.tensors.get(op.output.name) is op.output
            and all(graph.tensors.get(x.name) is x for x in op.inputs)):
        return ""
    facts = provenance.once_in_scope("arithmetic moments", id(graph), graph, lambda: measurable.analyse(graph))
    return facts.moments.get(op.output.name, "")


def _slot(env) -> str:
    return env.op.attrs["slots"][current_item(env)]


def _gradient_coherence(env):
    """How a sum of gradient terms adds up: aligned once training has correlated them, independent at init."""
    return Coherence.ALIGNED if env.a.gradient_scale == GradientScale.TRAINING else Coherence.INDEPENDENT


def _across_overlap(env):
    """Check at the point of use too: a ray carries resolved assumptions onto its own graph."""
    overlap = env.a.overlap_of(env.op.output.name)
    if overlap is not None:
        rules.require_logits(env.op)
    return overlap


def _across_effective_count(env):
    """Cap T^beta by 1/pi: the table mean persists even when the score-value covariance vanishes."""
    effective = rules._effective_count(env.op.attrs["keys"], env.a.value_independence)
    collision = env.a.collision_of(env.op.output.name)
    return effective if collision is None else mono_min([effective, -collision])


def _hidden_diagonal(env):
    from ..primitives.keymask import hidden_diagonal
    return hidden_diagonal(env.op, env.a)


def fixes_sums(op, index: int, attr: str) -> bool:
    """Whether input ``index``'s producer fixes its sums exactly (`Primitive.fixed_sums`) over the input axis the dim
    the op records in ``attr`` is linked to (`Primitive.axis_links`); false if the op records none."""
    from ..primitives import of
    from ..primitives.base import linked_slots
    producer = op.inputs[index].producer
    if op.attrs.get(attr) is None or producer is None:
        return False
    linked = linked_slots(op, of(op).axis_links(op)).get(("attr", attr, 0), ())
    return any(s[:2] == ("in", index) and s[2] in of(producer).fixed_sums(producer) for s in linked)


def _feature_size(env, index):
    """The size of input ``index``'s last dim (absent for an input without dims)."""
    dims = env.op.inputs[index].dims
    return dims[-1].size if dims else None


def broadcast_copies(op, index):
    """The copies of the broadcast axes the gradient of input ``index`` of a multi-input op sums (`pointwise.summed`;
    None: none, or one copy); a DerivationError where an extent is unbound."""
    from ..defn import pointwise
    from ..defn.memo import term_for
    from ..primitives import of
    defn = term_for(of(op), op) if len(op.inputs) > 1 else None
    axes = pointwise.summed(defn).get(index) if defn is not None else None
    if not axes:
        return None
    length = pointwise.copies(op, axes)
    if length is None:
        raise DerivationError(f"{op.output.name}: a bound extent for the peer broadcast")
    return None if length == ONE else length


def _floor_bound(env) -> bool:
    from ..primitives.base import floor_bound
    return floor_bound(env.op)


# name -> resolver(env, index) giving the monomial or None (absent) of input ``index``
ITEMS: dict[str, Callable] = {
    "input": lambda env, index: env.xs[index],
    "change": lambda env, index: env.dxs[index],
    "size": lambda env, index: env.op.inputs[index].size,
    "feature_size": _feature_size,
    "broadcast_copies": lambda env, index: broadcast_copies(env.op, index),
}

# name -> resolver(env) giving a monomial or None (absent)
VARS: dict[str, Callable] = {
    "sigma": _param_part("sigma"), "mu": _param_part("mu"), "grown": _param_part("grown"),
    "grad": lambda env: _required(env.g, "grad"),
    "factor": lambda env: _required(env.factor(), "factor"),
    "param_fan_in": lambda env: env.op.param.fan_in,
    "param_fan_out": lambda env: env.op.param.fan_out,
    "output_size": lambda env: env.op.output.size,
    "input_size": lambda env: env.op.inputs[0].size,
    "copy_axis_size": lambda env: env.op.attrs["copy_axis"].size,
    "dominant_input_size": _dominant_input_size,
    "stack_depth": _stack_depth,
    "over_size": lambda env: total_size(as_dims(env.op.attrs["over"])),
    "targets_size": lambda env: total_size(env.op.attrs["targets"]),
    "rows_size": lambda env: env.op.attrs["rows"].size,
    "block_size": lambda env: env.op.attrs["block"].size,
    "kernel_size": lambda env: env.op.attrs["kernel"].size,
    "routed_output": _routed_output,
    "support_over_size": _support_over_size,
    "group": lambda env: env.op.param.group,
    "active_members": _active_members,
    "rank": lambda env: rules.update_rank(env.op, env.a),
    "share": lambda env: rules.built_share(env.a, env.op),
    "broadcast_mean": lambda env: rules.broadcast_mean(env.a, env.op),
    # a lookup use's `read_share` (read under `selects` only)
    "read_share": _read_share,
    # the op's `Assumptions.across_overlaps` entry (absent: none)
    "across_overlap": _across_overlap,
    "across_effective_count": _across_effective_count,
    # the size of the summed dims `Assumptions.init_coherent` reads the op's sum coherent along
    "coherent_size": lambda env: rules.coherent_size(env.op, env.a),
    # keymask: P^1/2 below the scores where it hides a self-contraction's diagonal (`keymask.hidden_diagonal`)
    "hidden_diagonal": _hidden_diagonal,
}
ATTRS = ("positions", "action_positions", "backward_action_positions", "depth", "support", "keys", "queries", "size", "top",
         "memory", "defect")
STRS: dict[str, Callable] = {
    "structure": lambda env: rules.param_structure(env.op, env.a),
    "depth_how": lambda env: rules.depth_coherence(env.ctx.channel, env.op, env.a),
    "gradient_scale": lambda env: env.a.gradient_scale,
    "gradient_coherence": _gradient_coherence,
    "activation_alignment": lambda env: rules.activation_alignment(env.op, env.a),
    "value_independence": lambda env: env.a.value_independence,
    "channel": lambda env: env.ctx.channel,
    "chart_mode": lambda env: _chart(env).mode,
    "chart_value": lambda env: _chart(env).value or "flat",
    "chart_slope": lambda env: _chart(env).slope or "flat",
    "chart_value_outer": lambda env: _chart(env).value_outer or "same",
    "chart_slope_outer": lambda env: _chart(env).slope_outer or "same",
    "fn": lambda env: env.op.attrs["fn"],
    "norm_kind": lambda env: env.op.attrs.get("norm_kind"),
    "per": lambda env: env.op.attrs["per"],
    "slot": _slot,
    "moment": _moment,
    # route: beta of the margin law, a positive fraction (`Assumptions.route_margin_exponent`)
    "route_margin_exponent": lambda env: env.a.route_margin_exponent,
}


FLAGS: dict[str, Callable] = {
    # the call reads parameter scales (a call on the op's inputs alone has none)
    "has_param": lambda env: env.p is not None,
    # the op declares a parameter, whatever the call reads
    "owns_param": lambda env: env.op.param is not None,
    # norm: a fixed zero gain, so its output is the constant 0
    "zero_gain": lambda env: env.op.attrs.get("constant_gain", 1.0) == 0,
    # the op's divisor is at or below its fixed epsilon at the base build (`primitives.base.floor_bound`)
    "floor_bound": _floor_bound,
    # inputs 0 and 1 are the same tensor (a self-contraction)
    "same_inputs": lambda env: len(env.op.inputs) >= 2 and env.op.inputs[0] is env.op.inputs[1],
    # true only while the solver builds its LP (the factor is a variable); never in the Mono-only Lean model
    "factor_unknown": lambda env: not is_mono(env.factor()),
    "init_coherent": lambda env: rules.init_coherent(env.op, env.a),
    "coherent_average": lambda env: rules.average_coherence(env.op, env.a, Coherence.INDEPENDENT) == Coherence.ALIGNED,
    "depth_tied": lambda env: rules.stream_depth_tied(env.op, env.a),
    "selects": lambda env: is_lookup_input(env.op.inputs[0]),
    "transpose": lambda env: bool(env.op.attrs.get("transpose")),
    # reshape: a selection of entries (`Reshape.slice`: a slice or gather), not a bijection
    "selects_entries": lambda env: bool(env.op.attrs.get("slice")),
    # residual: the stream is normalised (nGPT)
    "normalized": lambda env: bool(env.op.attrs.get("normalized")),
    "erase": lambda env: bool(env.op.attrs.get("erase")),
    # hyper_residual: the mixing is a fixed table plus a learned part (`HyperResidual.hyper_residual`)
    "near_identity": lambda env: bool(env.op.attrs.get("near_identity")),
    # route: the selected scores are renormalised over the selection
    "normalize": lambda env: bool(env.op.attrs["normalize"]),
    "batched": lambda env: bool(env.op.attrs.get("batched")),
    "copy_common": lambda env: rules.copy_common(env.op, env.a),
    "inserts_constant": _inserts_constant,
    # a routed linear / grouped use whose input is member-private (`route.member_private`)
    "private_input": lambda env: bool(env.op.attrs.get("private_input")),
    # a broadcast use whose members' input-gradient sum is read coherent (`primitives.base.refresh_use_attrs`)
    "coherent_members": lambda env: bool(env.op.attrs.get("coherent_members")),
    # route: its values are a member-private matrix use (`route.member_values`)
    "member_values": lambda env: bool(env.op.attrs.get("member_values")),
    # route: k = N at every size, from its selection (`route.refresh_routed_support`)
    "selects_all": lambda env: bool(env.op.attrs.get("selects_all")),
    # the step's top-k selections are held (`Assumptions.held_selection`)
    "held_selection": lambda env: env.a.held_selection,
    # act: an on-range activation reads its input under `assumptions.subgaussian_input` (`act.subgaussian_read`)
    "subgaussian_input": _subgaussian_input,
    # act: an on-range activation reads its input under `assumptions.nonpositive_input` (`act.nonpositive_read`)
    "nonpositive_input": _nonpositive_input,
}
