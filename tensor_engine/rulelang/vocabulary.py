"""The rule language's vocabulary: what a rule reads from its op, parameter, context and assumptions, by name, resolved
lazily (a rule reads only what it uses). The Lean semantics reads the same names (`Rules/Lang.lean`: `Env.var`,
`Env.attr`, `Env.str`, `Env.flag`; `tests/test_rulelang.py` checks the lists agree)."""
from __future__ import annotations

from typing import Callable

from .. import rules
from ..assumptions import Coherence, GradientScale
from ..claims import LINEAR_LOOKUP_ROWS
from ..exponents import Mono, is_mono, leading, mono_max, mono_min
from ..graph import as_dims, total_size
from ..param_geometry import LOOKUP_ENCODINGS, is_lookup_input, sequence_uses


def _param_part(part: str):
    def read(env):
        if env.p is None:
            raise AttributeError(f"{env.op.kind} {env.op.output.name}: no parameter scales ({part})")
        return getattr(env.p, part)
    return read


def _routed_output(env):
    """The size of the routed dim (`Graph.route`'s ``support_over``) when it is one of the output dims of the use."""
    op = env.op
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
        raise NotImplementedError(f"{op.output.name}: routed over {over}, not over its group")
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
    max(1 / size, 1 / uses) for a token id (`UNIFORM_IDS`; an envelope where the two grow along different axes) and
    1 / uses for a position index. The rule model reads it as the op's input (`readShare`)."""
    uses = sequence_uses(op)
    share = LOOKUP_ENCODINGS[op.inputs[0].encoding].share(op.inputs[0].size, uses)
    return mono_max(LINEAR_LOOKUP_ROWS.exponent(share=share, uses=uses))


def _read_share(env):
    return read_share(env.op)


def _inserts_constant(env):
    from ..primitives.spatial_transform import inserts_constant
    return inserts_constant(env.op.attrs["transform"])


def _repeats_entries(env):
    from ..primitives.reshape import repeats_entries
    return repeats_entries(env.op)


def _subgaussian_input(env):
    from ..primitives.act import subgaussian_read
    return subgaussian_read(env.op)


def _dominant_input_size(env):
    """The leading order of the inputs' summed sizes (`leading`)."""
    return leading([t.size for t in env.op.inputs], f"{env.op.kind} {env.op.output.name}")


def _stack_depth(env):
    """The depth of the residual stream or depth stack input 0 is a view of (absent if it is neither)."""
    from ..primitives.depth_stack import stack_depth
    try:
        return stack_depth(env.op.inputs[0])
    except ValueError:
        return None


def current_item(env) -> int:
    if env.item is None:
        raise ValueError(f"{env.op.kind} {env.op.output.name}: an Item read outside an Each")
    return env.item


def slot_index(op, name: str) -> int | None:
    """The input the op names ``name`` (`attrs["slots"]`), None if it has none."""
    slots = op.attrs.get("slots", ())
    return slots.index(name) if name in slots else None


def _slot(env) -> str:
    return env.op.attrs["slots"][current_item(env)]


def _gradient_coherence(env):
    """How a sum of gradient terms adds up: aligned once training has correlated them, independent at init."""
    return Coherence.ALIGNED if env.a.gradient_scale == GradientScale.TRAINING else Coherence.INDEPENDENT


def _across_effective_count(env):
    """Cap T^beta by 1/pi: the table mean persists even when the score-value covariance vanishes."""
    from ..overlap import mean_collision
    effective = rules._effective_count(env.op.attrs["keys"], env.a.value_independence)
    collision = mean_collision(env.op)
    return effective if collision is None else mono_min([effective, -collision])


def _hidden_diagonal(env):
    from ..primitives.keymask import hidden_diagonal
    return hidden_diagonal(env.op)


def fixes_sums(op, index: int, attr: str) -> bool:
    """Whether input ``index``'s producer fixes its sums over the dim the op records in ``attr`` exactly
    (`Primitive.fixed_sums`); false if the op records none."""
    from ..primitives import of
    axis = op.attrs.get(attr)
    if axis is None:
        return False
    producer = op.inputs[index].producer
    return producer is not None and axis.name in of(producer).fixed_sums(producer)


def _feature_size(env, index):
    """The size of input ``index``'s last dim (absent for an input without dims)."""
    dims = env.op.inputs[index].dims
    return dims[-1].size if dims else None


# name -> resolver(env, index) giving the monomial or None (absent) of input ``index``
ITEMS: dict[str, Callable] = {
    "input": lambda env, index: env.xs[index],
    "change": lambda env, index: env.dxs[index],
    "size": lambda env, index: env.op.inputs[index].size,
    "feature_size": _feature_size,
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
    "targets_size": lambda env: total_size(env.op.attrs.get("targets", ())),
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
    "across_overlap": lambda env: dict(env.a.across_overlaps or ()).get(env.op.output.name),
    "across_effective_count": _across_effective_count,
    # keymask: P^1/2 below the scores where it hides a self-contraction's diagonal (`keymask.hidden_diagonal`)
    "hidden_diagonal": _hidden_diagonal,
}
ATTRS = ("positions", "action_positions", "backward_action_positions", "depth", "support", "keys", "queries", "size", "top",
         "memory", "defect")
STRS: dict[str, Callable] = {
    "structure": lambda env: rules.param_structure(env.op, env.a),
    "depth_how": lambda env: rules.depth_coherence(env.ctx.channel, rules.stream_depth_tied(env.op, env.a)),
    "gradient_scale": lambda env: env.a.gradient_scale,
    "gradient_coherence": _gradient_coherence,
    "activation_alignment": lambda env: env.a.activation_alignment,
    "value_independence": lambda env: env.a.value_independence,
    "channel": lambda env: env.ctx.channel,
    "fn": lambda env: env.op.attrs["fn"],
    "norm_kind": lambda env: env.op.attrs.get("norm_kind"),
    "per": lambda env: env.op.attrs["per"],
    "slot": _slot,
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
    # inputs 0 and 1 are the same tensor (a self-contraction)
    "same_inputs": lambda env: len(env.op.inputs) >= 2 and env.op.inputs[0] is env.op.inputs[1],
    # true only while the solver builds its LP (the factor is a variable); never in the Mono-only Lean model
    "factor_unknown": lambda env: not is_mono(env.factor()),
    "init_coherent": lambda env: rules.init_coherent(env.op, env.a),
    # the use's weight is a random draw its input is independent of (`Assumptions.independent_draws`)
    "independent_draw": lambda env: env.op.output.name in (env.a.independent_draws or ()),
    # a sum whose parts are orthogonal at init (`Assumptions.orthogonal_sums`)
    "orthogonal_sum": lambda env: env.op.output.name in (env.a.orthogonal_sums or ()),
    # a stream update whose write is uncorrelated with its stream and the other writes (`Assumptions.uncorrelated_writes`)
    "uncorrelated_writes": lambda env: env.op.output.name in (env.a.uncorrelated_writes or ()),
    "coherent_average": lambda env: rules.average_coherence(env.op, env.a, Coherence.INDEPENDENT) == Coherence.ALIGNED,
    "depth_tied": lambda env: rules.stream_depth_tied(env.op, env.a),
    "selects": lambda env: is_lookup_input(env.op.inputs[0]),
    "transpose": lambda env: bool(env.op.attrs.get("transpose")),
    # reshape: a selection of entries (`Reshape.slice`: a slice or gather), not a bijection
    "selects_entries": lambda env: bool(env.op.attrs.get("slice")),
    # reshape: a selection that may take an entry twice (`reshape.repeats_entries`)
    "repeats_entries": _repeats_entries,
    # residual: the stream is normalised (nGPT)
    "normalized": lambda env: bool(env.op.attrs.get("normalized")),
    "erase": lambda env: bool(env.op.attrs.get("erase")),
    # route: the selected scores are renormalised over the selection
    "normalize": lambda env: bool(env.op.attrs["normalize"]),
    "batched": lambda env: bool(env.op.attrs.get("batched")),
    "copy_common": lambda env: rules.copy_common(env.op, env.a),
    "inserts_constant": _inserts_constant,
    # a routed linear / grouped use whose input is member-private (`route.member_private`)
    "private_input": lambda env: bool(env.op.attrs.get("private_input")),
    # route: its values are a member-private matrix use (`route.member_values`)
    "member_values": lambda env: bool(env.op.attrs.get("member_values")),
    # route: k = N at every size (`route._exposure`)
    "selects_all": lambda env: bool(env.op.attrs.get("selects_all")),
    # the step's top-k selections are held (`Assumptions.held_selection`)
    "held_selection": lambda env: env.a.held_selection,
    # act: an on-range activation reads its input under `assumptions.subgaussian_input` (`act.subgaussian_read`)
    "subgaussian_input": _subgaussian_input,
}
