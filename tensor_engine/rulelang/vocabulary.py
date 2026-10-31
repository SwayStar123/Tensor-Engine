"""The rule language's vocabulary: what a rule reads from its op, parameter, context and assumptions, by name, resolved
lazily (a rule reads only what it uses). The Lean semantics reads the same names (`Rules/Lang.lean`: `Env.var`,
`Env.attr`, `Env.str`, `Env.flag`; `tests/test_rulelang.py` checks the lists agree)."""
from __future__ import annotations

from typing import Callable

from .. import rules
from ..exponents import Mono, mono_max
from ..graph import as_dims, total_size
from ..param_geometry import is_lookup_input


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


def _inserts_constant(env):
    from ..primitives.spatial_transform import inserts_constant
    return inserts_constant(env.op.attrs["transform"])


def _dominant_input_size(env):
    """The largest input's size, which must be one of the inputs' sizes (inputs growing along different axes have no
    single leading one: their sum is an envelope)."""
    sizes = [t.size for t in env.op.inputs]
    largest = mono_max(sizes)
    if largest not in sizes:
        raise NotImplementedError(f"{env.op.kind} {env.op.output.name}: no input size dominates ({sizes})")
    return largest


def _stack_depth(env):
    """The depth of the residual stream or depth stack input 0 is a view of (absent if it is neither)."""
    from ..primitives.depth_stack import stack_depth
    try:
        return stack_depth(env.op.inputs[0])
    except ValueError:
        return None


def _stream_axis(env) -> str:
    """The name of the leading dim of input 0 (the stream axis of a multi-stream op)."""
    return env.op.inputs[0].dims[0].name


def _seen_deviation(env):
    """The context's deviation of input 0 from its copies along its leading axis: None absent, else its terms (none
    for exact copies)."""
    return env.ctx.deviation(env.op.inputs[0], _stream_axis(env))


def _stream_deviation(env):
    seen = _seen_deviation(env)
    if seen is not None and len(seen) > 1:
        raise ValueError(f"{env.op.kind} {env.op.output.name}: a copy deviation of {len(seen)} terms")
    return seen[0] if seen else None


def _item(env) -> int:
    if env.item is None:
        raise ValueError(f"{env.op.kind} {env.op.output.name}: an Item read outside an Each")
    return env.item


# name -> resolver(env) giving the monomial or None (absent) of the input an `Each` is at
ITEMS: dict[str, Callable] = {
    "input": lambda env: env.xs[_item(env)],
    "change": lambda env: env.dxs[_item(env)],
    "size": lambda env: env.op.inputs[_item(env)].size,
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
    "stream_size": lambda env: env.op.inputs[0].dims[0].size,
    "feature_size": lambda env: total_size(env.op.inputs[0].dims[1:]),
    "stream_deviation": _stream_deviation,
    "dominant_input_size": _dominant_input_size,
    "stack_depth": _stack_depth,
    "over_size": lambda env: total_size(as_dims(env.op.attrs["over"])),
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
}
ATTRS = ("positions", "action_positions", "backward_action_positions", "depth", "support", "keys", "size", "top",
         "defect")
STRS: dict[str, Callable] = {
    "structure": lambda env: rules.param_structure(env.op, env.a),
    "depth_how": lambda env: rules.depth_coherence(env.ctx.channel, rules.stream_depth_tied(env.op, env.a)),
    "gradient_scale": lambda env: env.a.gradient_scale,
    "activation_alignment": lambda env: env.a.activation_alignment,
    "value_independence": lambda env: env.a.value_independence,
    "channel": lambda env: env.ctx.channel,
    "fn": lambda env: env.op.attrs["fn"],
    "norm_kind": lambda env: env.op.attrs.get("norm_kind"),
    "per": lambda env: env.op.attrs["per"],
}
FLAGS: dict[str, Callable] = {
    "has_param": lambda env: env.p is not None,
    "owns_param": lambda env: env.op.param is not None,
    "deviation_on_stream": lambda env: env.ctx.deviation_axis == _stream_axis(env),
    "stream_deviation_seen": lambda env: _seen_deviation(env) is not None,
    "same_inputs": lambda env: len(env.op.inputs) >= 2 and env.op.inputs[0] is env.op.inputs[1],
    # true only while the solver builds its LP (the factor is a variable); never in the Mono-only Lean model
    "factor_unknown": lambda env: not isinstance(env.factor(), Mono),
    "init_coherent": lambda env: rules.init_coherent(env.op, env.a),
    "depth_tied": lambda env: rules.stream_depth_tied(env.op, env.a),
    "selects": lambda env: is_lookup_input(env.op.inputs[0]),
    "transpose": lambda env: bool(env.op.attrs.get("transpose")),
    "normalized": lambda env: bool(env.op.attrs.get("normalized")),
    "normalize": lambda env: bool(env.op.attrs["normalize"]),
    "batched": lambda env: bool(env.op.attrs.get("batched")),
    "copy_common": lambda env: rules.copy_common(env.op, env.a),
    "inserts_constant": _inserts_constant,
}
