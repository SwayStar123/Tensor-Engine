"""The rule language's vocabulary: what a rule reads from its op, parameter, context and assumptions, by name, resolved
lazily (a rule reads only what it uses). The Lean semantics reads the same names (`Rules/Lang.lean`: `Env.var`,
`Env.attr`, `Env.str`, `Env.flag`; `tests/test_rulelang.py` checks the lists agree)."""
from __future__ import annotations

from typing import Callable

from .. import rules
from ..exponents import Mono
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


def _stream_depth(env):
    """How the number of blocks of the stream the op's input 0 belongs to grows (`Primitive.stream_depth` of its start)."""
    from ..graph import Graph
    from ..primitives import of
    start = Graph.stream_of(env.op.inputs[0]).producer
    return of(start).stream_depth(start)


def _inserts_constant(env):
    from ..primitives.spatial_transform import inserts_constant
    return inserts_constant(env.op.attrs["transform"])


# name -> resolver(env) giving a monomial or None (absent)
VARS: dict[str, Callable] = {
    "sigma": _param_part("sigma"), "mu": _param_part("mu"), "grown": _param_part("grown"),
    "grad": lambda env: _required(env.g, "grad"),
    "factor": lambda env: _required(env.factor(), "factor"),
    "param_fan_in": lambda env: env.op.param.fan_in,
    "param_fan_out": lambda env: env.op.param.fan_out,
    "output_size": lambda env: env.op.output.size,
    "input_size": lambda env: env.op.inputs[0].size,
    "over_size": lambda env: env.op.attrs["over"].size,
    "rows_size": lambda env: env.op.attrs["rows"].size,
    "stream_depth": _stream_depth,          # Lean reads `OpInfo.depth`
    "routed_output": _routed_output,
    "support_over_size": _support_over_size,
    "group": lambda env: env.op.param.group,
    "active_members": _active_members,
    "rank": lambda env: rules.update_rank(env.op, env.a),
    "share": lambda env: rules.built_share(env.a, env.op),
    "broadcast_mean": lambda env: rules.broadcast_mean(env.a, env.op),
}
ATTRS = ("positions", "action_positions", "backward_action_positions", "depth", "support", "keys", "size")
STRS: dict[str, Callable] = {
    "structure": lambda env: rules.param_structure(env.op, env.a),
    "depth_how": lambda env: rules.depth_coherence(env.ctx.channel, rules.stream_depth_tied(env.op, env.a)),
    "gradient_scale": lambda env: env.a.gradient_scale,
    "channel": lambda env: env.ctx.channel,
    "fn": lambda env: env.op.attrs["fn"],
    "norm_kind": lambda env: env.op.attrs.get("norm_kind"),
    "per": lambda env: env.op.attrs["per"],
}
FLAGS: dict[str, Callable] = {
    "has_param": lambda env: env.p is not None,
    # true only while the solver builds its LP (the factor is a variable); never in the Mono-only Lean model
    "factor_unknown": lambda env: not isinstance(env.factor(), Mono),
    "init_coherent": lambda env: rules.init_coherent(env.op, env.a),
    "depth_tied": lambda env: rules.stream_depth_tied(env.op, env.a),
    "selects": lambda env: is_lookup_input(env.op.inputs[0]),
    "transpose": lambda env: bool(env.op.attrs.get("transpose")),
    "normalized": lambda env: bool(env.op.attrs.get("normalized")),
    "batched": lambda env: bool(env.op.attrs.get("batched")),
    "copy_common": lambda env: rules.copy_common(env.op, env.a),
    "inserts_constant": _inserts_constant,
}
