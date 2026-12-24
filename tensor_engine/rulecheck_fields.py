"""The rulecheck protocol's fields (`formal/TensorEngine/Rules/Query.lean` gives their syntax, `Rules/Fields.lean`
parses them): an op, its parameter, context and assumptions as the Lean rule model reads them. Written for
`tests/test_rulecheck_differential*.py` (monomials) and for derivation certificates (`certificate`), whose values are
affine forms on one solve's ray (an `Along` encoder)."""
from __future__ import annotations

import functools
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import SimpleNamespace
from urllib.parse import quote, unquote

from . import rules
from .assumptions import Assumptions, ExactRank, Propagation
from .exponents import Affine, Var, is_envelope
from .graph import total_size
from .param_geometry import is_lookup_input
from .primitives.act import nonpositive_read, subgaussian_read
from .primitives.spatial_transform import inserts_constant
from .rulelang import vocabulary
from .rulelang.vocabulary import fixes_sums


@dataclass(frozen=True)
class Along:
    """One solve's ray, the encoder a certificate writes values with: a value is its exponent along ``weights`` under
    the key ``axis`` and, for an affine form, each unknown's coefficient under `$<index>` (`Core/CertData.lean` reads the
    unknowns as LP variables)."""
    axis: str
    weights: Mapping[str, Fraction]
    index: Mapping[Var, int]

    def __call__(self, value) -> str:
        if isinstance(value, Affine):
            pairs = [(f"${self.index[v]}", c) for v, c in value.coeffs] + [(self.axis, value.const.at(self.weights))]
        else:
            pairs = [(self.axis, value.at(self.weights))]
        return ",".join(f"{k}:{q}" for k, q in pairs if q != 0) or "1"


class Piecewise(Exception):
    """A piecewise scale in a query: the call is compared along rays instead (module doc)."""


@functools.cache
def _powers(powers: tuple) -> str:
    return "1" if not powers else ",".join(f"{a}:{p}" for a, p in powers)


def mono(m, enc: Along | None = None) -> str:
    """A monomial (`_powers`), or with an encoder ``enc`` a scale or affine form on its ray."""
    if enc is not None:
        return enc(m)
    if is_envelope(m):
        raise Piecewise(str(m))
    return _powers(m.powers)


def rank(m, enc: Along | None = None) -> str:
    """An update rank (`RankSetting`): a cap's mono, or `=` and an exact rank's (`ExactRank`); `_` none."""
    return "_" if m is None else f"={mono(m.r, enc)}" if isinstance(m, ExactRank) else mono(m, enc)


def opt(m, enc: Along | None = None) -> str:
    return "_" if m is None else mono(m, enc)


def deviation(terms, enc: Along | None = None) -> str:
    """`ctx.deviation`'s answer: None absent, [] exact copies, [value]."""
    return "_" if terms is None else "exact" if not terms else mono(terms[0], enc)


def deviations(op, values, enc: Along | None = None) -> str:
    """Each input's copy deviation along the op's copy axis (``values``: per input, None: all absent); `-` for an op
    without one."""
    if "copy_axis" not in op.attrs:
        return "-"
    return ";".join(deviation(d, enc) for d in values or [None] * len(op.inputs)) or "-"


def monos(ms, enc: Along | None = None) -> str:
    return "-" if not ms else ";".join(opt(m, enc) for m in ms)


@functools.cache
def token(name: str) -> str:
    """A name distinct from list separators and the `-` and `_` sentinels (`Rules.Protocol.pctEncode`)."""
    if not name:
        return "%_"
    if name in ("-", "_"):
        return f"%{ord(name):02X}"
    return quote(name, safe="").replace("~", "%7E")


def untoken(text: str) -> str:
    return "" if text == "%_" else unquote(text, errors="strict")


def assumption_fields(a: Assumptions, op, enc: Along | None = None) -> dict:
    """The queried ``op``'s own coherent entry is read off ``op``, as its rules read it: a recorded call's assumptions
    may hold another copy of it (the rulecheck corpus snapshots the op alone). ``op`` is None for a query of no op."""
    def entry(t) -> str:
        owner = op if op is not None and t.name == op.output.name else t.producer
        return ";".join(f"{token(d.name)}~{mono(d.size, enc)}" for d in rules.coherent_entry(owner, a))
    ic = "_" if a.init_coherent is None else "|".join(f"{token(t.name)}>{entry(t)}" for t, _ in a.init_coherent) or "-"
    prop = a.propagation or Propagation()
    return {"ua": a.update_alignment, "st": "|".join(f"{token(n)}>{h}" for n, h in a.structures) or "-",
            "pr": "|".join(f"{token(u)}>{opt(share, enc)}" for u, share in prop.shares) or "-",
            "prd": opt(prop.default, enc),
            "aa": a.activation_alignment, "gs": a.gradient_scale,
            "vi": a.value_independence, "dc": a.depth_coherence,
            # a name's rank is the last entry of the dict
            "ur": "|".join(f"{token(n)}>{rank(m, enc)}" for n, m in dict(a.update_ranks).items()) or "-", "ic": ic,
            "ao": "|".join(f"{token(n)}>{mono(m, enc)}" for n, m in a.across_overlaps or ()) or "-",
            "dt": "|".join(token(n) for n in a.depth_tied or ()) or "-",
            "cc": "_" if a.copy_common is None else "|".join(token(n) for n in a.copy_common) or "-",
            "bm": "|".join(f"{token(n)}>{opt(m.exponent, enc)}>{int(m.training_only)}"
                           for n, m in a.broadcast_means or ()) or "-",
            "hs": str(int(a.held_selection)), "rme": str(a.route_margin_exponent)}


def _dims(d) -> tuple:
    # a norm's `over` is a Reduction, rope's a Dim: each has a `.size` (a scan's is None along a position axis)
    return d if isinstance(d, tuple) else (d,)


def _str(at: dict, key: str) -> str:
    """A string attribute, `-` for an op without it (the protocol's absent)."""
    return "-" if at.get(key) is None else at[key]


def group(op) -> str:
    """The size of the group ``op``'s reduction runs over on every axis (`_`: it has none), the core's `GOp.group`."""
    return "_" if op.attrs.get("over") is None else mono(total_size(_dims(op.attrs["over"])))


@functools.cache
def _projections(rule_set):
    """Collect sparse operand and condition projections, including forward-only reads."""
    from .rulelang import Bound, ByPort, Item, Port, Regime, children
    ports, bits = {}, {}

    def record(table, index, projection):
        if index < 0 or table.setdefault(index, projection) is not projection:
            raise ValueError(f"invalid or conflicting projection at ordinal {index}")

    pending = [] if rule_set is None else [root for _, roots in rule_set.roots() for root in roots]
    seen = set()
    while pending:
        e = pending.pop()
        if id(e) in seen:
            continue
        seen.add(id(e))
        pending.extend(children(e))
        if isinstance(e, ByPort):
            for p, _ in e.paths:
                record(ports, p.role, p)
        elif isinstance(e, Item) and isinstance(e.slot, Port):
            record(ports, e.slot.role, e.slot)
        elif isinstance(e, Regime) and isinstance(e.input_index, Port):
            record(ports, e.input_index.role, e.input_index)
        elif isinstance(e, Bound):
            record(bits, e.bit, e)
    return (tuple(ports.get(i) for i in range(max(ports, default=-1) + 1)),
            tuple(bits.get(i) for i in range(max(bits, default=-1) + 1)))


@functools.cache
def _chart_fields(ruleset):
    from .rulelang import Str, walk
    return tuple(dict.fromkeys(n.name for _, roots in ruleset.roots() for root in roots for n in walk(root)
                               if isinstance(n, Str) and n.name.startswith("chart_")))


def op_fields(op, a: Assumptions, enc: Along | None = None) -> dict:
    """The op's fields as an evaluation under ``a`` reads them (a stream op's depths are O(1) at its block's earliest
    layer, `vocabulary.attr`)."""
    p, at, env = op.param, op.attrs, SimpleNamespace(op=op, a=a)
    f = {"kind": op.kind, "fn": _str(at, "fn"), "pname": token(p.name) if p else "_",
         "pin": mono(p.fan_in, enc) if p else "1", "pout": mono(p.fan_out, enc) if p else "1",
         "transpose": "1" if at.get("transpose") else "0", "norm_kind": _str(at, "norm_kind"),
         "selects_entries": "1" if at.get("slice") else "0",
         "over": mono(total_size(_dims(at["over"])), enc) if at.get("over") is not None else "_",
         "normalized": "1" if at.get("normalized") else "0",
         # defined for an op with a transform (`vocabulary._inserts_constant`)
         "inserts_constant": "1" if "transform" in at and inserts_constant(at["transform"]) else "0",
         "normalize": "1" if at.get("normalize") else "0",
         "member_values": "1" if at.get("member_values") else "0",
         "selects_all": "1" if at.get("selects_all") else "0",
         "zero_gain": "1" if at.get("constant_gain", 1.0) == 0 else "0",
         "private_input": "1" if at.get("private_input") else "0",
         "coherent_members": "1" if at.get("coherent_members") else "0",
         "subgaussian_input": "1" if op.kind == "act" and subgaussian_read(op) else "0",
         "nonpositive_input": "1" if op.kind == "act" and nonpositive_read(op) else "0",
         "floor_bound": "1" if vocabulary.FLAGS["floor_bound"](SimpleNamespace(op=op)) else "0",
         "same": "1" if len(op.inputs) >= 2 and op.inputs[0] is op.inputs[1] else "0",
         "insizes": monos([t.size for t in op.inputs], enc),
         "infeat": monos([t.dims[-1].size if t.dims else None for t in op.inputs], enc),
         "outsize": mono(op.output.size, enc),
         "oname": token(op.output.name), "per": _str(at, "per"),
         # input 0 is a one-hot graph input (a linear map of it is a column lookup, claims.LINEAR_LOOKUP)
         "selects": "1" if op.inputs and is_lookup_input(op.inputs[0]) else "0"}
    for key in ("positions", "action_positions", "backward_action_positions", "keys", "queries", "depth",
                "size"):
        f[key] = opt(vocabulary.attr(env, key), enc) if key in at else "_"
    f["top"] = opt(at.get("top"), enc)
    f["rows"] = mono(getattr(at["rows"], "size", at["rows"]), enc) if at.get("rows") is not None else "_"
    f["block"] = mono(at["block"].size, enc) if at.get("block") is not None else "_"
    f["stack_depth"] = opt(vocabulary.VARS["stack_depth"](env), enc)
    lookup = p is not None and is_lookup_input(op.inputs[0])
    f["read_share"] = opt(vocabulary.VARS["read_share"](SimpleNamespace(op=op)) if lookup else None, enc)
    f["mean_collision"] = opt(dict(a.mean_collisions or ()).get(op.output.name), enc)
    masked = op.kind == "keymask"
    from .primitives import of
    for key in _chart_fields(of(op).rule_set):
        f[key] = str(vocabulary.STRS[key](env))
    f["hidden_diagonal"] = opt(vocabulary.VARS["hidden_diagonal"](env) if masked else None, enc)
    f["targets"] = mono(total_size(at["targets"]), enc) if at.get("targets") else "_"
    f["kernel"] = mono(at["kernel"].size, enc) if "kernel" in at else "_"
    f["group"] = opt(p.group if p else None, enc)
    f["support"] = opt(at.get("support"), enc)
    over = at.get("support_over")
    f["support_over"] = "_" if over is None else mono(over.size, enc)
    f["batched"] = "1" if at.get("batched") else "0"
    f["slots"] = ("|".join(map(token, at["slots"])) or "-") if "slots" in at else "-"
    from .primitives import of
    ports, bits = _projections(of(op).rule_set)
    if ports or bits:
        from .defn.memo import scope
        with scope():
            indices = (None if port is None else port.index(op) for port in ports)
            f["ports"] = ";".join("_" if i is None else str(i) for i in indices) or "-"
            f["properties"] = ";".join(str(int(bit is not None and bit.read(op))) for bit in bits) or "-"
    f["memory"] = opt(at.get("memory"), enc)
    f["erase"] = "1" if at.get("erase") else "0"
    f["defect"] = opt(at.get("defect"), enc)
    f["copy_axis"] = token(at["copy_axis"].name) if "copy_axis" in at else "-"
    f["copy_axis_size"] = opt(at["copy_axis"].size, enc) if "copy_axis" in at else "_"
    fixed = [str(int(fixes_sums(op, i, "copy_axis"))) for i in range(len(op.inputs))] if "copy_axis" in at else []
    f["fixed_sums"] = ";".join(fixed) or "-"
    # a route is read through the parameter (`vocabulary._active_members`, `_routed_output`): defined with one
    if p is None or over is None:
        f["routed_group"], f["routed_output"] = "0", "_"
    else:
        f["routed_group"] = "1" if over in p.group_dims else "2"
        f["routed_output"] = opt(vocabulary.VARS["routed_output"](SimpleNamespace(op=op)), enc)
    return f


def param_fields(p, enc: Along | None = None) -> dict:
    if p is None:
        return {"p": "0"}
    return {"p": "1", "sigma": opt(p.sigma, enc), "mu": opt(p.mu, enc), "grown": opt(p.grown, enc)}


def query(fn: str, fields: dict) -> str:
    for k, v in fields.items():
        assert v and " " not in v, (k, v)
    return fn + " " + " ".join(f"{k}={v}" for k, v in fields.items())
