"""Executable constructor operands: a separate address space from directional rule parameters.

A frame belongs to one owner. Missing, present None, and the set of defined keys are distinct.
The request is the observed address; the store is projected independently from the graph snapshot.
"""
from dataclasses import dataclass, fields, is_dataclass
from fractions import Fraction
from functools import cache

from tensor_engine import rulecheck_fields as rf


# The input vocabulary of the labelled builders. No primitive or reader is exempt:
# only a load from a field of this frame can use a binding witness.
COLUMNS = frozenset("""
    physical_shape physical_index position_index physical_axis channel_axis
    along axis joined queries keys over block targets values_order copy_axis position_count score_axes
    count given mode kernel spatial transpose batched support support_over overlap
    depth memory span slots erase iters normalized normalize top top_dim selection_bias
    exposure_constant base_scale eps clamp default_eps norm_kind constant_gain
    param_slice parameter_map embedding base_factor factor attention_layout p per
    fn negative_slope table table_value buffer table_divide table_selection table_dtype value
""".split())
KEYS = "<keys>"
ABSENT = "_"


def _data(x):
    """Lossless structural data, not repr(Dim) or str(Mono). No opaque callbacks."""
    if x is None or isinstance(x, (str, bool, int, float, Fraction)):
        return type(x).__name__, x
    if isinstance(x, (tuple, list)):
        return type(x).__name__, tuple(map(_data, x))
    if isinstance(x, dict):
        return "map", tuple((_data(k), _data(v)) for k, v in x.items())
    if isinstance(x, slice):
        return "slice", _data((x.start, x.stop, x.step))
    if is_dataclass(x):
        return type(x).__qualname__, tuple((f.name, _data(getattr(x, f.name))) for f in fields(x))
    raise AssertionError(f"unencoded constructor operand {type(x)}")


def _encode(value):
    return rf.token(repr(_data(value)))


@dataclass(frozen=True)
class Lookup:
    key: str


def retain(owner, keys, reads):
    owed = reads.setdefault(owner, set())
    for key in keys:
        owed.add(_lookup(key) if key in COLUMNS or key == KEYS else key)


_lookup = cache(Lookup)


def frame(table, requested):
    """Project the graph store, not the observed answers. * needs every address but no extra values."""
    return {"at." + rf.token(k): _encode(v) if k in requested else "present"
            for k, v in dict.items(table) if k in requested or KEYS in requested}


class Loads:
    """Check all the actual owner/key pairs before sharing identical wire comparisons."""

    def __init__(self):
        self.queries = {}
        self.challenged = set()

    def record(self, owner, reads):
        keys = frozenset(r.key for r in reads if isinstance(r, Lookup))
        if not keys:
            return
        assert keys <= COLUMNS | {KEYS}
        table = owner.attrs
        store = frame(table, keys)
        names = sorted(keys)
        addresses = "|".join("*" if k == KEYS else rf.token(k) for k in names)
        expected = [(",".join(map(rf.token, table.keys())) if k == KEYS
                     else _encode(table[k]) if k in table else ABSENT) for k in names]

        def check(fields, values):
            reply = "ok operands=" + "|".join(values)
            query = rf.query("binding", {"load": addresses, **fields})
            assert self.queries.setdefault(query, reply) == reply
            return query

        original = check(store, expected)
        for i, key in enumerate(names):
            if key == KEYS:
                assert ",".join(k[3:] for k in store) == expected[i]
            else:
                assert store.get("at." + rf.token(key), ABSENT) == expected[i], key
            if (key, expected[i]) in self.challenged:
                continue
            self.challenged.add((key, expected[i]))
            # Toggle just this address. An absent key must not be encoded as present None.
            changed = store.copy()
            other = expected.copy()
            address = "at." + ("unused" if key == KEYS else rf.token(key))
            if address in changed:
                del changed[address]
                other[i] = ABSENT
            else:
                changed[address] = other[i] = _encode(None)
            if KEYS in keys:
                other[names.index(KEYS)] = ",".join(k[3:] for k in changed)
            assert other != expected and check(changed, other) != original, key


PRESENT = object()


def labelled(cell):
    """Equality (or required presence) premises from the theorem's existing structural cuts."""
    from tensor_engine.activations import ACTIVATIONS
    from tensor_engine.defn import normalise, scan, selection, structure, term
    from tensor_engine.defn.scalar import machine_epsilon
    from tensor_engine.graph import Dim
    out = cell.source
    if isinstance(out, term.Fold):
        yield "depth", out.count, None
    if cell.domain is None:
        return
    if isinstance(out, term.Rec):
        yield "span", out.labels[1].count, None
        yield "per", scan.rank_one(out).per, None
    elif projection := normalise.parts(cell.node):
        *_, floor, clamp = projection
        literal = floor if clamp else floor.value
        yield "clamp", clamp, False
        yield "default_eps", literal is machine_epsilon, False
        if literal is not machine_epsilon:
            yield "eps", literal, None
    elif selected := selection.parts(cell.node):
        scores, _, selector, normalized, floor, scale = selected
        count, axis = selector.executed_k, selector.along.dim
        yield "top_dim", count if isinstance(count, Dim) else None, None
        if isinstance(count, term.ScaledCount):
            yield "exposure_constant", Fraction(count.base_size, axis.base_size), None
        yield "exposure_scale", selector.k - axis.size, None
        yield "selection_bias", selector.arg is not scores, None
        yield "base_scale", scale.value, None
        yield "eps", floor.value if normalized else PRESENT, None
    elif isinstance(out, term.Co) and out.fn in ACTIVATIONS:
        activation = ACTIVATIONS[out.fn]
        if activation.parameter is not None:
            yield activation.parameter.option, activation.value, activation.parameter.default
    elif isinstance(cell.resource, term.Param):
        use = structure.parameter(cell.node)
        if use.matrix:
            yield "transpose", use.transposed, False
            if isinstance(use.source, term.Input):
                yield "kernel", None, None
