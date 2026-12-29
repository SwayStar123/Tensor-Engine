"""Structural witnesses for the chart proof's three native input projections.

Check the actual encoder invocation, including the number and owner of the source reads. A controlled
change may alter only its designated operand; the rest of the encoded program must stay identical.
"""
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

from tensor_engine.defn import scalar, term
from tensor_engine.defn.bounds import known_scalar
from tensor_engine.primitives.base import parameter_law


class _Lookups(Counter):
    def add(self, key):
        self[key] += 1


class _Trace(dict):
    def setdefault(self, owner, default):
        return super().setdefault(owner, _Lookups())


def observe(encode, check, active):
    def checked(owner, *args, **kwargs):
        live = active[0]
        if live is None:
            return encode(owner, *args, **kwargs)
        original = owner
        trace = _Trace()
        active[0] = trace
        try:
            result = encode(owner, *args, **kwargs)
            if not trace:
                # A warm wire may not execute its reader. Demand the same result and the required reads
                # on an equivalent fresh owner. A constant encoder still incurs the full obligation.
                fresh = replace(owner)
                assert encode(fresh, *args, **kwargs) == result, "cached chart wire differs from fresh"
                owner = fresh
            active[0] = None
            expected = check(owner, result, lambda other: encode(other, *args, **kwargs), *args, **kwargs)
            local = trace.pop(owner, _Lookups())
            assert not expected - local, (expected, local)
            for key in expected:
                assert local[key] == expected[key], (key, local, expected)
            # No other owner, extra key or surrounding guard can spend this receipt.
            live.setdefault(original, set()).update(local - expected)
            for source, keys in trace.items():
                live.setdefault(source, set()).update(keys)
            return result
        finally:
            active[0] = live
    return checked


def _mapped(op, sign):
    attrs = op.attrs.copy()
    if sign is None:
        attrs.pop("parameter_map", None)
    else:
        attrs["parameter_map"] = SimpleNamespace(sign=sign or None, value_changing=bool(sign))
    return replace(op, attrs=attrs)


def _changes_value(owner):
    mapping = owner.attrs.get("parameter_map")
    return mapping is not None and mapping.value_changing


def _constant_parameter(owner):
    """The unmapped, constant initializer contract, independent of the wire's fixed_gain bit."""
    p = owner.param
    return (not _changes_value(owner) and parameter_law(owner) == "const"
            and (p.init_law is None or known_scalar(p.init_constant)))


def check_draw(op, result, emit, zero=None):
    """The draw's third bit is whether a value-changing map was applied."""
    if op.param is None:
        return Counter()
    bits = result.split()
    assert bits[2] == str(int(_changes_value(op)))
    for sign in (None, 0, 1):
        bits[2] = str(int(bool(sign)))
        assert emit(_mapped(op, sign)).split() == bits, "parameter_map draw"
    return Counter(parameter_map=1)


def check_slots(op, result, emit, out, dims):
    """After the scalar program: a mapped bit, then exactly the input indices read as ids."""
    nodes, _, _ = scalar.program(op, term.Defn(out))
    indices = [str(n.index) for n in nodes if isinstance(n, term.Input)]

    def rest(owner, wire):
        _, prefix, _ = scalar.program(owner, term.Defn(out))
        ids = indices if "embedding" in owner.attrs else []
        head = [*prefix.split(), str(int(_changes_value(owner))), str(len(ids)), *ids]
        fields = wire.split()
        assert fields[:len(head)] == head, "embedding or parameter_map slot operands"
        return fields[len(head):]

    tail = rest(op, result)
    for sign in (None, 0, 1):
        for embedded in (False, True):
            other = _mapped(op, sign)
            if embedded:
                other.attrs["embedding"] = True
            else:
                other.attrs.pop("embedding", None)
            assert rest(other, emit(other)) == tail, "embedding or parameter_map changed other slot evidence"
    return Counter(parameter_map=1, embedding=len(indices))


def check_scalar(op, result, emit, out, floors, ceilings, precision):
    """A signed mapped leaf replaces the parameter instruction, not any other instruction."""
    nodes = term.walk(out, auxiliary=True)
    assert result[0] == nodes, "scalar wire does not describe the executed nodes"
    count = sum(isinstance(n, term.Param) for n in nodes)
    if not count:
        return Counter()
    raw = _mapped(op, None)
    _, wire, _ = emit(raw)
    prefix = f" param {len(op.inputs)} "
    instruction = prefix + str(int(_constant_parameter(raw))) + " "
    assert wire.count(instruction) == count, "incorrect fixed-gain bit"
    for other in (op, _mapped(op, 0), _mapped(op, 1), _mapped(op, -1)):
        mapping = other.attrs.get("parameter_map")
        if floors and mapping is not None:
            expected = f" leaf {int(mapping.sign == 1)} {int(mapping.sign == -1)} 0 0 0 "
        else:
            expected = prefix + str(int(_constant_parameter(other))) + " "
        actual = result if other is op else emit(other)
        assert actual[1] == wire.replace(instruction, expected), "parameter_map scalar operands"
    # With floors, an absent map first misses the signed-leaf branch and then reads the fixed-gain bit.
    return Counter(parameter_map=count * (1 + int(bool(floors) and op.attrs.get("parameter_map") is None)))
