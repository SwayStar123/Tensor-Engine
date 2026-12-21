"""Normal forms propose cuts. Only correspondence against the original wires licenses them."""
from __future__ import annotations

import heapq
import math
import sys
from dataclasses import fields, replace
from fractions import Fraction
from hashlib import blake2b

from ..checks import Passed
from . import term as t


def same_factor(a, b) -> Passed:
    """Only identical interned reads can be squared; draws and storage have identity."""
    return a is b


def rebuild(node, children):
    """Substitute immediate term fields without recursing into labels, laws or tables."""
    if isinstance(node, t.Stop):
        return t.Stop(children[node.arg])
    changes = {}
    for field in fields(node):
        value = getattr(node, field.name)
        if isinstance(value, t.Term):
            changes[field.name] = children.get(value, value)
        elif isinstance(value, tuple) and value and isinstance(value[0], t.Term):
            changes[field.name] = tuple(children.get(v, v) for v in value)
    return replace(node, **changes) if changes else node


def number(node):
    if (isinstance(node, t.Const) and not node.labels and node.like is None and node.scale is None
            and node.table is None and type(node.value) in (float, int, Fraction)
            and (not isinstance(node.value, float) or math.isfinite(node.value))):
        return Fraction(node.value)
    return None


def _literal(q):
    # Do not silently round a rational in the proposal (the valued wire records floats exactly).
    return t.Const((), float(q) if abs(q) <= sys.float_info.max and float(q) == q else q)


def _is(x, fn):
    return isinstance(x, t.Co) and x.fn == fn and x.attr is None


_CLASS = {t.Param: 1, t.Buf: 2, t.Const: 3, t.Fac: 4}


class _Forms:
    def __init__(self, port):
        self.port = port
        self.keys = {}
        self.reach = {}
        self.intern = {}
        self.chains = {}
        self.finished = {}
        self.used = set()

    def put(self, x):
        if x in self.keys:
            return x
        children = t.children(x, auxiliary=True)
        # Never use a digest for equality. In particular two fresh resources of identical shape are distinct.
        if isinstance(x, (t.Input, t.Co, t.Ein, t.Red, t.Stop, t.Fac)) or number(x) is not None:
            # A function constant may be opaque (unhashable): such nodes keep their identity.
            if not isinstance(x, t.Co) or x.attr is None:
                x = self.intern.setdefault((type(x), *(getattr(x, f.name) for f in fields(x))), x)
        if x in self.keys:
            return x
        # Union postorder runs, not subtree sizes: a diamond shares its entire prefix.
        i = len(self.reach)
        runs = []
        for lo, hi in heapq.merge(*(self.reach[a] for a in children), [(i, i + 1)]):
            if runs and lo <= runs[-1][1]:
                runs[-1] = runs[-1][0], max(hi, runs[-1][1])
            else:
                runs.append((lo, hi))
        self.reach[x] = runs
        size = sum(hi - lo for lo, hi in runs)
        tag = (type(x).__name__, x.labels, getattr(x, "fn", None), getattr(x, "how", None),
               getattr(x, "over", None), number(x), getattr(x, "slots", None), tuple(self.keys[a] for a in children))
        digest = blake2b(repr(tag).encode(), digest_size=16).digest()
        self.keys[x] = (_CLASS.get(type(x), 0), size, getattr(x, "index", math.inf), digest)
        if self.port and isinstance(x, t.Move):
            # A peer broadcast binds the original port; keep the local rule's port numbering.
            self.keys[x] = self.keys[self.port(x)]
        return x

    def product(self, a, b, labels):
        if same_factor(a, b):
            return self.put(t.Co(labels, "sq", (self.finish(a),)))
        # Delay sorting until a maximal chain ends. True means no non-leaf factor yet.
        # A shared product is a cut, not a list to expand once per path.
        for child in (a, b):
            if child in self.used:
                self.finish(child)
            self.used.add(child)
        left = type(a) in _CLASS or self.chains.get(a, False) and a not in self.finished
        right = type(b) in _CLASS or self.chains.get(b, False) and b not in self.finished
        if not (left or right):
            a, b = self.finish(a), self.finish(b)
        pair = tuple(sorted((a, b), key=self.keys.get))
        out = self.put(t.Co(labels, "mul", pair))
        if left or right:
            self.chains[out] = left and right
        return out

    def finish(self, x):
        if x not in self.chains:
            return x
        if x in self.finished:
            return self.finished[x]
        factors, pending = [], [x]
        scalar = None
        while pending:
            a = pending.pop()
            if a in self.finished:
                factors.append(self.finished[a])
            elif a in self.chains:
                pending.extend(a.args)
            elif (q := number(a)) is not None:
                scalar = q if scalar is None else scalar * q
            else:
                factors.append(a)
        if scalar is not None:
            factors.append(self.put(_literal(scalar)))
        out, *tail = sorted(factors, key=self.keys.get)
        for i, b in enumerate(tail):
            product = t.co("mul", out, b)
            if i + 1 == len(tail):
                product = replace(product, labels=x.labels)
            out = self.put(product)
        self.finished[x] = out
        return out

    def form(self, x):
        if not _is(x, "mul"):
            changed = {a: self.finish(a) for a in t.children(x, auxiliary=True) if a in self.chains}
            if changed:
                x = rebuild(x, changed)
        if (isinstance(x, t.Red) and x.how == "sum" and x.groups == 1 and x.over and x.first is None
                and _is(x.arg, "mul") and len(x.arg.args) == 2):
            a, b = x.arg.args
            # Equal layouts already admit the pointwise product and an arbitrary labelled reduction.
            if (a.labels != b.labels and set(x.over) <= set(a.labels) & set(b.labels)
                    and x.labels == tuple(l for l in x.arg.labels if l not in x.over)):
                return self.put(t.ein(x.labels, a, b))
        if isinstance(x, t.Ein):
            return self.put(replace(x, args=tuple(sorted(x.args, key=self.keys.get))))
        if not isinstance(x, t.Co) or x.attr is not None:
            return self.put(x)
        if x.fn == "neg" and len(x.args) == 1:
            return self.product(x.args[0], self.put(t.Const((), -1)), x.labels)
        if x.fn == "reciprocal" and len(x.args) == 1 and _is(x.args[0], "sqrt"):
            return self.put(t.Co(x.labels, "rsqrt", x.args[0].args))
        if len(x.args) != 2:
            return self.put(x)
        a, b = x.args
        if x.fn == "pow":
            if fn := {2: "sq", .5: "sqrt", -.5: "rsqrt", -1: "reciprocal"}.get(number(b)):
                return self.form(t.Co(x.labels, fn, (a,)))
        if x.fn == "div":
            if _is(b, "sqrt"):
                inv = self.put(t.Co(b.labels, "rsqrt", b.args))
                return inv if number(a) == 1 else self.product(a, inv, x.labels)
            if q := number(b):
                return self.product(a, self.put(_literal(1 / q)), x.labels)
        if x.fn == "mul":
            return self.product(a, b, x.labels)
        if x.fn in ("add", "max", "min"):
            a, b = sorted(x.args, key=self.keys.get)
            if x.fn == "add":
                for pos, neg in ((a, b), (b, a)):
                    if _is(neg, "mul") and number(neg.args[1]) == -1:
                        return self.put(t.Co(x.labels, "sub", (pos, neg.args[0])))
            return self.put(replace(x, args=(a, b)))
        return self.put(x)


def canonical(root: t.Term, *, sources=None, port=None) -> t.Term:
    """Preserve physical output order even where the order of the operands changes."""
    forms = _Forms(port)
    known = {}
    for x in t.walk(root, auxiliary=True):
        node = known[x] = forms.form(rebuild(x, known))
        if sources is not None:
            sources[node] = x
    result = forms.finish(known[root])
    if sources is not None:
        for x, y in forms.finished.items():
            if x in sources:
                sources[y] = sources[x]
    return result
