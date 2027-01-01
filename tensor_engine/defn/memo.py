"""Structural computations have no claim log. Share them even when a rule must run rather than replay."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps


class _Scope:
    def __init__(self):
        self.facts = {}
        self.intrinsic = {}
        self.terms = {}
        self.objects = set()
        self.alive = []
        self.keys = set()
        self.binding = False

    def observe(self, op):
        """Include upstream placements and count contexts, but not copies that are still being built."""
        pending = [op]
        while pending:
            x = pending.pop()
            if id(x) in self.objects:
                continue
            seen = [x, x.attrs, x.param, x.output, *x.inputs]
            if x.counts is not None:
                seen += [x.counts, x.counts.position_extents]
            self.objects.update(map(id, seen))
            self.alive += seen       # a freed object's id must not be reused while the scope trusts it
            if x.param is not None and x.param.init_use is not None:
                pending.append(x.param.init_use)
            pending.extend(t.producer for t in x.inputs if t.producer is not None)


_current = ContextVar("term_facts", default=None)
_ABSENT = object()      # not yet in a store (a fact or term can be None)


@contextmanager
def scope():
    """Keep terms and their facts for the outermost reading, apart from the bounded memo of rule evaluations."""
    if _current.get() is not None:
        yield
        return
    token = _current.set(_Scope())
    try:
        yield
    finally:
        _current.reset(token)


def table(name):
    state = _current.get()
    if state is None:
        return {}
    if name not in state.facts:
        state.facts[name] = {}
    return state.facts[name]


def fact(fn, *, graph=False):
    """Memoise a pure fact of a labelled term, by identity, for the current reading."""
    @wraps(fn)
    def lookup(*args, **kwargs):
        state = _current.get()
        # Keyword options can supply mutable evidence, such as a set of sibling cuts.
        if state is None or kwargs:
            return fn(*args, **kwargs)
        key = (fn, *args)
        store = state.facts if graph else state.intrinsic
        found = store.get(key, _ABSENT)
        if found is _ABSENT:
            found = store[key] = fn(*args)
        return found
    return lookup


def dependent(fn):
    return fact(fn, graph=True)


def derive(primitive, op):
    """``op``'s term, certified (`rows.certified`)."""
    from .rows import certified
    return certified(op, primitive.defn(op))


def term_for(primitive, op):
    state = _current.get()
    if state is None:
        return derive(primitive, op)
    found = state.terms.get(op, _ABSENT)
    if found is _ABSENT:
        state.observe(op)
        old, state.binding = state.binding, True
        try:
            # certified's nested term_for stores the term as written; facts memoised there must not read its spelling
            found = state.terms[op] = derive(primitive, op)
        finally:
            state.binding = old
    return found


def read(owner, key):
    """A binding can depend on an absent key. Iterating reads the whole mapping."""
    state = _current.get()
    if state is not None and state.binding:
        state.keys.add((id(owner), key))


def invalidate(owner=None, key=None):
    """On a graph edit discard derived facts. Keep bindings across writes of unread refresh metadata."""
    state = _current.get()
    if state is None or owner is not None and id(owner) not in state.objects:
        return
    state.facts.clear()
    if key is None or (id(owner), None) in state.keys or (id(owner), key) in state.keys:
        state.terms.clear()
        state.keys.clear()
        state.objects.clear()
        state.alive.clear()
