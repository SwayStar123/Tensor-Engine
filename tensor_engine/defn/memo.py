"""Structural computations have no claim log. Share them even when a rule must run rather than replay."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from weakref import WeakKeyDictionary, WeakSet, WeakValueDictionary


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
        if key not in store:
            store[key] = fn(*args)
        return store[key]
    return lookup


def dependent(fn):
    return fact(fn, graph=True)


def term_for(primitive, op):
    from .rows import certified
    state = _current.get()
    if state is None:
        return certified(op, primitive.defn(op))
    if op not in state.terms:
        state.observe(op)
        old, state.binding = state.binding, True
        try:
            # certified's nested term_for stores the term as written; facts memoised there must not read its spelling
            state.terms[op] = certified(op, primitive.defn(op))
        finally:
            state.binding = old
    return state.terms[op]


def read(owner, key):
    """A binding can depend on an absent key. Iterating reads the whole mapping."""
    state = _current.get()
    if state is not None and state.binding:
        state.keys.add((id(owner), key))


# Direct graph builders run outside a reading scope. Their provisional checks never feed solver admission.
_building = WeakKeyDictionary()
_watched = WeakValueDictionary()


def checked_sequences(counts):
    if counts not in _building:
        _building[counts] = WeakSet()
    return _building[counts]


def watch_sequence(source, counts):
    """Expire the construction cache on edits to a checked wire, producer or layout declaration."""
    op = source.producer
    owners = () if op is None else (op, op.attrs, op.param)
    for owner in (source, counts, counts.position_extents, *owners):
        if owner is not None:
            _watched[id(owner)] = owner


def invalidate(owner=None, key=None):
    """On a graph edit discard derived facts. Keep bindings across writes of unread refresh metadata."""
    if _watched and (owner is None or id(owner) in _watched):
        _building.clear()
        _watched.clear()
    state = _current.get()
    if state is None or owner is not None and id(owner) not in state.objects:
        return
    state.facts.clear()
    if key is None or (id(owner), None) in state.keys or (id(owner), key) in state.keys:
        state.terms.clear()
        state.keys.clear()
        state.objects.clear()
        state.alive.clear()
