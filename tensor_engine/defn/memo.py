"""Structural computations have no claim log. Share them even when a rule must run rather than replay."""
from contextlib import contextmanager
from contextvars import Context, ContextVar
from functools import wraps
import sys


class _Scope:
    def __init__(self):
        from .. import core
        self.native = core.available()
        self.facts = {}
        self.reading = False
        self.revision = object()
        self.tables = {}
        self.torch_disabled = sys.modules.get("torch", True) is None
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
def scope(*, fresh=False):
    """Keep terms for the outer reading. Export can request an independent factory rebind."""
    if _current.get() is not None and not fresh:
        yield
        return
    token = _current.set(_Scope())
    try:
        yield
    finally:
        _current.reset(token)


@contextmanager
def reading(*, fresh=False):
    """Bind the graph once per public analysis, not once per enclosing memo.
    A definition factory may change its returned program between calls."""
    state = _current.get()
    if not fresh and state is not None and (state.reading or _segment.get() is not None):
        yield
        return
    with scope(fresh=True):
        _current.get().reading = True
        token = _segment.set(None)
        try:
            yield
        finally:
            _segment.reset(token)


def table(name):
    state = _current.get()
    if state is None:
        return {}
    if name not in state.facts:
        state.facts[name] = {}
    return state.facts[name]


def _standalone(state):
    """An outer memo is not a promise of immutable contents between standalone calls."""
    if not state.reading and _segment.get() is None:
        revision()


def fact(fn, *, graph=False):
    """Memoise a pure fact of a labelled term, by identity, for the current reading."""
    @wraps(fn)
    def lookup(*args, **kwargs):
        state = _current.get()
        # Keyword options can supply mutable evidence, such as a set of sibling cuts.
        if state is None or kwargs:
            return fn(*args, **kwargs)
        if graph:
            _standalone(state)
        key = (fn, *args)
        store = state.facts if graph else state.intrinsic
        if key not in store:
            store[key] = fn(*args)
        return store[key]
    return lookup


def dependent(fn):
    return fact(fn, graph=True)


def term_for(primitive, op):
    state = _current.get()
    if state is None:
        return primitive.defn(op)
    _standalone(state)
    if op not in state.terms:
        state.observe(op)
        old, state.binding = state.binding, True
        try:
            state.terms[op] = primitive.defn(op)
        finally:
            state.binding = old
    return state.terms[op]


def read(owner, key):
    """A binding can depend on an absent key. Iterating reads the whole mapping."""
    state = _current.get()
    if state is not None and state.binding:
        state.keys.add((id(owner), key))


def revision():
    """For graph-dependent rule log replays: the lifetime of the structural facts they consulted."""
    from .. import core
    state = _current.get()
    if state is not None and state.native != core.available():
        invalidate()
        state.intrinsic.clear()
        state.native = core.available()
        if (segment := _segment.get()) is not None:
            segment.clear()
    if state is not None and _segment.get() is None:
        disabled = sys.modules.get("torch", True) is None
        if state.torch_disabled != disabled or any(table_key(t) != key for t, key in state.tables.items()):
            invalidate()
            state.torch_disabled = disabled
    return None if state is None else state.revision


def invalidate(owner=None, key=None):
    """On a graph edit discard derived facts. Keep bindings across writes of unread refresh metadata."""
    state = _current.get()
    if state is None or owner is not None and id(owner) not in state.objects:
        return
    state.facts.clear()
    state.revision = object()
    if key is None or (id(owner), None) in state.keys or (id(owner), key) in state.keys:
        state.terms.clear()
        state.tables.clear()
        state.keys.clear()
        state.objects.clear()
        state.alive.clear()


class Frame:
    """Persistent label bindings using the standard library's immutable
    context map. Copying a prefix takes constant time; neither a hit
    nor a miss walks the chain of preceding writes. These contexts are
    private: the only code run inside one is a single binding update."""

    def __init__(self, base=None):
        self.keys = {} if base is None else base.keys
        self.values = Context() if base is None else base.values.copy()
        self.base = base
        self.depth = 1 if base is None else base.depth + 1
        self.writes = set()

    def __setitem__(self, lab, value):
        self.writes.add(lab)
        key = self.keys.get(lab)
        if key is None:
            key = self.keys[lab] = ContextVar("axis")
        self.values.run(key.set, value)

    def get(self, lab, default=None):
        key = self.keys.get(lab)
        return self.values.get(key, default) if key is not None else default

    def __contains__(self, lab):
        return self.get(lab) is not None

    def __getitem__(self, lab):
        return self.values[self.keys[lab]]


class CountMemo(dict):
    """Cache count nodes by identity. A changed label invalidates only
    the nodes above its occurrences, via direct edges, not transitive sets."""

    def __init__(self, label):
        super().__init__()
        self.label = label
        self.parents = {}
        self.occurrences = {}
        self.nodes = {}
        self.live = set()
        self.checkpoint = None

    def resume(self, frame):
        """Invalidate only bindings written since the common ancestor.
        A failed computation has no checkpoint, so recheck every live
        dependency. Consecutive prefixes just inherit the pending edits."""
        state, self.checkpoint = self.checkpoint, None
        if state is None:
            return set(self.occurrences)
        old, dirty = state
        while old is not frame:
            if frame is None or old is not None and old.depth >= frame.depth:
                dirty.update(old.writes)
                old = old.base
            else:
                dirty.update(frame.writes)
                frame = frame.base
        return dirty

    def register(self, x):
        pending = [x]
        while pending:
            item = pending.pop()
            key = id(item)
            if key in self.live:
                continue
            self.live.add(key)
            self.nodes[key] = item
            if isinstance(item, self.label):
                self.occurrences.setdefault(item, set()).add(key)
                self.parents.setdefault(id(item.extent), set()).add(key)
                if isinstance(item.extent, self.label):
                    # _shape can follow a label alias without calling _count.
                    pending.append(item.extent)
            elif isinstance(item, tuple):
                for v in item[1:]:
                    self.parents.setdefault(id(v), set()).add(key)

    def __setitem__(self, key, entry):
        if key not in self.live:
            self.register(entry[0])
        super().__setitem__(key, entry)

    def rebind(self, label):
        return self.evict(self.occurrences.pop(label, ()))

    def evict(self, keys):
        todo, changed = list(keys), set()
        while todo:
            key = todo.pop()
            if key in self.live:
                self.live.remove(key)
                changed.add(key)
                self.pop(key, None)
                # Recomputing a count reinstalls these edges. A later
                # rebind must not walk its already evicted ancestors.
                todo.extend(self.parents.pop(key, ()))
        return changed


def map_tuples(root, leaf, *, terminal=None, memo=None, reference=None):
    """Substitute leaves once per occurrence identity without unrolling count DAGs."""
    done = {} if memo is None else memo
    pending = [root]
    while pending:
        item = pending.pop()
        if id(item) in done:
            continue
        if reference is not None and (target := reference(item)) is not None:
            if id(target) not in done:
                pending.extend([item, target])
                continue
            value = done[id(target)]
        elif type(item) is not tuple or terminal is not None and terminal(item):
            value = leaf(item)
        else:
            missing = [v for v in item if id(v) not in done]
            if missing:
                pending.extend([item, *missing])
                continue
            parts = tuple(done[id(v)] for v in item)
            value = item if all(x is y for x, y in zip(item, parts)) else parts
        if isinstance(done, CountMemo):
            done.register(item)
        done[id(item)] = value
    return done[id(root)]


class TupleIndex:
    """Intern immutable count-expression DAGs without hashing their unfolded trees."""

    def __init__(self):
        self.ids = {}
        self.nodes = {}
        self.values = []

    def canonical(self, root):
        return self.values[self.key(root)]

    def key(self, root):
        pending = [root]
        while pending:
            value = pending.pop()
            if id(value) in self.nodes:
                continue
            if isinstance(value, slice):
                # Slices are not hashable on Python 3.11. Keep their type
                # distinct from an extent tuple with the same components.
                key = (slice, *((type(n), n) for n in (value.start, value.stop, value.step)))
            elif isinstance(value, tuple):
                missing = [v for v in value if id(v) not in self.nodes]
                if missing:
                    pending.extend([value, *missing])
                    continue
                key = tuple(self.nodes[id(v)][1] for v in value)
            else:
                # Execution distinguishes an integer axis from e.g. 1.0.
                key = type(value), value
            slot = self.ids.setdefault(key, len(self.ids))
            if slot == len(self.values):
                self.values.append(tuple(self.values[k] for k in key) if isinstance(value, tuple) else value)
            self.nodes[id(value)] = value, slot
        return self.nodes[id(root)][1]


class IdentityKey:
    """Hold a callable by identity, independent of user-defined equality and hashing."""
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return id(self.value)

    def __eq__(self, other):
        return isinstance(other, IdentityKey) and self.value is other.value


def snapshot(records, *, syntax=False, structural=False):
    """Flat evidence key: shared containers are references, not recursive reprs.
    Keep table objects for content checks even during a structural memo scope."""
    from dataclasses import fields, is_dataclass
    from fractions import Fraction
    from ..graph import _TensorSource
    import numpy as np
    torch = sys.modules.get("torch")
    nodes, slots, tables, queue = [], {}, [], []

    def node(value):
        # Pickling may change the sharing of immutable scalar objects.
        identity = id(value)
        if type(value) in (str, bytes, int, float, Fraction, bool, type(None)):
            identity = type(value), value.hex() if type(value) is float else value
        if identity not in slots:
            slots[identity] = len(queue)
            queue.append(value)
        return slots[identity]

    node(records)
    for value in queue:  # each child is queued once, independent of graph depth
        if isinstance(value, dict):
            key = tuple((node(a), node(b)) for a, b in value.items())
        elif isinstance(value, (tuple, list)):
            key = tuple(map(node, value))
        elif isinstance(value, (str, bytes, int, float, Fraction, type(None))):
            key = value
        elif (syntax or structural) and isinstance(value, _TensorSource):
            key = None  # an identity-only graph marker: node numbering already preserves aliases
        elif (syntax or structural) and is_dataclass(value) and not isinstance(value, type):
            key = tuple((f.name, node(getattr(value, f.name))) for f in fields(value) if f.init)
        elif (syntax or structural) and isinstance(value, slice):
            key = (node(value.start), node(value.stop), node(value.step))
        elif syntax and callable(value):
            code = getattr(value, "__code__", None)
            key = None if code is None else (code.co_filename, code.co_firstlineno, code.co_code)
        elif (syntax or structural) and isinstance(value, frozenset):
            key = value
        elif isinstance(value, np.ndarray) or torch is not None and isinstance(value, torch.Tensor):
            handle = IdentityKey(value)
            key = len(tables) if syntax or structural else handle
            tables.append(handle)
        else:
            key = IdentityKey(value)
        kind = type(value)
        nodes.append(((kind.__module__, kind.__qualname__), key))
    return tuple(nodes), tuple(tables)


def table_key(handle):
    """A table element hidden by display truncation can change the divisor proof."""
    import numpy as np
    value = handle.value
    if isinstance(value, np.ndarray):
        return value.shape, value.dtype, value.tobytes()
    import torch
    # contiguous() may retain an arbitrary stride (even zero) on a singleton axis.
    # These are graph constants, not differentiated arguments. A grad/JVP
    # transform must not turn the snapshot itself into a storageless tensor.
    with torch._C._DisableFuncTorch():
        data = value.detach().cpu().reshape(-1).clone(memory_format=torch.contiguous_format)
        return tuple(value.shape), value.dtype, data.view(torch.uint8).numpy().tobytes()


def watch(tables):
    """The term cache can outlive an in-place write that bypasses Editable."""
    state = _current.get()
    if state is not None:
        for t in tables:
            if t not in state.tables:
                state.tables[t] = table_key(t)


def watch_value(handle):
    """Observe the table before the first scalar fact, even outside block analysis."""
    import numpy as np
    if _current.get() is not None:
        torch = sys.modules.get("torch")
        if isinstance(handle.value, np.ndarray) or torch is not None and isinstance(handle.value, torch.Tensor):
            watch((handle,))


_segment = ContextVar("fixed_data", default=None)


@contextmanager
def data_pass():
    """Only share mutable table reductions inside one non-yielding graph traversal."""
    if _segment.get() is not None:
        yield
        return
    revision()
    token = _segment.set({})
    try:
        yield
    finally:
        _segment.reset(token)


def per_pass(fn):
    @wraps(fn)
    def lookup(*args):
        segment = _segment.get()
        if segment is None:
            return fn(*args)
        key = (fn, *args)
        if key not in segment:
            segment[key] = fn(*args)
        return segment[key]
    return lookup
