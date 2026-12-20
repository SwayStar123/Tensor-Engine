"""Graph attributes own their mutable containers. In-place edits invalidate structural facts."""
from .defn.memo import invalidate, map_tuples, read


def _owned(x):
    """Own mutable containers and preserve shared count DAGs without recursive descent."""
    if type(x) not in (dict, list, tuple):
        return x
    known, pending, active = {}, [(x, False)], set()
    while pending:
        v, returning = pending.pop()
        if id(v) in known:
            continue
        if type(v) not in (dict, list, tuple):
            known[id(v)] = v
            continue
        children = v.values() if type(v) is dict else v
        if not returning:
            if id(v) in active:
                raise ValueError("graph attributes cannot contain a cycle")
            active.add(id(v))
            pending.append((v, True))
            pending.extend((c, False) for c in children if id(c) not in known)
            continue
        active.remove(id(v))
        if type(v) is dict:
            obj = _Nested()
            for k, item in v.items():
                dict.__setitem__(obj, k, known[id(item)])
        else:
            obj = (tuple if type(v) is tuple else EditableList)(known[id(c)] for c in children)
        known[id(v)] = obj
    return known[id(x)]


def _copy(value, memo):
    """Python's tuple deepcopy deliberately skips memoizing an unchanged
    tuple. Keep those entries too: a layout can share arbitrary prefixes."""
    from copy import deepcopy
    if type(value) is not tuple:
        return deepcopy(value, memo)
    return map_tuples(value, lambda v: deepcopy(v, memo), memo=memo)


def _edit(method):
    def edit(self, *args, **kw):
        invalidate()
        return method(self, *args, **kw)
    return edit


class Attributes(dict):
    def __getitem__(self, k):
        read(self, k)
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        read(self, k)
        return dict.get(self, k, default)

    def __contains__(self, k):
        read(self, k)
        return dict.__contains__(self, k)

    def __len__(self):
        read(self, None)
        return dict.__len__(self)

    def __iter__(self):
        read(self, None)
        return dict.__iter__(self)

    def items(self):
        read(self, None)
        return dict.items(self)

    def keys(self):
        read(self, None)
        return dict.keys(self)

    def values(self):
        read(self, None)
        return dict.values(self)

    def _changed(self, k):
        invalidate(self, k)

    def __init__(self, values=()):
        super().__init__((k, _owned(v)) for k, v in dict(values).items())

    def __setitem__(self, k, v):
        self._changed(k)
        super().__setitem__(k, _owned(v))

    def setdefault(self, k, value=None):
        if k not in self:
            self[k] = value
        return self[k]

    def update(self, *args, **kw):
        for k, v in dict(*args, **kw).items():
            self[k] = v

    def __ior__(self, other):
        self.update(other)
        return self

    def pop(self, k, *default):
        if k in self:
            self._changed(k)
        return super().pop(k, *default)

    __delitem__ = _edit(dict.__delitem__)
    clear = _edit(dict.clear)
    popitem = _edit(dict.popitem)

    def __deepcopy__(self, memo):
        clone = type(self)()
        memo[id(self)] = clone
        for k, v in dict.items(self):
            dict.__setitem__(clone, _copy(k, memo), _copy(v, memo))
        return clone


class _Nested(Attributes):
    def _changed(self, k):
        invalidate()


class EditableList(list):
    def __deepcopy__(self, memo):
        clone = type(self)()
        memo[id(self)] = clone
        list.extend(clone, (_copy(x, memo) for x in self))
        return clone

    def __setitem__(self, k, v):
        invalidate()
        super().__setitem__(k, map(_owned, v) if isinstance(k, slice) else _owned(v))

    def append(self, x):
        invalidate()
        super().append(_owned(x))

    def extend(self, xs):
        invalidate()
        super().extend(list(map(_owned, xs)))

    def insert(self, i, x):
        invalidate()
        super().insert(i, _owned(x))

    def __iadd__(self, xs):
        self.extend(xs)
        return self

    __imul__ = _edit(list.__imul__)
    __delitem__ = _edit(list.__delitem__)
    clear = _edit(list.clear)
    pop = _edit(list.pop)
    remove = _edit(list.remove)
    reverse = _edit(list.reverse)
    sort = _edit(list.sort)


class Editable:
    """The mutable graph records whose fields can determine a term."""

    def __deepcopy__(self, memo):
        clone = type(self).__new__(type(self))
        memo[id(self)] = clone
        for key, value in vars(self).items():
            object.__setattr__(clone, key, _copy(value, memo))
        return clone

    def __setattr__(self, key, value):
        invalidate(self)
        if key in ("attrs", "position_extents") and type(value) is dict:
            value = Attributes(value)
        object.__setattr__(self, key, value)
