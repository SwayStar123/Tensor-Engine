"""Graph attributes own their mutable containers. In-place edits invalidate structural facts."""
from .defn.memo import invalidate, read


def _owned(x, tuples=None):
    if type(x) is dict:
        return _Nested(x)
    if type(x) is list:
        return EditableList(map(_owned, x))
    if type(x) is tuple:
        # Count expressions are DAGs: preserve sharing while taking ownership.
        if tuples is None:
            tuples = {}
        if id(x) not in tuples:
            tuples[id(x)] = tuple(_owned(v, tuples) for v in x)
        return tuples[id(x)]
    return x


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
        from copy import deepcopy
        clone = type(self)()
        memo[id(self)] = clone
        for k, v in dict.items(self):
            dict.__setitem__(clone, deepcopy(k, memo), deepcopy(v, memo))
        return clone


class _Nested(Attributes):
    def _changed(self, k):
        invalidate()


class EditableList(list):
    def __deepcopy__(self, memo):
        from copy import deepcopy
        clone = type(self)()
        memo[id(self)] = clone
        list.extend(clone, (deepcopy(x, memo) for x in self))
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

    def __setattr__(self, key, value):
        invalidate(self)
        if key in ("attrs", "position_extents") and type(value) is dict:
            value = Attributes(value)
        object.__setattr__(self, key, value)
