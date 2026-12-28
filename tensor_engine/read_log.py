"""What the trace's builder reads off the user's modules and FX graphs, in each build (`Reads`): every module it holds
is a view logging each setting read off it (private ones and its classes' plain values too, torch's registries
aside) and every FX node's arguments are containers logging each literal read from them; `_Builder.check_reads` holds a
reading of the base build alone to every build. Tensor values come through each build's recorded run, which the
replay compares itself.
`tools/code_check.py` (frontend-direct-read) keeps builder code from reaching around the views and containers.
"""
from __future__ import annotations

import contextlib
import inspect
import sys
from dataclasses import dataclass, field

import torch
import torch.fx as fx
import torch.nn as nn

from .errors import FrontendError

REGISTRIES = frozenset(vars(nn.Module())) - {"training"}     # torch's bookkeeping, not settings
_LOGS: dict[int, tuple] = {}            # a live view's id -> (its Reads, build, path)
_VIEW_CLASSES: dict[type, type] = {}
_MISSING = object()


def kind_of(module: nn.Module) -> type:
    """``module``'s class, through a view."""
    return getattr(type(module), "_viewed", type(module))


def _class_setting(kind: type, name: str) -> bool:
    """Whether ``name`` is a plain value on ``kind``'s classes (a setting read through ``self``), not a method or
    descriptor."""
    value = inspect.getattr_static(kind, name, _MISSING)
    return value is not _MISSING and not callable(value) and not hasattr(type(value), "__get__")


def _view_class(kind: type) -> type:
    def __getattribute__(self, name):
        entry = _LOGS.get(id(self))
        if entry is not None and name not in REGISTRIES and not name.startswith("__") and (
                name in object.__getattribute__(self, "__dict__") or _class_setting(kind, name)):
            entry[0].seen.add(("setting", entry[2], name, entry[1]))
        return object.__getattribute__(self, name)

    def __getattr__(self, name):        # a child (`get_submodule`, attribute access) as a view of its own
        value = kind.__getattr__(self, name)
        entry = _LOGS.get(id(self))
        if isinstance(value, nn.Module) and entry is not None:
            return entry[0].view(value, entry[1], f"{entry[2]}.{name}" if entry[2] else name)
        return value

    def named_modules(self, memo=None, prefix="", remove_duplicate=True):
        entry = _LOGS.get(id(self))
        for name, module in kind.named_modules(self, memo, prefix, remove_duplicate):
            yield name, (module if entry is None or module is self else
                         entry[0].view(module, entry[1], ".".join(filter(None, (entry[2], name)))))

    def named_children(self):
        entry = _LOGS.get(id(self))
        for name, module in kind.named_children(self):
            yield name, (module if entry is None else
                         entry[0].view(module, entry[1], ".".join(filter(None, (entry[2], name)))))

    return type(kind.__name__, (kind,), {
        "__getattribute__": __getattribute__, "__getattr__": __getattr__, "named_modules": named_modules,
        "named_children": named_children, "_viewed": kind})


class _Logged:
    """A sequence of a node's arguments that logs its literals as read (`Reads.wrap`) on every read: by index, slice,
    iteration (unpacking, ``*``, ``list``), comparison, hashing, membership, search, concatenation and printing."""

    def _items(self):
        raise NotImplementedError

    def _read(self, index=None):
        self.note(range(len(self)) if index is None else index if isinstance(index, int) else range(len(self))[index])

    def __getitem__(self, index):
        self._read(index)
        return self._items()[index]

    def __iter__(self):
        self._read()
        return iter(self._items())

    def __eq__(self, other):
        self._read()
        return self._items() == other

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        self._read()
        return hash(self._items())

    def __contains__(self, value):
        self._read()
        return value in self._items()

    def index(self, *args):
        self._read()
        return self._items().index(*args)

    def count(self, value):
        self._read()
        return self._items().count(value)

    def __add__(self, other):
        self._read()
        return self._items() + other

    def __radd__(self, other):
        self._read()
        return other + self._items()

    def __mul__(self, times):
        self._read()
        return self._items() * times

    __rmul__ = __mul__

    def __repr__(self):
        self._read()
        return repr(self._items())

    __str__ = __repr__

    def __lt__(self, other):
        self._read()
        return self._items() < other

    def __le__(self, other):
        self._read()
        return self._items() <= other

    def __gt__(self, other):
        self._read()
        return self._items() > other

    def __ge__(self, other):
        self._read()
        return self._items() >= other

    def __reversed__(self):
        self._read()
        return reversed(self._items())

    def __reduce__(self):        # a copy or pickle is the plain container
        self._read()
        return type(self._items()), (self._items(),)


class _Args(_Logged, tuple):
    def __new__(cls, items, note):
        args = tuple.__new__(cls, items)
        args.note = note
        return args

    def _items(self):
        return tuple(tuple.__iter__(self))


class _List(_Logged, list):
    __hash__ = None

    def __init__(self, items, note):
        list.__init__(self, items)
        self.note = note

    def _items(self):
        return list(list.__iter__(self))


class _Kwargs(dict):
    """A node's keyword arguments that log each value read."""

    def __init__(self, items, note):
        super().__init__(items)
        self.note = note

    def __getitem__(self, key):
        self.note(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in self:
            self.note(key)
        return super().get(key, default)

    def __iter__(self):        # overriding it turns off dict's C fast path: ``**kwargs`` reads through __getitem__
        return super().__iter__()

    def _whole(self, name):
        def read(*args):
            self.note(list(self.keys()))
            return getattr(dict(dict.items(self)), name)(*args)
        return read

    pop = property(lambda self: self._whole("pop"))
    popitem = property(lambda self: self._whole("popitem"))
    setdefault = property(lambda self: self._whole("setdefault"))
    copy = property(lambda self: self._whole("copy"))

    def __reduce__(self):
        self.note(list(self.keys()))
        return dict, (dict(dict.items(self)),)
    __repr__ = __str__ = property(lambda self: self._whole("__repr__"))

    def items(self):
        self.note(list(self.keys()))
        return super().items()

    def values(self):
        self.note(list(self.keys()))
        return super().values()

    def __eq__(self, other):
        self.note(list(self.keys()))
        return dict(super().items()) == other

    def __ne__(self, other):
        return not self == other


_WALKS = (fx.node.map_arg, fx.node.map_aggregate, torch._C._fx_map_arg, torch._C._fx_map_aggregate)
_CAPTURING: list = []


def _walk_bindings() -> list:
    """Snapshot all aliases afresh, without an audited id() call per global."""
    arg, aggregate, c_arg, c_aggregate = _WALKS
    found = []
    for module in list(sys.modules.values()):
        if module is None:
            continue
        namespace = getattr(module, "__dict__", {})
        items = namespace.copy().items() if type(namespace) is dict else list(namespace.items())
        for name, value in items:
            if value is arg or value is aggregate or value is c_arg or value is c_aggregate:
                found.append((module, name, value))
    return found


def _read_all(value, seen: frozenset = frozenset()):
    """``value`` after logging every literal of the logging containers it holds."""
    if id(value) in seen:
        return value
    seen = seen | {id(value)}     # the ancestors only: a value shared by siblings is read in each
    if isinstance(value, _Logged):
        value._read()
    elif isinstance(value, _Kwargs):
        value.note(list(value.keys()))
    if isinstance(value, (tuple, list)):
        for item in (value._items() if isinstance(value, _Logged) else value):
            _read_all(item, seen)
    elif isinstance(value, dict):
        for item in dict.values(value):
            _read_all(item, seen)
    return value


def _logging(walk):
    def logged(a, fn):
        return walk(_read_all(a), fn)
    return logged


@dataclass
class Reads:
    """The readings logged while capturing: (``"setting"``, module path, name, build), (``"parameter"``, name, fact,
    0) and (``"arg"``, node name, path into its arguments, build); ``raw`` keeps each wrapped node's own arguments to
    read the values back."""
    seen: set = field(default_factory=set)
    raw: dict = field(default_factory=dict)     # (build, node name) -> (args, kwargs) as traced
    views: dict = field(default_factory=dict)   # (build, path) -> its view

    def view(self, module: nn.Module, build: int, path: str) -> nn.Module:
        """``module`` of ``build`` at ``path`` as a view logging the settings read off it."""
        if (build, path) not in self.views:
            kind = type(module)
            view = object.__new__(_VIEW_CLASSES.setdefault(kind, _view_class(kind)))
            object.__setattr__(view, "__dict__", module.__dict__)
            _LOGS[id(view)] = (self, build, path)
            self.views[build, path] = view
        return self.views[build, path]

    def wrap(self, node: fx.Node, build: int) -> None:
        """``node``'s arguments as logging containers (`unwrap` restores them)."""
        self.raw[build, node.name] = (node._args, node._kwargs)

        def logged(value, path):
            def note(index):
                indices = [index] if isinstance(index, (int, str)) else index
                for k in indices:
                    if not isinstance(value[k], (tuple, list, dict, fx.Node)):
                        self.seen.add(("arg", node.name, (*path, k), build))
            if type(value) is tuple:
                return _Args((logged(item, (*path, k)) for k, item in enumerate(value)), note)
            if type(value) is list:
                return _List((logged(item, (*path, k)) for k, item in enumerate(value)), note)
            if isinstance(value, dict):
                return _Kwargs({key: logged(item, (*path, key)) for key, item in value.items()}, note)
            return value

        node._args, node._kwargs = logged(node._args, ("args",)), logged(node._kwargs, ("kwargs",))

    @contextlib.contextmanager
    def capturing(self, gms):
        """Every build's nodes logging their arguments inside, and every module binding of fx's walks (`map_arg`,
        `map_aggregate`, Python and C) logging every literal it walks; all restored, and the views stopped, after."""
        if _CAPTURING:
            raise RuntimeError("read capture does not nest")
        _CAPTURING.append(self)
        walks = []
        try:
            walks = _walk_bindings()
            for module, name, walk in walks:
                setattr(module, name, _logging(walk))
            for build, gm in enumerate(gms):
                for node in gm.graph.nodes:
                    self.wrap(node, build)
            yield self
        finally:
            _CAPTURING.clear()
            for module, name, walk in walks:
                setattr(module, name, walk)
            for build, gm in enumerate(gms):
                for node in gm.graph.nodes:
                    if (build, node.name) in self.raw:
                        node._args, node._kwargs = self.raw[build, node.name]
            for view in self.views.values():
                _LOGS.pop(id(view), None)

    def parameter(self, name: str, fact: str) -> None:
        """Log the base build's parameter ``name``'s ``fact`` (`frontend._parameter_fact` reads it in each build)."""
        self.seen.add(("parameter", name, fact, 0))

    def value(self, kind: str, where: str, slot, build: int, modules: list):
        """What ``build`` holds at a reading: a module setting, or an argument at ``slot`` (a path into the node's
        args and kwargs as traced)."""
        if kind == "setting":
            module = modules[build][where]
            if slot in vars(module) or _class_setting(type(module), slot):
                return getattr(module, slot)
            raise FrontendError(f"{where}.{slot}: the base build's forward reads this setting, which build {build} "
                                "does not hold as a value")
        value = dict(zip(("args", "kwargs"), self.raw[build, where]))
        for key in slot:
            value = value[key]
        return value
