"""What the trace's builder reads off the user's modules and FX graphs, in each build (`Reads`).

Inside `Reads.capturing`, every module the builder holds is a view sharing its state that logs each setting read off
it (private ones too, torch's registries aside), and every FX node's arguments are containers that log each literal
read from them (indexing, iteration, comparison). `_Builder.check_reads` then holds each reading the builder made of
the base build alone to every build, so no value the builder consumes escapes the replay at a target.
`tests/test_read_capture.py` refuses builder code that reaches module state or node arguments around them.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import torch.fx as fx
import torch.nn as nn

REGISTRIES = frozenset(vars(nn.Module())) - {"training"}     # torch's bookkeeping, not settings
_LOGS: dict[int, tuple] = {}            # a live view's id -> (its Reads, build, path)
_VIEW_CLASSES: dict[type, type] = {}


def kind_of(module: nn.Module) -> type:
    """``module``'s class, through a view."""
    return getattr(type(module), "_viewed", type(module))


def _view_class(kind: type) -> type:
    def __getattribute__(self, name):
        entry = _LOGS.get(id(self))
        if entry is not None and name not in REGISTRIES and name in object.__getattribute__(self, "__dict__"):
            entry[0].seen.add(("setting", entry[2], name, entry[1]))
        return object.__getattribute__(self, name)

    def __getattr__(self, name):        # a child (`get_submodule`, attribute access) as a view of its own
        value = kind.__getattr__(self, name)
        entry = _LOGS.get(id(self))
        if isinstance(value, nn.Module) and entry is not None:
            return entry[0].view(value, entry[1], f"{entry[2]}.{name}" if entry[2] else name)
        return value

    return type(kind.__name__, (kind,), {"__getattribute__": __getattribute__, "__getattr__": __getattr__,
                                         "_viewed": kind})


class _Args(tuple):
    """A node's argument tuple (or a tuple inside one) that logs its literals as read (`Reads.wrap`)."""

    def __new__(cls, items, note):
        args = super().__new__(cls, items)
        args.note = note
        return args

    def __getitem__(self, index):
        value = super().__getitem__(index)
        self.note(index if isinstance(index, int) else range(len(self))[index])
        return value

    def __iter__(self):
        self.note(range(len(self)))
        return super().__iter__()

    def __eq__(self, other):
        self.note(range(len(self)))
        return tuple(super().__iter__()) == other

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        self.note(range(len(self)))
        return hash(tuple(super().__iter__()))

    def __contains__(self, value):
        self.note(range(len(self)))
        return value in tuple(super().__iter__())


class _List(list):
    def __init__(self, items, note):
        super().__init__(items)
        self.note = note

    __getitem__, __iter__, __eq__, __ne__, __contains__ = (_Args.__getitem__, _Args.__iter__, _Args.__eq__,
                                                           _Args.__ne__, _Args.__contains__)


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

    def __iter__(self):        # overridden, so ``**kwargs`` and ``dict(kwargs)`` read through ``__getitem__``
        return super().__iter__()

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


@dataclass
class Reads:
    """The readings logged while capturing: (``"setting"``, module path, name, build) and (``"arg"``, node name, path
    into its arguments, build); ``raw`` keeps each wrapped node's own arguments to read the values back."""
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
        """Every build's nodes logging their arguments inside; the views stop logging after."""
        for build, gm in enumerate(gms):
            for node in gm.graph.nodes:
                self.wrap(node, build)
        try:
            yield self
        finally:
            for build, gm in enumerate(gms):
                for node in gm.graph.nodes:
                    node._args, node._kwargs = self.raw[build, node.name]
            for view in self.views.values():
                _LOGS.pop(id(view), None)

    def value(self, kind: str, where: str, slot, build: int, modules: list):
        """What ``build`` holds at a reading: a module setting, or an argument at ``slot`` (a path into the node's
        args and kwargs as traced)."""
        if kind == "setting":
            return vars(modules[build][where])[slot]
        value = dict(zip(("args", "kwargs"), self.raw[build, where]))
        for key in slot:
            value = value[key]
        return value
