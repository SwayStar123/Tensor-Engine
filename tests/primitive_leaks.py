"""Attributes a test leaves on the registered primitive instances (a plain ``instance.method = ...`` leaves a bound
method behind, where `mutants.planted` refuses to plant; pytest >= 9.2's monkeypatch undo does not)."""
from tensor_engine.primitives import PRIMITIVES

_ABSENT = object()


def snapshot():
    return {kind: dict(vars(primitive)) for kind, primitive in PRIMITIVES.items()}


def restored(before):
    """The ``kind.attribute`` names changed since ``before``; every instance is reset to ``before``."""
    leaked = []
    for kind, primitive in PRIMITIVES.items():
        now = vars(primitive)
        leaked += [f"{kind}.{name}" for name in now.keys() | before[kind].keys()
                   if now.get(name, _ABSENT) is not before[kind].get(name, _ABSENT)]
        now.clear()
        now.update(before[kind])
    return sorted(leaked)
