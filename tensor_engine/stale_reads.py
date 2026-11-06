"""The eager forward's in-place writes: a tensor read after another alias of its storage was written carries a value no
traced graph edge does, so it is refused, whatever op made the alias (`fx_ops.overwritten` reads the traced graph's
own writes through the aliases it names)."""
from __future__ import annotations

import copy
import itertools
import os
import traceback

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from torch.utils.weak import WeakIdKeyDictionary

from .errors import FrontendError

_LIBRARIES = (os.path.dirname(torch.__file__), os.path.dirname(os.path.abspath(__file__)))


def _storage(t):
    """The key of the storage tensor ``t`` reads (None: not a tensor, or no entries to read)."""
    if not isinstance(t, torch.Tensor) or t.layout != torch.strided or t.is_meta:
        return None
    storage = t.untyped_storage()
    return (t.device, storage.data_ptr()) if storage.nbytes() else None


def _site() -> str:
    """The innermost source line outside torch and the engine: the model's own code."""
    frame = next((f for f in reversed(traceback.extract_stack()) if not f.filename.startswith(_LIBRARIES)), None)
    return "" if frame is None else f" ({frame.filename}:{frame.lineno}: {frame.line})"


def _written(func, args, kwargs) -> list:
    """The tensors ``func`` writes in place (schema arguments marked ``a!``: ``self`` of ``add_``, ``out=``)."""
    out = []
    for i, argument in enumerate(func._schema.arguments):
        if argument.alias_info is not None and argument.alias_info.is_write:
            value = args[i] if i < len(args) else kwargs.get(argument.name)
            out += [t for t in tree_leaves(value) if isinstance(t, torch.Tensor)]
    return out


class _Writes(TorchDispatchMode):
    """Per storage, how many in-place writes it has had and the last one; per tensor, the count it was current at (its
    creation, or its own write). Reading a tensor behind its storage's count is refused."""

    def __init__(self):
        super().__init__()
        self.writes, self.last, self.current = {}, {}, WeakIdKeyDictionary()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        for t in tree_leaves((args, kwargs)):
            key = _storage(t)
            if key is not None and self.current.setdefault(t, self.writes.get(key, 0)) != self.writes.get(key, 0):
                raise FrontendError(
                    f"{func}{_site()} reads a tensor whose storage {self.last[key]} wrote in place through another "
                    "alias after the tensor was made (a view's base, or a view, `.data` or `.detach()` of it); the "
                    "traced graph's edges carry no in-place write, so write it out of place (torch.where, "
                    "masked_fill, cat)")
        out = func(*args, **kwargs)
        written = _written(func, args, kwargs)
        for t in written:
            key = _storage(t)
            if key is not None:
                self.writes[key] = self.writes.get(key, 0) + 1
                self.last[key] = f"{func}{_site()}"
        for t in (*tree_leaves(out), *written):
            key = _storage(t)
            if key is not None:
                self.current[t] = self.writes.get(key, 0)
        return out


def refuse_stale_reads(model: torch.nn.Module, inputs: tuple) -> None:
    """Runs ``model`` eagerly on a copy of ``inputs`` under `_Writes`, its parameters and buffers restored after; the
    caller keeps the RNG states."""
    saved = [(t, t.detach().clone()) for t in itertools.chain(model.parameters(), model.buffers())]
    try:
        with torch.no_grad(), _Writes():
            model(*copy.deepcopy(inputs))
    except FrontendError:
        raise
    except RuntimeError as exc:
        raise FrontendError(f"the module's eager forward failed: {exc}") from exc
    finally:
        for t, value in saved:
            t.data.copy_(value)     # .data: no version bump
