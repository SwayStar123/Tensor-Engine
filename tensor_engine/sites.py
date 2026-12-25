"""Where in the user's code a traced call was made: the innermost frame of its recorded stack trace outside torch and
the engine's tracer."""
from __future__ import annotations

import os
import re

import torch
from torch import fx

_HERE = os.path.dirname(__file__)
# frames of no user call site: torch's own, the tracer's (its proxies'), the observer's and this module's
SKIPPED = (os.path.dirname(torch.__file__) + os.sep,
           *(os.path.join(_HERE, name) for name in ("frontend.py", "fx_rewrites.py", "observed.py", "sites.py")))
_FRAME = re.compile(r'File "(.+)", line (\d+), in (\S+)')


def traced(node: fx.Node) -> tuple[str, int, str] | None:
    """The (file, line, function) of the innermost user frame making ``node``'s call (None: no stack recorded)."""
    frames = [(path, int(line), function) for path, line, function in _FRAME.findall(node.meta.get("stack_trace") or "")
              if not path.startswith(SKIPPED)]
    return frames[-1] if frames else None


def text(site: tuple[str, int, str]) -> str:
    """``file:line (function)``, the file relative to the working directory where it lies inside it, else absolute
    (outside it, or on another drive), with ``/`` separators."""
    path, line, function = site
    try:
        relative = os.path.relpath(path)
    except ValueError:      # Windows: no relative path between drives
        relative = os.pardir
    return f"{(path if relative.startswith(os.pardir) else relative).replace(os.sep, '/')}:{line} ({function})"
