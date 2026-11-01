"""The engine tree a results directory is pinned to (`pin.json`, written by `stage init`)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from experiments import hdit_transfer as ht


def current() -> dict:
    """This checkout's HEAD commit and the on-disk hash of its `tensor_engine/` files."""
    done = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True)
    return {"commit": done.stdout.strip(), "tree": ht.tree_hash()}


def check(out) -> str:
    """The pinned tree hash, if this checkout's files hash to it."""
    pinned = json.loads((Path(out) / "pin.json").read_text())["tree"]
    if ht.tree_hash() != pinned:
        raise RuntimeError(f"this checkout's tensor_engine/ is not the pinned tree {pinned}")
    return pinned
