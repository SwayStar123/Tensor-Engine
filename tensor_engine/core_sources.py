"""Digests of the verified core's Lean sources: what a built library is of (`tools/build_core.py` compiles `digest()`
into it, `tensor_engine/core.py` loads only a library of the checkout's). Imports nothing of the package: the build
loads this file by path."""
import hashlib
import re
from pathlib import Path

FORMAL = Path(__file__).resolve().parent.parent / "formal"
ENTRY = "TensorEngine.Core.Api"     # `te_core_call`; the core is its import closure
SHIM = FORMAL / "TensorEngine" / "Core" / "shim.c"


def sources(module: str, formal: Path = FORMAL) -> dict[str, str]:
    """``module``'s import closure of Lean sources: each module's text by name."""
    seen: dict[str, str] = {}
    todo = [module]
    while todo:
        name = todo.pop()
        if name not in seen:
            seen[name] = (formal / Path(*name.split("."))).with_suffix(".lean").read_text(encoding="utf-8")
            todo += re.findall(r"^import\s+(TensorEngine\.\S+)", seen[name], re.M)
    return seen


def closure(module: str, formal: Path = FORMAL, *extra: Path) -> str:
    """SHA-256 of the toolchain pin, ``module``'s import closure of Lean sources and the ``extra`` files."""
    seen = sources(module, formal)
    parts = [(formal / "lean-toolchain").read_text(encoding="utf-8")] + [f"{m}\n{seen[m]}" for m in sorted(seen)]
    return hashlib.sha256("\0".join(parts + [path.read_text(encoding="utf-8") for path in extra]).encode()).hexdigest()


def digest() -> str:
    """The digest of the checkout's core sources (`ENTRY`'s closure and the C shim); empty without them (an installed
    package: its library is the one it was built with)."""
    return closure(ENTRY, FORMAL, SHIM) if (FORMAL / "lean-toolchain").exists() else ""
