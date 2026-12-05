"""Build the verified core's shared library (`tensor_engine/core.py`): the Lean modules of `formal/TensorEngine/Core`
compiled to C by Lake, then with the C shim, Lean's `Init` and a position-independent Lean runtime into one library.

Lean's releases ship their runtime (`libleanrt.a`) with local-exec TLS, which no shared library can hold; `runtime`
builds Lean's own `leanrt_initial-exec` variant from the toolchain's source tag (Linux, macOS: cmake, a C++ compiler,
gmp and libuv headers). Windows is not supported yet."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORMAL = ROOT / "formal"
# the core's modules and their local imports, in dependency order
MODULES = ["TensorEngine.Rules.Exp", "TensorEngine.Core.Scale", "TensorEngine.Core.Api"]
SHIM = FORMAL / "TensorEngine" / "Core" / "shim.c"
OUT = ROOT / "tensor_engine" / "_core"
CACHE = Path(os.environ.get("TE_CORE_CACHE", Path.home() / ".cache" / "tensor-engine-core"))
MIMALLOC = "v3.4.4"     # the tag Lean's CMakeLists.txt fetches at the pinned toolchain


def library_name() -> str:
    return {"win32": "tecore.dll", "darwin": "libtecore.dylib"}.get(sys.platform, "libtecore.so")


def _run(*args: str | Path, cwd: Path = FORMAL) -> str:
    done = subprocess.run([str(a) for a in args], cwd=cwd, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{' '.join(map(str, args))} failed:\n{done.stdout}{done.stderr}")
    return done.stdout.strip()


def runtime() -> Path:
    """Lean's `leanrt_initial-exec` for the pinned toolchain, built once into the cache."""
    tag = (FORMAL / "lean-toolchain").read_text().strip().split(":")[1]
    src = CACHE / f"lean4-{tag}"
    built = src / "build" / "release" / "runtime" / "libleanrt_initial-exec.a"
    if built.exists():
        return built
    if not src.exists():
        _run("git", "clone", "-q", "--depth", "1", "--branch", tag, "https://github.com/leanprover/lean4.git", src,
             cwd=ROOT)
    mimalloc = src / "build" / "mimalloc" / "src" / "mimalloc"
    if not mimalloc.exists():
        _run("git", "clone", "-q", "--depth", "1", "--branch", MIMALLOC, "https://github.com/microsoft/mimalloc",
             mimalloc, cwd=ROOT)
    release = src / "build" / "release"
    release.mkdir(parents=True, exist_ok=True)
    _run("cmake", "../../src", "-DCMAKE_BUILD_TYPE=Release", "-DSTAGE=1", cwd=release)
    _run("make", f"-j{os.cpu_count()}", "leanrt_initial-exec", cwd=release)
    return built


def _link_flags(prefix: Path, rt: Path) -> list[str]:
    """`Init` and the runtime statically, the C++ runtime too; gmp and libuv dynamically."""
    init = prefix / "lib" / "lean" / "libInit.a"
    if sys.platform == "darwin":
        return [init, rt, "-lc++", "-lgmp", "-luv", "-lm", "-Wl,-dead_strip"]
    return ["-Wl,--start-group", init, rt, "-Wl,--end-group", "-static-libstdc++", "-static-libgcc",
            "-Wl,--as-needed", "-lgmp", "-luv", "-lpthread", "-ldl", "-lm", "-Wl,--gc-sections",
            "-Wl,--exclude-libs,ALL", "-s"]


def build(out: Path = OUT) -> Path:
    if sys.platform == "win32":
        raise NotImplementedError("the verified core does not build on Windows yet")
    lake = shutil.which("lake")
    if lake is None:
        raise FileNotFoundError("no `lake` on PATH: install elan to build the verified core")
    # the C files, wherever Lake's artifact cache keeps them
    sources = [Path(line) for line in _run(lake, "query", *(f"{m}:c" for m in MODULES)).splitlines()]
    prefix = Path(_run("lean", "--print-prefix"))
    rt = runtime()
    out.mkdir(parents=True, exist_ok=True)
    target = out / library_name()
    with tempfile.TemporaryDirectory() as objects:
        built = []
        for name, src in zip([*MODULES, "shim"], [*sources, SHIM]):
            obj = Path(objects) / f"{name}.o"
            exported = ["-DLEAN_EXPORTING"] if src == SHIM else []      # the shim's entry points only
            _run("leanc", "-c", "-O3", "-DNDEBUG", *exported, "-fPIC", src, "-o", obj)
            built.append(obj)
        _run(os.environ.get("CXX", "c++"), "-shared", "-o", target, *built, *_link_flags(prefix, rt))
    return target


if __name__ == "__main__":
    print(build())
