"""Build the verified core's shared library (`tensor_engine/core.py`): `Core/Api.lean` and the modules it imports
(`formal/TensorEngine/Core`, and `Rules` for the certificate checker's replay), compiled to C by the core-only Lake
package `formal/core` (no Mathlib), with the C shim, Lean's `Init` and runtime.

Lean's releases ship their static runtime (`libleanrt.a`) with local-exec TLS, which no shared library can hold. Linux
and macOS: `runtime` builds Lean's own `leanrt_initial-exec` variant from the toolchain's source tag once (cmake, a C++
compiler, gmp and libuv headers). Windows: the linker accepts the static runtime, whose thread-locals then read and
write the first loaded DLL's TLS block (TLS index 0) and corrupt the process heap; the core links instead to the
toolchain's `libInit_shared.dll` (that variant, built), copied beside it. Both need only system DLLs (`icu.dll`:
Windows 10 1903 or later).

``python tools/build_core.py --windows <Lean Windows toolchain dir>`` cross-builds the DLL on Linux, running the
toolchain's clang.exe under Wine: the Windows path, checked off Windows. Either stamps the library with the digest of
the quadrature ops' sources, under which the generated quadrature table is read (`tensor_engine/quad_table.py`)."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORMAL = ROOT / "formal"
PACKAGE = FORMAL / "core"           # the core-only Lake package: its sources are the main tree's
QUAD_API = "TensorEngine.Core.NestApi"     # the quadrature ops, whose replies `tensor_engine/quad_table.json` holds
ROOT_MODULE = "TensorEngine.Core.Api"     # the entry point (`te_core_call`); the core is its import closure
SHIM = FORMAL / "TensorEngine" / "Core" / "shim.c"
OUT = ROOT / "tensor_engine" / "_core"
CACHE = Path(os.environ.get("TE_CORE_CACHE", Path.home() / ".cache" / "tensor-engine-core"))
MIMALLOC = "v3.4.4"     # the tag Lean's CMakeLists.txt fetches at the pinned toolchain
WINDOWS_RUNTIME = "libInit_shared.dll"      # `Init`, `Std` and the runtime, from the toolchain


def library_name(platform: str = sys.platform) -> str:
    return {"win32": "tecore.dll", "darwin": "libtecore.dylib"}.get(platform, "libtecore.so")


def _run(*args: str | Path, cwd: Path = PACKAGE) -> str:
    done = subprocess.run([str(a) for a in args], cwd=cwd, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{' '.join(map(str, args))} failed:\n{done.stdout}{done.stderr}")
    return done.stdout.strip()


def _disk(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def _imports(module: str, read: Callable[[str], str]) -> list[str]:
    source = read("formal/" + module.replace(".", "/") + ".lean")
    return re.findall(r"^import\s+(\S+)", source, re.M)


def modules(read: Callable[[str], str] = _disk) -> list[str]:
    """The core's modules, in dependency order: the import closure of `ROOT_MODULE`, which must stay inside this
    package's `TensorEngine` sources and Lean core (`Init`, `Std`): the core builds without Mathlib."""
    order, seen = [], set()

    def visit(module: str) -> None:
        if module in seen:
            return
        seen.add(module)
        for imported in _imports(module, read):
            root = imported.split(".")[0]
            if root in ("Init", "Std"):
                continue
            if root != "TensorEngine":
                raise RuntimeError(f"{module} imports {imported}, outside the core (Lean core and TensorEngine only)")
            visit(imported)
        order.append(module)
    visit(ROOT_MODULE)
    return order


def inputs(read: Callable[[str], str] = _disk) -> set[str]:
    """The repository paths the library is built from (`read` gives a path's text): its Lean modules, the C shim, the
    toolchain pin, the Lake package (`formal/core/`, a prefix) and this script."""
    return {"formal/" + module.replace(".", "/") + ".lean" for module in modules(read)} | {
        SHIM.relative_to(ROOT).as_posix(), "formal/lean-toolchain", PACKAGE.relative_to(ROOT).as_posix() + "/",
        Path(__file__).relative_to(ROOT).as_posix()}


def _check_toolchain() -> None:
    if (PACKAGE / "lean-toolchain").read_text().strip() != (FORMAL / "lean-toolchain").read_text().strip():
        raise RuntimeError("formal/core/lean-toolchain differs from formal/lean-toolchain")


def runtime() -> Path:
    """Lean's `leanrt_initial-exec` for the pinned toolchain, built once into the cache."""
    tag = (FORMAL / "lean-toolchain").read_text().strip().split(":")[1]
    src = CACHE / f"lean4-{tag}"
    built = src / "build" / "release" / "runtime" / "libleanrt_initial-exec.a"
    if built.exists():
        return built
    if not (src / "src" / "CMakeLists.txt").exists():
        shutil.rmtree(src, ignore_errors=True)
        _run("git", "clone", "-q", "--depth", "1", "--branch", tag, "https://github.com/leanprover/lean4.git", src,
             cwd=ROOT)
    mimalloc = src / "build" / "mimalloc" / "src" / "mimalloc"
    if not (mimalloc / "include" / "mimalloc.h").exists():
        shutil.rmtree(mimalloc, ignore_errors=True)
        _run("git", "clone", "-q", "--depth", "1", "--branch", MIMALLOC, "https://github.com/microsoft/mimalloc",
             mimalloc, cwd=ROOT)
    release = src / "build" / "release"
    release.mkdir(parents=True, exist_ok=True)
    _run("cmake", "../../src", "-DCMAKE_BUILD_TYPE=Release", "-DSTAGE=1", cwd=release)
    _run("make", f"-j{os.cpu_count()}", "leanrt_initial-exec", cwd=release)
    return built


def _unix_link(prefix: Path) -> list[str | Path]:
    """`Init` and the position-independent runtime statically, the C++ runtime too; gmp and libuv dynamically."""
    init, rt = prefix / "lib" / "lean" / "libInit.a", runtime()
    if sys.platform == "darwin":
        return [init, rt, "-lc++", "-lgmp", "-luv", "-lm", "-Wl,-dead_strip"]
    return ["-Wl,--start-group", init, rt, "-Wl,--end-group", "-static-libstdc++", "-static-libgcc",
            "-Wl,--as-needed", "-lgmp", "-luv", "-lpthread", "-ldl", "-lm", "-Wl,--gc-sections",
            "-Wl,--exclude-libs,ALL", "-s"]


def _windows_compiler(prefix: Path, cross: bool) -> tuple[list[str], Callable[[Path], str]]:
    """The Windows toolchain's clang (under Wine when ``cross``) and the path spelling it reads."""
    spell = (lambda p: f"Z:{p}") if cross else str
    clang = [*(["wine"] if cross else []), str(prefix / "bin" / "clang.exe"), "--target=x86_64-w64-windows-gnu",
             f"--sysroot={spell(prefix)}"]
    return clang, spell


def build(out: Path = OUT, windows: Path | None = None) -> Path:
    """The library for this platform, or with ``windows`` (a Lean Windows toolchain) the DLL, cross-built here."""
    _check_toolchain()
    names = modules()
    lake = shutil.which("lake")
    if lake is None:
        raise FileNotFoundError("no `lake` on PATH: install elan to build the verified core")
    # the C files, wherever Lake's artifact cache keeps them
    sources = [(PACKAGE / line).resolve() for line in _run(lake, "query", *(f"{m}:c" for m in names)).splitlines()]
    if len(sources) != len(names):
        raise RuntimeError(f"lake query gave {len(sources)} C files for {len(names)} modules")
    platform = "win32" if windows is not None else sys.platform
    prefix = windows or Path(_run("lean", "--print-prefix"))
    out.mkdir(parents=True, exist_ok=True)
    target = out / library_name(platform)
    with tempfile.TemporaryDirectory() as objects:
        built = []
        if platform == "win32":
            clang, spell = _windows_compiler(prefix, windows is not None)
            headers = ["-nostdinc", "-isystem", spell(prefix / "include" / "clang"), f"-I{spell(prefix / 'include')}"]
            compile_ = [*clang, *headers, "-c", "-O3", "-DNDEBUG"]
        else:
            compile_ = ["leanc", "-c", "-O3", "-DNDEBUG", "-fPIC"]
        for name, src in zip([*names, "shim"], [*sources, SHIM]):
            obj = Path(objects) / f"{name}.o"
            exported = ["-DLEAN_EXPORTING"] if src == SHIM else []      # the shim's entry points only
            paths = [src, obj] if platform != "win32" else [spell(src), spell(obj)]
            _run(*compile_, *exported, paths[0], "-o", paths[1])
            built.append(obj)
        if platform == "win32":
            shutil.copy2(prefix / "bin" / WINDOWS_RUNTIME, out)
            _run(*clang, "-shared", "-fuse-ld=lld", "-o", spell(target), *map(spell, built),
                 f"-L{spell(prefix / 'lib')}", spell(out / WINDOWS_RUNTIME), "-Wl,--gc-sections", "-s")
        else:
            _run(os.environ.get("CXX", "c++"), "-shared", "-o", target, *built, *_unix_link(prefix))
    library = hashlib.sha256(target.read_bytes()).hexdigest()
    (out / "quad_table.stamp").write_text(f"{library} {sources_digest()}\n")
    return target


def sources_digest(formal: Path = FORMAL) -> str:
    """SHA-256 of the toolchain pin and the quadrature ops' Lean sources (`QUAD_API`'s import closure; the dispatch in
    `Api.lean` and the C shim pass its reply through unchanged)."""
    seen: dict[str, str] = {}
    todo = [QUAD_API]
    while todo:
        module = todo.pop()
        if module not in seen:
            seen[module] = (formal / Path(*module.split("."))).with_suffix(".lean").read_text()
            todo += re.findall(r"^import (TensorEngine\.\S+)", seen[module], re.M)
    parts = [(formal / "lean-toolchain").read_text()] + [f"{m}\n{seen[m]}" for m in sorted(seen)]
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--windows"] and len(sys.argv) == 3:
        print(build(windows=Path(sys.argv[2]).resolve()))
    elif len(sys.argv) == 1:
        print(build())
    else:
        sys.exit("usage: python tools/build_core.py [--windows <Lean Windows toolchain dir>]")
