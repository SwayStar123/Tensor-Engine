"""Build the verified core's shared library (`tensor_engine/core.py`): the Lean modules of `formal/TensorEngine/Core`
compiled to C by Lake, then with the C shim and Lean's static runtime into one self-contained library."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORMAL = ROOT / "formal"
# the core's modules and their local imports, in dependency order
MODULES = ["TensorEngine.Rules.Exp", "TensorEngine.Core.Scale", "TensorEngine.Core.Api"]
SHIM = FORMAL / "TensorEngine" / "Core" / "shim.c"
OUT = ROOT / "tensor_engine" / "_core"


def library_name() -> str:
    return {"win32": "tecore.dll", "darwin": "libtecore.dylib"}.get(sys.platform, "libtecore.so")


def _run(*args: str | Path, cwd: Path = FORMAL) -> str:
    done = subprocess.run([str(a) for a in args], cwd=cwd, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{' '.join(map(str, args))} failed:\n{done.stdout}{done.stderr}")
    return done.stdout.strip()


def _link_flags(prefix: Path) -> list[str]:
    """Lean's runtime statically (Init, leanrt, libc++), the system libraries it calls dynamically."""
    lib = prefix / "lib" / "lean"
    if sys.platform == "darwin":
        return [f"-L{lib}", "-lInit", "-lleanrt", "-lc++", "-lgmp", "-luv", "-lm", "-Wl,-dead_strip"]
    if sys.platform == "win32":
        return [f"-L{lib}", "-Wl,--start-group", "-lInit", "-lleanrt", "-Wl,--end-group", "-lgmp", "-luv", "-lws2_32",
                "-liphlpapi", "-luserenv", "-lpsapi", "-ldbghelp", "-Wl,--gc-sections"]
    return [f"-L{lib}", "-Wl,--start-group", "-lInit", "-lleanrt", "-Wl,--end-group", "-Wl,-Bstatic", "-lc++",
            "-lc++abi", "-Wl,-Bdynamic", "-Wl,--as-needed", "-lgmp", "-luv", "-lpthread", "-ldl", "-lrt",
            "-Wl,--no-as-needed", "-lm", "-Wl,--gc-sections", "-Wl,--exclude-libs,ALL"]


def build(out: Path = OUT) -> Path:
    lake = shutil.which("lake")
    if lake is None:
        raise FileNotFoundError("no `lake` on PATH: install elan to build the verified core")
    _run(lake, "build", *(f"{m}:c" for m in MODULES))
    prefix = Path(_run("lean", "--print-prefix"))
    objects = out / "obj"
    objects.mkdir(parents=True, exist_ok=True)
    sources = [FORMAL / ".lake" / "build" / "ir" / (m.replace(".", "/") + ".c") for m in MODULES] + [SHIM]
    built = []
    for src in sources:
        obj = objects / (src.stem if src == SHIM else src.relative_to(FORMAL / ".lake" / "build" / "ir")
                         .with_suffix("").as_posix().replace("/", "_"))
        obj = obj.with_suffix(".o")
        _run("leanc", "-c", "-O3", "-DNDEBUG", "-fPIC", "-fvisibility=hidden", src, "-o", obj)
        built.append(obj)
    target = out / library_name()
    _run("leanc", "-shared", "-o", target, *built, *_link_flags(prefix))
    shutil.rmtree(objects)
    return target


if __name__ == "__main__":
    print(build())
