"""MeetCoverage guards at the consuming claim; use the actual first-pass Lean query."""
from functools import cache
from tempfile import TemporaryDirectory
from pathlib import Path
import subprocess
from unittest.mock import patch

from tensor_engine import core
from tensor_engine.defn import meet_obligations as meets, term
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE
from tensor_engine.graph import Graph
from tensor_engine.primitives import of
from tests.plants import Plant


def _link(directory):
    from tools import build_core as build

    # Delete this fixture at the switch. No test-side implementation of the decision.
    version = (build.FORMAL / "lean-toolchain").read_text().strip().replace("/", "--").replace(":", "---")
    prefix = Path.home() / ".elan" / "toolchains" / version
    with patch.object(build, "ROOT_MODULE", "TensorEngine.Core.MeetCoverageApi"):
        ir = build.FORMAL / ".lake/build/ir"
        objects = [ir / (name.replace(".", "/") + ".c.o.export") for name in build.modules()]
    shim = build.SHIM.read_text().replace("_Core_Api", "_Core_MeetCoverageApi").replace("te_core_call", "te_meet_call")
    obj = directory / "shim.o"
    subprocess.run(["cc", "-DLEAN_EXPORTING", "-I", prefix / "include", "-fPIC", "-xc", "-c", "-", "-o", obj],
                   input=shim, text=True, check=True)
    lib = directory / "meet.so"
    subprocess.run(["c++", "-shared", "-o", lib, obj, *objects, *build._unix_link(prefix)], check=True)
    with patch.object(core, "LIBRARY", lib):
        native = core._load()

    def ask(text: str) -> str:
        with patch.object(core, "_LIB", native):
            return core.ask(text)
    return ask


@cache
def native():
    with TemporaryDirectory() as d:
        return _link(Path(d))


def row(same=True, ask=None, counted=True):
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    z = g.input("z", d, encoding="dense")
    op = g.add(x, z, "renamed").producer
    f = term.feature(d)
    axis = term.position(ONE if counted else None)
    labels = (term.B, axis, f)
    weights = term.softmax(term.Input(labels, 1), axis if same else f)
    out = term.red("sum", (axis,), term.co("mul", weights, term.Input(labels, 0)))
    with patch.object(of(op), "defn", return_value=term.Defn(out)):
        return meets.read(op, ask or native())


PLANTS = {
    "tensor_engine.defn.meet_obligations:_decode": Plant(
        lambda: row(ask=lambda text: "bad reply"), lambda: row(), raises=core.CoreError, core=True),
    "tensor_engine.defn.meet_obligations:Coverage.row_count": Plant(
        lambda: row(counted=False).row_count(-1), lambda: row().row_count(-1), raises=DerivationError, core=True),
    "tensor_engine.defn.meet_obligations:Coverage.require": Plant(
        lambda: row(ask=lambda text: "?").require(), lambda: row().require(), raises=DerivationError, core=True),
    "tensor_engine.defn.meet_obligations:Coverage.require_row": Plant(
        lambda: row(False).require_row(-1), lambda: row().require_row(-1), raises=DerivationError, core=True),
}
