"""First-pass native dispatch. Remove the isolated link when Queries dispatches capture.law."""
from functools import cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tensor_engine import core
from tensor_engine.capture import Law
from tensor_engine.defn.capture_proof import Value, read
from tensor_engine.errors import DerivationError
from tensor_engine.graph import Graph
from tests.plants import Plant


@cache
def native():
    from tools import build_core as build

    version = (build.FORMAL / "lean-toolchain").read_text().strip().replace("/", "--").replace(":", "---")
    prefix = Path.home() / ".elan" / "toolchains" / version
    with patch.object(build, "ROOT_MODULE", "TensorEngine.Core.CaptureLaw"):
        ir = build.FORMAL / ".lake/build/ir"
        objects = [ir / (name.replace(".", "/") + ".c.o.export") for name in build.modules()]
    shim = build.SHIM.read_text().replace("_Core_Api", "_Core_CaptureLaw").replace("te_core_call", "te_capture_call")
    with TemporaryDirectory() as directory:
        obj = Path(directory) / "shim.o"
        subprocess.run(["cc", "-DLEAN_EXPORTING", "-I", prefix / "include", "-fPIC", "-xc", "-c", "-", "-o", obj],
                       input=shim, text=True, check=True)
        lib = Path(directory) / "capture.so"
        subprocess.run(["c++", "-shared", "-o", lib, obj, *objects, *build._unix_link(prefix)], check=True)
        with patch.object(core, "LIBRARY", lib):
            api = core._load()

    def ask(text: str) -> str:
        with patch.object(core, "_LIB", api):
            return core.ask(text)
    return ask


def certificate(second=Law.DIFFUSE, ask=None):
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    y = g.input("y", d, encoding="dense")
    op = g.add(x, y, "sum").producer
    return read(op, (Value(Law.DIFFUSE), Value(second)), ask=ask or native()).require()


PLANTS = {
    "tensor_engine.defn.capture_proof:_decode": Plant(
        lambda: certificate(ask=lambda _: "mean|1|"), certificate, raises=core.CoreError, core=True),
    "tensor_engine.defn.capture_proof:Value.require": Plant(
        lambda: certificate(Law.MEAN), certificate, raises=DerivationError, core=True),
}
