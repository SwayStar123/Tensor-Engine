"""GainSites at the read boundary; use the actual first-pass Lean query."""
from functools import cache
from tempfile import TemporaryDirectory
from pathlib import Path
import subprocess
from unittest.mock import patch

from tensor_engine import core
from tensor_engine.defn import gain_sites as gains
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE
from tensor_engine.graph import Graph
from tensor_engine.primitives.base import UndeclaredSums
from tests.plants import Plant


def _link(directory):
    from tools import build_core as build

    # Delete this fixture at the switch. No test-side implementation of the decision.
    version = (build.FORMAL / "lean-toolchain").read_text().strip().replace("/", "--").replace(":", "---")
    prefix = Path.home() / ".elan" / "toolchains" / version
    with patch.object(build, "ROOT_MODULE", "TensorEngine.Core.GainSitesApi"):
        ir = build.FORMAL / ".lake/build/ir"
        objects = [ir / (name.replace(".", "/") + ".c.o.export") for name in build.modules()]
    shim = build.SHIM.read_text().replace("_Core_Api", "_Core_GainSitesApi").replace("te_core_call", "te_gain_call")
    obj = directory / "shim.o"
    subprocess.run(["cc", "-DLEAN_EXPORTING", "-I", prefix / "include", "-fPIC", "-xc", "-c", "-", "-o", obj],
                   input=shim, text=True, check=True)
    lib = directory / "gain.so"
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


def matrix():
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    return g.linear(x, g.dim("y"), "W").producer


def pair():
    g = Graph()
    x = g.input("x", g.dim("d"), encoding="dense")
    return g.add(x, x, "twice").producer


UNIT = gains.Lead(0, 1)


def required(op):
    return gains.require_own(op, (UNIT,) * len(op.inputs), UNIT, native())


def uniform(op, d, site):
    from tensor_engine.assumptions import Stated
    return gains.Gram(ONE, ONE, (Stated("fixed", "Fixed box, active summands orthogonal."),))


def summed(witness, ask=None):
    return gains.sum_rule(matrix(), None, ask or native(), witness)


def offline():
    op = matrix()
    with patch.object(core, "_LIB", None):
        return gains.sites(op, native())


PLANTS = {
    "tensor_engine.defn.gain_sites:sites": (
        Plant(offline, lambda: gains.sites(matrix(), native()), raises=UndeclaredSums, core=True),
        Plant(lambda: gains.sites(matrix(), lambda _: "?"), lambda: gains.sites(matrix(), native()),
              raises=UndeclaredSums, core=True)),
    "tensor_engine.defn.gain_sites:_decode": tuple(
        Plant(lambda data=data: gains.sites(matrix(), lambda _: data), lambda: gains.sites(matrix(), native()),
              raises=core.CoreError, core=True) for data in ("bad", "-/d0:")),
    "tensor_engine.defn.gain_sites:own": Plant(
        lambda: gains.own(pair(), (UNIT, UNIT), UNIT, lambda _: "bad"), lambda: required(pair()),
        raises=core.CoreError, core=True),
    "tensor_engine.defn.gain_sites:require_own": Plant(
        lambda: required(matrix()), lambda: required(pair()), raises=DerivationError, core=True),
    "tensor_engine.defn.gain_sites:sum_rule": Plant(
        lambda: summed(lambda *_: None), lambda: summed(uniform), raises=UndeclaredSums, core=True),
    "tensor_engine.defn.gain_sites:_gain": tuple(
        Plant(lambda reply=reply: summed(uniform, lambda text: reply if text.startswith("gain.sites gain ") else native()(text)),
              lambda: summed(uniform), raises=exc, core=True)
        for reply, exc in (("bad", core.CoreError), ("?", UndeclaredSums))),
}


def mixed():
    g = Graph()
    d = g.dim("d", width=1)
    w = g.input("w", d, encoding="dense")
    x = g.input("x", (d, g.dim("u")), encoding="dense")
    return g.mix(w, x, d, "weighted").producer


PLANTS["tensor_engine.defn.gain_sites:copy_response"] = Plant(
    lambda: gains.copy_response(mixed(), 1, lambda _: "bad"), lambda: gains.copy_response(mixed(), 1, native()),
    raises=core.CoreError, core=True)


def selected(evidence=gains.Members(True, ((1,),)), ask=None, offline=False):
    op = matrix()
    reader = ask or native()
    with patch.object(core, "_LIB", None if offline else core._LIB):
        return gains.selected_count(op, reader, lambda _: evidence)


PLANTS["tensor_engine.defn.gain_sites:selected_count"] = tuple(
    Plant(fault, selected, raises=exc, core=True) for fault, exc in (
        (lambda: selected(offline=True), UndeclaredSums),
        (lambda: selected(None), UndeclaredSums),
        (lambda: selected(gains.Members(True, ((2, 2),))), UndeclaredSums),
        (lambda: selected(ask=lambda _: "bad"), core.CoreError)))


def recurrence():
    from tensor_engine.primitives.delta_rule import conformance_graph
    return next(op for op in conformance_graph().ops if op.kind == "delta_rule")


PLANTS["tensor_engine.defn.gain_sites:loop"] = Plant(
    lambda: gains.loop(recurrence(), lambda _: "bad"), lambda: gains.loop(recurrence(), native()),
    raises=core.CoreError, core=True)
