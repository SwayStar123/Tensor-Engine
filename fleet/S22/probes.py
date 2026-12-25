"""Codec, cache and replay probes of tensor_engine/core.py (needs the compiled core). Prints one block per probe."""
import functools
import os
import sys
import tempfile
import traceback
from fractions import Fraction
from pathlib import Path

from tensor_engine import ADAM, core, derive_for
from tensor_engine.calculus import descriptor_cap
from tensor_engine.exponents import Mono, mono_max, mono_min
from tensor_engine.model_zoo import models as M


def probe(title):
    def run(f):
        print(f"\n== {title}")
        try:
            f()
        except Exception:
            print("RAISED:", traceback.format_exc().strip().splitlines()[-1][:300])
    return run


assert core.available()
NAMES = ["width", ":free x%", "ä", "a\tb", "a\nb", "a,b", "a:b", "%41", "0x10", "_", "-", "1", "\u2028", "a%", "é" * 40]


@probe("P1 axis-name codec round trip (_name/_unname, scale ops)")
def _():
    for n in NAMES:
        assert core._unname(core._name(n)) == n, n
        x, y = Mono.of(**{n: Fraction(-7, 3)}), Mono.of(**{n: 2, "depth": Fraction(1, 2**70)})
        got = core.scale_max(x, y)
        assert got.le(x.max(y)) and x.max(y).le(got), (n, got)
        assert core.scale_add(x, y) == x + y, n
        assert core.le(x, y) == x.le(y), n
    print("ok", len(NAMES), "names")


@probe("P2 malformed %-escape decoding")
def _():
    for bad in ("%", "%4", "%ZZ", "a%FF"):
        try:
            print(repr(bad), "->", repr(core._unname(bad)))
        except Exception as e:
            print(repr(bad), "raises", type(e).__name__)


@probe("P3 rank-cap descriptor: axis names written raw (rulecheck_fields._powers)")
def _():
    for n in ("width", "a b", "a,b", "a:b", ":free x%", "x:1,y"):
        cap = Mono.of(**{n: 2})
        text = f"spectral {descriptor_cap(cap)}"
        try:
            back = core.update_rank(text)
            print(repr(n), repr(text), "->", repr(back), "ROUND-TRIP" if back == cap else "MISMATCH")
        except Exception as e:
            print(repr(n), repr(text), "raises", type(e).__name__, str(e)[:120])
        try:
            print("   structure:", core.structure(text))
        except Exception as e:
            print("   structure raises", type(e).__name__, str(e)[:120])


@probe("P4 clear_cache coverage: lru caches of core.py it leaves")
def _():
    src = Path(core.__file__).read_text()
    cleared = src.split("def clear_cache")[1].split("\n\n\n")[0]
    for name, f in vars(core).items():
        inner = getattr(f, "__wrapped__", None)
        for cand, label in ((f, name), (inner, name + ".__wrapped__")):
            if hasattr(cand, "cache_clear") and getattr(cand, "__module__", "") == core.__name__:
                if f"{name}." not in cleared and f"{name}.__wrapped__" not in cleared:
                    print("not cleared:", label, cand.cache_info())
                break


@probe("P5 TE_CORE_LOG replay of a real derivation's log")
def _():
    log = Path(tempfile.mkdtemp()) / "core.log"
    core.clear_cache()
    os.environ["TE_CORE_LOG"] = str(log)
    try:
        derive_for(M.mlp(2), ADAM)
        core.proved.cache_clear()
        core.proved()
    finally:
        del os.environ["TE_CORE_LOG"]
    lines = log.read_text(encoding="utf-8").splitlines()
    ops = sorted({line.split()[0] for line in lines if line.split()})
    print(len(lines), "log lines; first tokens:", ops[:60])
    print("lines without exactly one tab:", sum(line.count("\t") != 1 for line in lines))
    try:
        print("replay differences:", core.replay(log))
    except Exception as e:
        print("replay raises", type(e).__name__, str(e)[:200])


@probe("P6 replay on single ops outside its prefix list")
def _():
    for call, label in ((lambda: core.half_line_moments.__wrapped__("pow relu 2"), "moment"),
                        (lambda: core.box_corner(True, Mono.of(width=1), None), "box.corner"),
                        (lambda: core.step_leaf("floor"), "step.leaf"),
                        (lambda: core.structure.__wrapped__("spectral _") , "structure")):
        log = Path(tempfile.mkdtemp()) / "core.log"
        core.clear_cache()
        core.half_line_moments.__wrapped__.cache_clear()
        os.environ["TE_CORE_LOG"] = str(log)
        try:
            call()
        except Exception as e:
            print(label, "call raises", type(e).__name__, str(e)[:100])
        finally:
            del os.environ["TE_CORE_LOG"]
        try:
            print(label, "replay differences:", core.replay(log))
        except Exception as e:
            print(label, "replay raises", type(e).__name__, str(e)[:160])


@probe("P7 big / odd rationals through the scale codec")
def _():
    for q in (Fraction(10**40 + 1, 3**50), Fraction(-1, 2**200), Fraction(True), Fraction(0)):
        x = Mono.of(width=q) if q else Mono()
        y = Mono.of(depth=1)
        assert core.scale_add(x, y) == x + y, q
        assert core.sign_of_product([(Fraction(3, 2), q)]) == (q > 0) - (q < 0), q
    print("ok")


@probe("P8 cached-message keys: equal keys, different text (_filter_report)")
def _():
    a = core.filter_report((Mono(), Mono()), (0.5, 1), None)
    b = core.filter_report((Mono(), Mono()), (0.5, True), None)
    print(repr(a), "|", repr(b))


@probe("P9 scale reply cache under a changed monomial cap (normal form read at each call)")
def _():
    from tensor_engine import exponents
    x, y = mono_max([Mono.of(width=1), Mono.of(depth=1)]), mono_min([Mono.of(width=2), Mono.of(depth=3)])
    first = core.scale_add(x, y)
    print("add:", first, "cache", core._reply.cache_info())
