"""Compare two release-part pickles check by check: keys, repr, and every float field bitwise; then the reprs with the
witness rays a Diverges / Jumps reason quotes masked (`fixpoint._Cells.ray`: an exact LP's vertex since #527's part 1,
HiGHS's before: any point of the cell is a witness).
usage: python compare.py BEFORE.pkl AFTER.pkl"""
import dataclasses
import math
import pickle
import re
import sys
from collections import Counter


def floats(c):
    out = {}
    for f in dataclasses.fields(c) if dataclasses.is_dataclass(c) else ():
        v = getattr(c, f.name)
        if isinstance(v, float):
            out[f.name] = v.hex()
    return out


def verdict(c):
    for name in ("verdict", "status"):
        v = getattr(c, name, None)
        if v is not None:
            return v() if callable(v) else v
    return type(c).__name__


a, b = (pickle.load(open(p, "rb")) for p in sys.argv[1:3])
print("keys", len(a), len(b), "same keys", set(a) == set(b))
reprs = [k for k in a if k in b and repr(a[k]) != repr(b[k])]
bits = [k for k in a if k in b and floats(a[k]) != floats(b[k])]
print("checks whose repr differs:", len(reprs), "/ checks with a float field differing bitwise:", len(bits))
for k in (reprs + bits)[:10]:
    print("DIFF", k, "\n  before", repr(a[k])[:600], "\n  after ", repr(b[k])[:600])
print("verdicts before", Counter(map(str, map(verdict, a.values()))).most_common())
print("verdicts after ", Counter(map(str, map(verdict, b.values()))).most_common())
print("IDENTICAL" if set(a) == set(b) and not reprs and not bits else "DIFFERENT")
RAY = re.compile(r"(rays such as |the face through )[^=,\s]+=\d+(, [^=,\s]+=\d+)*")


def masked(c):
    return RAY.sub(lambda m: m.group(1) + "<ray>", repr(c))


rest = [k for k in reprs if masked(a[k]) != masked(b[k])]
labels = sum(len(RAY.findall(repr(b[k]))) for k in reprs)
print(f"checks differing only in quoted witness rays: {len(reprs) - len(rest)} ({labels} rays quoted in them); "
      f"differing otherwise: {len(rest)}")
for k in rest[:5]:
    print("REST", k, "\n  before", masked(a[k])[:600], "\n  after ", masked(b[k])[:600])
print("IDENTICAL BUT WITNESS RAYS" if set(a) == set(b) and not rest and not bits else "DIFFERENT BEYOND RAYS")
