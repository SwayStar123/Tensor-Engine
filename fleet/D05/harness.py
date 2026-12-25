"""Shared harness: derive a table per pooling spelling and compare."""
import sys
import warnings
import traceback
import torch
from torch import nn
from tensor_engine import ADAM, SGD, MSE, derive_for, format_table, format_stated, parameterize, trace

N, B, FIN = 6, 16, 5


def table(build, example, layouts, widths=(8, 16), opt=ADAM, objective=MSE, stated=False, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            traced = trace(build, example, widths, layouts, objective=objective, **kw)
            d = derive_for(traced.graph, opt)
            out = format_table(parameterize(d, opt))
            if stated:
                out += "\n--stated--\n" + format_stated(d.stated)
        except Exception as exc:
            out = f"REFUSED {type(exc).__name__}: {str(exc)[:400]}"
    core = [str(w.message)[:120] for w in caught if "ore" in type(w.message).__name__]
    return out + ("\nWARN " + "; ".join(sorted(set(core))) if core else "")


def compare(cases, **kw):
    """cases: name -> (build, example, layouts). Prints each distinct table once with the spellings giving it."""
    groups = {}
    for name, (build, example, layouts) in cases.items():
        groups.setdefault(table(build, example, layouts, **kw), []).append(name)
    for out, names in groups.items():
        print("=" * 100)
        print("SPELLINGS:", names)
        print(out)
    print(f"\n{len(groups)} distinct outcomes over {len(cases)} spellings")
    return groups
