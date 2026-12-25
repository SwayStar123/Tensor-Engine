"""F200-D02 harness: trace -> derive -> table through the public library path; compare equivalent spellings."""
import sys, time, traceback, warnings
import torch
from torch import nn
from tensor_engine import ADAM, SGD, CROSS_ENTROPY, MSE, derive_for, parameterize, trace, format_table, FrontendError, DerivationError

IMG = lambda res=8, ch=3, b=4: (lambda m: (torch.randn(b, ch, res, res),))

def run(build, example=None, widths=(8, 16), layouts=None, optimizer=ADAM, objective=CROSS_ENTROPY, **kw):
    """(status, rules-or-reason, traced, derivation)."""
    example = example or IMG()
    layouts = layouts or {"x": "BCHW"}
    t0 = time.time()
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            traced = trace(build, example, widths, layouts, objective=objective, **kw)
            d = derive_for(traced.graph, optimizer)
            rules = parameterize(d, optimizer)
        warns = sorted({str(x.message)[:120] for x in w})
        return "answered", rules, traced, d, warns, time.time() - t0
    except Exception as e:  # refusals and crashes are both reported
        return f"{type(e).__name__}", str(e)[:400], None, None, [], time.time() - t0

FIELDS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2", "refused")

def row(rule):
    return {f: str(getattr(rule, f)) for f in FIELDS}

def table(rules):
    return {name: row(r) for name, r in rules.items()}

def diff(a, b, rename=lambda n: n):
    """Rows of table a whose renamed twin in b differs."""
    ta, tb = table(a), table(b)
    out = []
    for n, ra in ta.items():
        rb = tb.get(rename(n))
        if rb is None:
            out.append((n, "missing in b", ""))
            continue
        for k in ra:
            if ra[k] != rb.get(k):
                out.append((n, k, f"{ra[k]} != {rb.get(k)}"))
    for n in tb:
        if n not in {rename(m) for m in ta}:
            out.append((n, "missing in a", ""))
    return out

def report(label, res):
    status, rules, traced, d, warns, dt = res
    print(f"=== {label}: {status} ({dt:.1f}s)")
    if status != "answered":
        print("   ", rules)
        return
    for x in warns:
        print("    warn:", x)
    print(format_table(rules))


def compare(label, a, b, rename=lambda n: n):
    """Two spellings of one function: both answered -> their tables must agree."""
    print(f"### {label}: {a[0]} vs {b[0]}")
    if a[0] != "answered" or b[0] != "answered":
        for r in (a, b):
            if r[0] != "answered":
                print("    refused:", r[1][:300])
        return
    ds = diff(a[1], b[1], rename)
    print("    SAME" if not ds else "    DIFF")
    for x in ds:
        print("     ", x)
