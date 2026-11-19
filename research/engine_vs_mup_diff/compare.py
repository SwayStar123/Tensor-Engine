"""Engine rules (derive.py's JSON) against the reference rule sets, as octave gaps (engine minus reference) at the
transfer width 256 -> 2048, depth 4 -> 16, tokens 1x -> 4x, batch fixed. Pure arithmetic on exponents.

    python research/engine_vs_mup_diff/compare.py DIR

References, per parameter class (shape and stream contact, as a practitioner reads them), multiplier-free gauge with
CompleteP's L^-1 branch multiplier folded into the branch-output matrix (init, lr x L^-1; eps / L^-1; decay keeps lr*wd):
  R1  the release mu_P arm (experiments/release/arms.py): TP5 Table 3 Adam rows by shape class, width only.
  R2  R1's width rules + CompleteP alpha = 1 depth + Complete(d)P's width eps (docs/papers/completep.md,
      complete_d_p.md; tests/references.py `_completep`, `COMPLETE_D_P_EPS`).
  R3  R2 + Complete(d)P's batch / token factors on every group (`COMPLETE_D_P_SCHEDULE`).
"""
import json
import math
import re
import sys
from fractions import Fraction as Fr

AXES = ("width", "depth", "batch", "tokens", "experts", "granularity")
RATIO = {"width": 8, "depth": 4, "batch": 1, "tokens": 4, "experts": 1, "granularity": 1}
SYMBOL = dict(zip(AXES, "nLBDEg"))
COEF = ("init", "lr", "eps", "wd", "b1", "b2")


def vec(cell):
    return cell if cell is None or isinstance(cell, str) else {a: Fr(cell.get(a, "0")) for a in AXES}


def mono(**kw):
    return {a: Fr(kw.get(a, 0)) for a in AXES}


def add(*ms):
    return {a: sum(m[a] for m in ms) for a in AXES}


def sub(a, b):
    return {k: a[k] - b[k] for k in AXES}


def octaves(e):
    return {a: float(e[a]) * math.log2(RATIO[a]) for a in AXES if e[a] != 0 and RATIO[a] != 1}


def fmt(e):
    if e is None or isinstance(e, str):
        return "frozen" if e is None else "UNDET"
    return " ".join(SYMBOL[a] + ("" if e[a] == 1 else f"^{e[a]}") for a in AXES if e[a] != 0) or "1"


Z, n, L = mono(), (lambda e: mono(width=e)), (lambda e: mono(depth=e))
SCHEDULE = {"lr": mono(batch="1/2", tokens="-1/2"), "wd": mono(batch="1/2", tokens="-1/2"),
            "eps": mono(batch="-1/2", tokens="1/2"), "b1": mono(batch=1, tokens=-1), "b2": mono(batch=1, tokens=-1)}


def klass(name, x):
    """(class, short name): embed / head / ln_f / vec / hidden / write (branch output) / f_down (fan_out fixed) / f_up."""
    short = re.sub(r"layers\.\d+\.", "L.", re.sub(r"blocks\.\d+\.", "", name))
    if name in ("tok.weight", "embed.weight"):
        return "embed", short
    if name in ("out.weight", "head.weight"):
        return "head", short
    if name == "norm.weight":
        return "ln_f", short
    fi, fo = Fr(x["fan_in_w"]), Fr(x["fan_out_w"])
    if not x["matrix"]:
        return "vec", short
    if fi > 0 and fo > 0:
        return ("write" if x["contacts"] == ["out"] else "hidden"), short
    return ("f_down" if fi > 0 else "f_up"), short


def r1(k):
    hidden, output = {"init": n("-1/2"), "lr": n(-1)}, {"init": n(-1), "lr": n(-1)}
    base = {"hidden": hidden, "write": hidden, "head": output, "f_down": output}.get(k, {"init": Z, "lr": Z})
    return {**base, "eps": Z, "wd": Z, "b1": Z, "b2": Z}


def r2(k):
    b = r1(k)
    eps = {"embed": n(-1), "head": Z, "ln_f": Z, "hidden": add(n(-1), L(-1)), "write": n(-1),
           "vec": add(n(-1), L(-1)), "f_down": L(-1), "f_up": add(n(-1), L(-1))}[k]   # f_down, f_up: role extrapolation
    wd = n(1) if k in ("hidden", "write", "head", "f_down") else Z
    if k == "write":
        b, wd = {**b, "init": add(b["init"], L(-1)), "lr": add(b["lr"], L(-1))}, add(wd, L(1))
    return {**b, "eps": eps, "wd": wd}


def r3(k):
    b = r2(k)
    return {**b, **{c: add(b[c], SCHEDULE[c]) for c in SCHEDULE}}


def gaps(path, key, references=(("R1", r1), ("R2", r2), ("R3", r3))):
    """{(class, coefficient, engine, reference, gap octaves per axis): [groups]} where engine != reference."""
    out = {}
    for name, x in json.load(open(path))[key]["params"].items():
        if not x["trainable"]:
            continue
        k, short = klass(name, x)
        for c in COEF:
            e = vec(x[c])
            if isinstance(e, str) or e is None:
                out.setdefault(("-", k, c, "UNDET" if e else "frozen", "", ""), []).append(short)
                continue
            for rn, rf in references:
                g = sub(e, rf(k)[c])
                if any(g.values()):
                    out.setdefault((rn, k, c, fmt(e), fmt(rf(k)[c]),
                                    ", ".join(f"{a} {v:+.2f}" for a, v in octaves(g).items())), []).append(short)
    return out


if __name__ == "__main__":
    directory = sys.argv[1]
    for key, path in [(f"{m}/adam", f"{directory}/llama.json") for m in ("dense", "gdn", "kda")] + \
                     [("kimiB/adam", f"{directory}/kimi_B.json")]:
        print("\n##", key)
        for (rn, k, c, e, r, g), groups in sorted(gaps(path, key).items()):
            print(f"{rn:3s} {k:7s} {c:3s} engine[{e}] ref[{r}] gap[{g}]  x{len(groups)} {sorted(set(groups))[:2]}")
