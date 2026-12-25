"""Blind check, normalisation and depth: the tables. Reads results/*.json (`run.py`), evaluates the independent
limit law (`theory.py`) at each shape and prints, per case, optimizer and parameter: closed form / MC +- SE / engine
and the ratios to the MC, with a verdict per row.

python experiments/blind_norm_depth/report.py [--only SUBSTRING] > experiments/blind_norm_depth/TABLES.md"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import replica                # noqa: E402
import theory                 # noqa: E402
from cases import Case        # noqa: E402

RESULTS = Path(__file__).parent / "results"
TOLERANCE = 0.02              # a ratio within 2% and three standard errors of 1 matches


def load(only: str = "", batch: int = 4) -> dict:
    out = {}
    for path in sorted(RESULTS.glob("*.json")):
        r = json.loads(path.read_text())
        if only in r["label"] and r["batch"] == batch:
            out.setdefault(r["label"], []).append(r)
    return {label: sorted(rs, key=lambda r: (r["depth"] != 4 or r["n"] == 128, r["n"], r["depth"]))
            for label, rs in out.items()}


def _mc(r, kind, opt, name):
    """A name's MC: gains summed over its layers (SEs added: an upper bound); the first layer's step norm, its mean
    ("fro") and root mean square ("fro_rms"); the group's function-space readings."""
    if kind in ("rms", "aligned"):
        m = r["mc"].get(f"{kind}|{opt}|{name}")
        if m is None:
            return None
        return (math.sqrt(m["ms"]), m["se"], [math.sqrt(m["ms"])] * 3) if kind == "rms" else (
            m["mean"], m["se"], m["blocks"])
    if kind == "gain":
        parts = [r["mc"][k] for k in r["mc"] if k.startswith(f"gain|{opt}|{name}|")]
        return (sum(p["mean"] for p in parts), sum(p["se"] for p in parts),
                [sum(p["blocks"][b] for p in parts) for b in range(3)])
    m = r["mc"][f"fro|{opt}|{name}|0"]
    return (m["mean"], m["se"], m["blocks"]) if kind == "fro" else (math.sqrt(m["ms"]), m["se"], [math.sqrt(m["ms"])] * 3)


def _engine(r, kind, opt, name):
    e = r["engine"][opt]
    if "refused" in e:
        return None
    if kind in ("rms", "aligned"):
        return e.get(f"{kind}|{name}")
    if kind == "gain":
        return sum(v for k, v in e.items() if k.startswith(f"gain|{name}|"))
    return e.get(f"fro|{name}|0")


def _theory(th, r, kind, opt, name):
    if kind in ("rms", "aligned"):
        return th.get((kind, opt, name))
    if kind == "gain":
        values = [v for k, v in th.items() if k[:3] == (kind, opt, name)]
        return sum(values) if values else None
    if kind == "fro":
        return th.get(("fro", opt, name, 0))
    if opt == "adam":
        return th.get(("fro", opt, name, 0))
    lr = replica.rules(Case(**r["case"]), r["n"], r["depth"])[name][1]["sgd"]
    return math.sqrt(lr * th["gain", "sgd", name, 0]) if ("gain", "sgd", name, 0) in th else None


def verdict(ratio: float | None, rel_se: float) -> str:
    if ratio is None:
        return "-"
    return "ok" if abs(ratio - 1) <= max(TOLERANCE, 3 * rel_se) else f"OFF {100 * (ratio - 1):+.0f}%"


def rows(r: dict):
    case = Case(**r["case"])
    th = theory.constants(case, r["n"], r["depth"], batch=r["batch"])
    names = sorted({k.split("|")[2] for k in r["mc"] if k.startswith("gain|")})
    for opt in ("sgd", "adam"):
        for name in names:
            for kind in ("gain", "fro", "fro_rms", "aligned", "rms"):
                mc = _mc(r, kind, opt, name)
                if mc is None:
                    continue
                mean, se, blocks = mc
                eng, closed = _engine(r, kind, opt, name), _theory(th, r, kind, opt, name)
                yield dict(opt=opt, name=name, kind=kind, mc=mean, se=se, blocks=blocks, engine=eng, closed=closed,
                           engine_ratio=None if eng is None else eng / mean,
                           closed_ratio=None if closed is None else closed / mean)


def summary(results: list, kinds: list, which: str) -> None:
    """One row per (opt, param, quantity): the ratio to MC at every shape; `!` marks one off in all three blocks."""
    shapes = [(r["n"], r["depth"]) for r in results]
    print(f"\n{which}/MC | " + " | ".join(f"n{n} L{d}" for n, d in shapes))
    print("|".join(["---"] * (len(shapes) + 1)))
    cells: dict = {}
    for r in results:
        for row in rows(r):
            ratio = row[f"{which}_ratio"]
            if row["kind"] not in kinds or ratio is None:
                continue
            value = row[which]
            off = all(verdict(value / b, row["se"] / abs(row["mc"])) != "ok" for b in row["blocks"])
            cells.setdefault((row["opt"], row["name"], row["kind"]), {})[r["n"], r["depth"]] = (
                f"{ratio:.3f}" + ("!" if off else ""))
    for key, by_shape in cells.items():
        print(" ".join(key) + " | " + " | ".join(by_shape.get(shape, "-") for shape in shapes))


def fmt(x, digits=4):
    return "-" if x is None else f"{x:.{digits}g}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--kinds", default="gain,fro,fro_rms,aligned,rms")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    kinds = args.kinds.split(",")
    for label, results in load(args.only, args.batch).items():
        print(f"\n## {label} (batch {args.batch})\n")
        for opt in ("sgd", "adam"):
            table = results[0]["tables"][opt]
            print(f"engine rules, {opt}:\n```\n{table}\n```")
            differ = [(r["n"], r["depth"], p, v) for r in results for p, v in r["rules"].get(opt, {}).items()
                      if p == "names differ" or abs((v["engine"][1] or 0) - (v["mine"][1] or 0)) > 1e-9 * abs(
                          v["mine"][1] or 1)]
            print("lr exponents vs the independent derivation: " + ("equal at every shape" if not differ else
                                                                    f"DIFFER {differ}"))
            refused = [r["engine"][opt]["refused"] for r in results if "refused" in r["engine"][opt]]
            if refused:
                print(f"engine first step REFUSED: {refused[0][:400]}")
        if args.summary:
            summary(results, kinds, "engine")
            summary(results, kinds, "closed")
            continue
        print("\n| opt | param | quantity | n | L | closed | MC +- SE | engine | closed/MC | engine/MC | verdict |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in results:
            for row in rows(r):
                if row["kind"] not in kinds:
                    continue
                rel = row["se"] / abs(row["mc"]) if row["mc"] else 0.0
                print(f"| {row['opt']} | {row['name']} | {row['kind']} | {r['n']} | {r['depth']} | "
                      f"{fmt(row['closed'])} | {fmt(row['mc'])} +- {fmt(row['se'], 2)} | {fmt(row['engine'])} | "
                      f"{fmt(row['closed_ratio'], 3)} | {fmt(row['engine_ratio'], 3)} | "
                      f"{verdict(row['engine_ratio'], rel)} |")


if __name__ == "__main__":
    main()
