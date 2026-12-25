"""Tables of `run_aten.py` and `run_corpus.py` results (read from `results/propose_certify/`).

    python -m experiments.propose_certify.report [--aten FILE ...] [--corpus FILE]"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .run_aten import OPTIMIZERS, ROOT, compare

KINDS = {"init": "sigma", "lr": "mu"}       # the engine certificate's exponent behind each coefficient


def gist(reason: str) -> str:
    """A reason with its names and numbers dropped, so that like reasons count together."""
    reason = re.sub(r"aten\.[\w.]+#\d+|aten::\w+|\b[\w.]+\.weight\b|[-+]?\d+\.\d+", "_", reason)
    return re.sub(r"\s+", " ", reason)[:110]


def coefficient_status(side: dict):
    """Each coefficient both sides could answer, as the shipped report would label it."""
    engine, proposer = side["engine"], side["proposer"]
    certificate = engine.get("certificate", {})
    for key, (status, reason, order_free) in proposer.get("verdicts", {}).items():
        param, kind = key.rsplit(":", 1)
        ours = proposer["table"][param].get(kind)
        theirs = engine.get("table", {}).get(param, {}).get(kind) if engine["stage"] == "derived" else None
        if status == "refused":
            yield "refused by the proposer", order_free
        elif theirs is None:
            yield "proposed-uncertified, engine silent", order_free
        elif theirs != ours:
            yield "DISAGREES with the engine", order_free
        elif kind in KINDS and certificate.get(f"{KINDS[kind]}[{param}]") == "certified":
            yield "agrees, engine exponent certified", order_free
        else:
            yield "agrees, engine exponent not certified", order_free


def aten(rows: list[dict]) -> None:
    probed = [r for r in rows if "adam" in r]
    print(f"overloads {len(rows)}: probed {len(probed)}, no probe layout {sum('probe' in r for r in rows)}, "
          f"died / timed out / error {sum('error' in r or 'timeout' in r for r in rows)}")
    for name in OPTIMIZERS:
        sides = {r["op"]: r[name] for r in probed}
        cells = Counter((s["engine"]["stage"].split(" at ")[0], s["proposer"]["stage"]) for s in sides.values())
        print(f"\n[{name}] engine x proposer: " + "; ".join(f"{e} / {p}: {c}" for (e, p), c in sorted(cells.items())))
        agreement = Counter(filter(None, map(compare, sides.values())))
        print(f"[{name}] both answer: {dict(agreement)}")
        for op, s in sides.items():
            if compare(s) == "differ":
                diffs = {f"{p}:{k}": (t[k], s["proposer"]["table"].get(p, {}).get(k))
                         for p, t in s["engine"]["table"].items() for k in ("init", "lr", "eps")
                         if t.get(k) is not None and s["proposer"]["table"].get(p, {}).get(k) not in (None, t[k])}
                print(f"    differ {op}: (engine, proposer) {diffs}")
        statuses = Counter(x for s in sides.values() for x in coefficient_status(s))
        print(f"[{name}] coefficients: " + "; ".join(
            f"{status}{'' if free else ' (order-dependent)'}: {c}" for (status, free), c in sorted(
                statuses.items(), key=lambda kv: (kv[0][0], not kv[0][1]))))
        reasons = Counter(gist(s["proposer"].get("reason", "")) for s in sides.values()
                          if s["proposer"]["stage"] != "proposed")
        print(f"[{name}] proposer has no answer:")
        for reason, count in reasons.most_common(12):
            print(f"    {count:3d}  {reason}")
        refusals = Counter(gist(s["engine"].get("reason", "")) for s in sides.values()
                           if s["engine"]["stage"] != "derived" and s["proposer"]["stage"] == "proposed")
        print(f"[{name}] engine refusals the proposer answers:")
        for reason, count in refusals.most_common(8):
            print(f"    {count:3d}  {reason}")
        tables = Counter(json.dumps(s["proposer"]["table"], sort_keys=True) for s in sides.values()
                         if s["engine"]["stage"] != "derived" and s["proposer"]["stage"] == "proposed")
        print(f"[{name}] distinct proposed tables on engine-refused overloads: {len(tables)}; most common:")
        for table, count in tables.most_common(4):
            print(f"    {count:3d}  {table[:230]}")


def self_checks(rows: list[dict]) -> None:
    for name in OPTIMIZERS:
        done = [r[name] for r in rows if name in r and "worst" in r[name]]
        passed = sum(not r["misses"] for r in done)
        print(f"[{name}] self-check of proposals on engine-refused overloads: {passed} of {len(done)} within 0.2")
        for r in rows:
            if r.get(name, {}).get("misses"):
                print(f"    {r['op']}: {r[name]['misses'][0]}")


def corpus(rows: list[dict]) -> None:
    cells = Counter((r["engine"]["stage"], r["proposer"]["stage"]) for r in rows)
    print(f"\ncorpus cases {len(rows)}: " + "; ".join(f"engine {e} / proposer {p}: {c}"
                                                       for (e, p), c in sorted(cells.items())))
    certified = [r["engine"]["certified"] for r in rows if r["engine"].get("certified")]
    print(f"engine exponents certified by its own certificate: {sum(c for c, _ in certified)} of "
          f"{sum(n for _, n in certified)} over {len(certified)} derived cases")
    for r in rows:
        p = r["proposer"]
        tail = p.get("reason", "")[:120] if p["stage"] != "proposed" else (
            f"{p['coefficients']} coefficients ({p['refused_coefficients']} refused), "
            f"{len(r.get('differences', {}))} differ from the engine" if "differences" in r
            else f"{p['coefficients']} coefficients ({p['refused_coefficients']} refused)")
        print(f"    {r['case']}: engine {r['engine']['stage']}; proposer {p['stage']}: {tail}")


def main() -> None:
    base = ROOT / "results" / "propose_certify"
    parser = argparse.ArgumentParser()
    parser.add_argument("--aten", type=Path, nargs="*", default=[base / "aten.json"],
                        help="sweep files; a later file's row replaces an earlier one's for the same overload")
    parser.add_argument("--corpus", type=Path, default=base / "corpus.json")
    args = parser.parse_args()
    rows = {r["op"]: r for path in args.aten if path.exists() for r in json.loads(path.read_text(encoding="utf-8"))}
    if rows:
        aten(list(rows.values()))
    checks = args.aten[-1].with_name(args.aten[-1].stem + "_selfcheck.json")
    if checks.exists():
        self_checks(json.loads(checks.read_text(encoding="utf-8")))
    if args.corpus.exists():
        corpus(json.loads(args.corpus.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
