"""F200-C12: how much of the Python solver's LP (`solve._build_rows` plus the desideratum rows) the verified core
already accounts for, per row family and per blocker family. Measurement only; nothing here is an engine input.

Per model: emit the derivation certificate under Adam, take each row's family from the build's own provenance
(`solve.RowSource`, read where `certificate._whys` reads it), the strict checker's rejected rows, each rejected row's
first blocker family (the single what-if family that lifts or changes its rejection; else a refused family, named by
its text), the ceiling with every acceptable family accepted, and the families that stop `Cert.required`'s rebuild.

    PYTHONPATH=. python fleet/C12/coverage.py [models ...] > fleet/C12/coverage.txt"""
from __future__ import annotations

import re
import sys
import time
from collections import Counter

from tensor_engine import ADAM, certificate, core, derive_for
from tools.derivation_certificate import plain

REBUILD = "the recipe's rows are not rebuilt: "
REFUSED = (("unstated premise", r"not stated|unstated"), ("pinned", r"\bpin"), ("recipe row", r"recipe"))


def emit(model: str):
    """The model's certificates and, per solve, each row's family."""
    families, whys = [], certificate._whys

    def recording(lex, cert, build, calls):
        out = whys(lex, cert, build, calls)
        rows, sources = build[0], build[1]
        kinds = []
        for (op, _, source), why in zip(sources, out):
            kinds.append(source.kind if source is not None else "require" if op is not None else "unemitted")
        kinds += [" ".join(why.split()[:2]) if why.startswith("desideratum") else "desideratum relaxed"
                  for why in out[len(rows):]]
        families.append(kinds)
        return out

    certificate._whys = recording
    try:
        g = plain(model).graph
        emitted = certificate.emit(lambda: derive_for(g, ADAM))[1]
    finally:
        certificate._whys = whys
    return emitted, families


def refused(text: str) -> str:
    return next((name for name, pattern in REFUSED if re.search(pattern, text)), "other (refused)")


def rebuild_stack(emitted) -> list[list[str]]:
    """Per solve, the families that stop `required` in turn (accepting each), ending in `-` once it rebuilds."""
    stacks = []
    for k in range(len(emitted)):
        accept, stack = frozenset(), []
        while True:
            report = certificate.check(emitted, accept)[k]
            hit = next((v for v, verdict in report.verdicts.items() if REBUILD in verdict), None)
            if hit is None:
                stack.append("-")
                break
            family, open_ = report.blockers[hit]
            stack.append(family if open_ else f"{family} (refused)")
            if not open_ or family in accept:
                break
            accept |= {family}
        stacks.append(stack)
    return stacks


def measure(model: str) -> None:
    start = time.perf_counter()
    emitted, families = emit(model)
    strict = certificate.check(emitted)
    candidates = sorted({family for report in strict for family, open_ in report.blockers.values() if open_}
                        | {"decided", "across overlap", "desideratum coverage", "symbolic branch", "update attained",
                           "split reads", "unit tensor", "take", "noise channel", "negative read", "decided premise",
                           "copy deviations", "depth", "depth tying"})
    single = {f: certificate.check(emitted, frozenset({f})) for f in candidates}
    everything = certificate.check(emitted, frozenset(candidates))
    total, by_family, by_blocker, cross = Counter(), Counter(), Counter(), Counter()
    ceiling = 0
    for k, report in enumerate(strict):
        kinds = families[k]
        assert len(kinds) == report.rows[1], (len(kinds), report.rows)
        ceiling += everything[k].rows[0]
        for i, kind in enumerate(kinds):
            total[kind] += 1
            if i not in report.rejected:
                by_family[kind] += 1
                continue
            lifts = [f for f in candidates if f != "decided" and single[f][k].rejected.get(i) != report.rejected[i]]
            if not lifts and single["decided"][k].rejected.get(i) != report.rejected[i]:
                lifts = ["decided"]
            blocker = lifts[0] if lifts else refused(report.rejected[i])
            by_blocker[blocker] += 1
            cross[kind, blocker] += 1
    rows, kept = sum(total.values()), sum(by_family.values())
    verdicts = Counter(v == "certified" for report in strict for v in report.verdicts.values())
    print(f"== {model}: {len(emitted)} solves, {time.perf_counter() - start:.0f} s")
    print(f"rows {rows}, core-justified strictly {kept} ({kept / rows:.1%}); with every what-if family accepted "
          f"{ceiling} ({ceiling / rows:.1%}); coefficients certified {verdicts[True]}/{sum(verdicts.values())}")
    print("per row family: justified/rows")
    for kind, n in total.most_common():
        print(f"  {by_family[kind]:5d}/{n:5d} {by_family[kind] / n:6.1%}  {kind}")
    print("rejected rows per first blocker family (row family: count)")
    for blocker, n in by_blocker.most_common():
        split = ", ".join(f"{kind}: {m}" for (kind, b), m in cross.most_common() if b == blocker)
        print(f"  {n:5d} {n / rows:6.1%}  {blocker}  ({split})")
    print("`required` rebuild, per solve, the families stopping it in turn:")
    for stack, n in Counter(" > ".join(s) for s in rebuild_stack(emitted)).most_common():
        print(f"  {n:3d} solves  {stack}")
    sample = Counter(re.sub(r"[0-9]+", "#", report.rejected[i])[:160] for report in strict for i in report.rejected)
    print("commonest rejection texts:")
    for text, n in sample.most_common(8):
        print(f"  {n:5d}  {text}")
    sys.stdout.flush()


if __name__ == "__main__":
    if not core.available():
        raise SystemExit("the verified core is not built")
    for name in sys.argv[1:] or ("mlp", "transformer"):
        measure(name)
