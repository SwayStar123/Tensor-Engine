"""Power of executed conformance against a wrong learning rate (`validate.verify_traced`), and its false-failure rate.

python -m experiments.lr_power --label before [--cases A B] [--optimizers adam sgd] [--deltas 1/2 1/4]
    [--replicates 3] [--classes 4] [--workers 2]

Per case x optimizer (traced once, derived once): ``--replicates`` unplanted runs on held-out seed blocks (the null), and
per traced axis a seeded sample of ``--classes`` stepped classes, both signs, each delta, one plant per run on fresh
seeds: ``rule.lr += sign * delta`` on that axis. A run is detected when the edited class's lr cell is FAILED and a failing
check reading lr (`LR_QUANTITIES`) has an error of the plant's sign; cells UNDERPOWERED / UNDETERMINED / UNCHECKED /
REFUSED are never passes and stay out of the detection denominator (`EXCLUDED`). One JSON per run under
results/lr_power/LABEL (resumable); the Markdown tables are printed from what is on disk. AdamW is ADAM here: the measured
step runs no decay. Multiplicity across groups is `ModuleConformance.level`'s.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
import traceback
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAFACTOR, ADAM, LION, MUON, SGD, SHAMPOO, SOAP, derive_for, parameterize, validate
from tensor_engine.coverage import ON_USES, READS, TRAINED_UNCHECKED, TRAINING_READING
from tensor_engine.exponents import Mono
from tensor_engine.validate import SMALL_SIZES, Check
from tensor_engine.verification import Outcome

OPTIMIZERS = {"sgd": SGD, "adam": ADAM, "muon": MUON, "lion": LION, "adafactor": ADAFACTOR, "soap": SOAP,
              "shampoo": SHAMPOO}
LR_QUANTITIES = tuple(q for q in READS["lr"] if q != "signal") + ("update",)
EXCLUDED = (Outcome.UNDERPOWERED, Outcome.UNDETERMINED, Outcome.UNCHECKED, Outcome.REFUSED)
NULL_BLOCK = 100_000_000      # first seed of null replicate k: NULL_BLOCK + 1000 k (planted runs: `plan`)


def release_cases(wanted=None):
    """The release models' CPU proxies (`release_models`), each derived per optimizer as the engine arm renders them."""
    from experiments.conformance_coverage import Case
    from experiments.release.arms import engine_training
    from experiments.release_models import names, release
    from tensor_engine.parameterization import MultiplierFree
    cases = []
    for name in names():
        label = "rel_" + re.sub(r"\W+", "_", name)
        if wanted is not None and label not in wanted:
            continue

        def freeze(optimizer=ADAM, name=name):
            r = release(name, cpu=True)
            d = derive_for(r.traced.graph, optimizer)
            return r.traced, d, parameterize(d, optimizer, MultiplierFree(), training=engine_training(d)), optimizer
        base = release(name, cpu=True)
        cases.append(Case(label, base.build, base.example, freeze))
    return cases


def all_cases(wanted=None):
    from experiments.conformance_coverage import zoo_cases
    zoo = [c for c in zoo_cases() if c.name != "deepseek_v41" and (wanted is None or c.name in wanted)]
    return zoo + release_cases(wanted)


def lr_keys(derivation, name):
    """The (quantity, tensor) keys of the checks reading ``name``'s lr (`coverage.coverage`'s)."""
    uses = [op.output.name for op in validate.param_uses(derivation.graph, name)]
    return {(q, y) for q in LR_QUANTITIES for y in (uses if q in ON_USES else [name])}


def lr_failures(checks, keys, level):
    """The checks of ``keys`` reading lr that fail at ``level`` (a `Finding` has no sign, an undetermined check no
    exponent: kept out)."""
    return [c for c in checks if isinstance(c, Check) and (c.quantity, c.name) in keys and c.undetermined is None
            and c.failure(SMALL_SIZES, level) is not None]


def detected(cell, failures, sign) -> bool:
    """Edited lr cell FAILED with a failing lr check whose error has the plant's sign."""
    return cell.status is Outcome.FAILED and any(math.copysign(1, c.error) == sign for c in failures)


def excluded_reason(cell, name) -> str | None:
    """None when the edited cell counts toward detection; else its status and reason, the parameter named ``it``."""
    if cell.status not in EXCLUDED:
        return None
    reason = cell.reason.replace(TRAINED_UNCHECKED, "").replace(TRAINING_READING, "").strip("; ")
    return f"{cell.status.value}: " + reason.replace(name, "it").replace("|", "/")[:100]


def read(found, derivation, name, axis, sign) -> dict:
    """One run's record: the edited class's lr cell and checks, other classes' failed lr cells, all failed cells."""
    cell = found.cells[name]["lr"][axis]
    failures = lr_failures(found.result[axis], lr_keys(derivation, name), found.result.level) if found.result else []
    failed = [(p, c, a) for p, by_coef in found.cells.items() for c, by_axis in by_coef.items()
              for a, x in by_axis.items() if x.status is Outcome.FAILED]
    return {"status": cell.status.value, "detected": detected(cell, failures, sign),
            "excluded": excluded_reason(cell, name), "failing": [str(c) for c in failures],
            "misattributed": cell.status is not Outcome.FAILED and any(
                c == "lr" and a == axis and p != name for p, c, a in failed),
            "failed_lr": sorted({p for p, c, _ in failed if c == "lr"}),
            "failed_any": len(failed)}


def null_record(found) -> dict:
    failed = [(p, c, a) for p, by_coef in found.cells.items() for c, by_axis in by_coef.items()
              for a, x in by_axis.items() if x.status is Outcome.FAILED]
    quantities = Counter(c.quantity for checks in (found.result or {}).values() for c in checks
                         if isinstance(c, Check) and c.undetermined is None
                         and c.failure(SMALL_SIZES, found.result.level) is not None)
    return {"any_failed_lr": any(c == "lr" for _, c, _ in failed), "any_failed": bool(failed),
            "failed_cells": sorted({f"{p}.{c}.{a}" for p, c, a in failed}), "quantities": dict(quantities)}


def plant(rules, name, axis, amount):
    r = rules[name]
    return {**rules, name: replace(r, lr=r.lr + Mono.of(**{axis: amount}))}


def plan(case, optimizer_name, traced, rules, deltas, replicates, classes):
    """Every run of a case x optimizer: replicates of the null, then the planted ones (seeded class samples)."""
    runs = [{"kind": "null", "first_seed": NULL_BLOCK + 1000 * k, "key": f"null{k}"} for k in range(replicates)]
    stepped = sorted(n for n, r in rules.items() if isinstance(r.lr, Mono))
    for axis in traced.build_axes:
        rng = random.Random(zlib.crc32(f"{case.name}|{optimizer_name}|{axis}".encode()))
        for name in rng.sample(stepped, min(classes, len(stepped))):
            for sign in (1, -1):
                for delta in deltas:
                    runs.append({"kind": "plant", "axis": axis, "param": name, "sign": sign, "delta": str(delta),
                                 "key": f"plant_{axis}_{name}_{sign:+d}_{str(delta).replace('/', 'o')}"})
    for run in runs:    # a planted run's own block, fixed by what it is (not by its place in the plan)
        tag = f"{case.name}|{optimizer_name}|{run['key']}"
        run.setdefault("first_seed", 1000 * (1 + zlib.crc32(tag.encode()) % 50_000))
    return runs


def execute(case, optimizer_name, frozen, run, pilot_seeds=4, max_seeds=16) -> dict:
    """One run through `validate.verify_traced`: a record (an exception is recorded, not raised)."""
    traced, derivation, rules, optimizer = frozen
    record = {"case": case.name, "optimizer": optimizer_name, **run}
    start = time.time()
    options = {"pilot_seeds": pilot_seeds, "max_seeds": max_seeds, "first_seed": run["first_seed"]}
    try:
        if run["kind"] == "plant":
            sign, delta = run["sign"], Fraction(run["delta"])
            found = validate.verify_traced(case.build, case.example, traced, derivation,
                                           plant(rules, run["param"], run["axis"], sign * delta), optimizer,
                                           axes=[run["axis"]], **options)
            record.update(read(found, derivation, run["param"], run["axis"], sign))
        else:
            found = validate.verify_traced(case.build, case.example, traced, derivation, rules, optimizer, **options)
            record.update(null_record(found))
        record.update(refused=found.refused, seeds=found.seeds)
    except Exception as error:
        record.update(error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-600:])
    record["seconds"] = round(time.time() - start, 1)
    return record


def work(task):
    """One case x optimizer: freeze once, run every plan entry not yet on disk."""
    import torch
    torch.set_num_threads(1)
    case_name, optimizer_name, out, deltas, replicates, classes = task
    case = all_cases([case_name])[0]
    folder = Path(out) / case_name
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{optimizer_name}__freeze.json"
    try:
        frozen = case.freeze(OPTIMIZERS[optimizer_name])
    except Exception as error:
        target.write_text(json.dumps({"case": case_name, "optimizer": optimizer_name,
                                      "derive_error": f"{type(error).__name__}: {str(error)[:300]}"}), encoding="utf-8")
        return f"{case_name} {optimizer_name}: derivation failed"
    target.unlink(missing_ok=True)
    done = 0
    for run in plan(case, optimizer_name, frozen[0], frozen[2], deltas, replicates, classes):
        path = folder / f"{optimizer_name}__{re.sub(r'[^A-Za-z0-9_.+-]', '_', run['key'])}.json"
        if not path.exists():
            path.write_text(json.dumps(execute(case, optimizer_name, frozen, run)), encoding="utf-8")
            done += 1
    return f"{case_name} {optimizer_name}: {done} runs"


def cp_upper(k, n, alpha=0.05) -> float:
    """One-sided Clopper-Pearson upper (1 - alpha) bound on a rate with ``k`` failures in ``n`` runs."""
    from scipy.stats import beta
    return 1.0 if n == 0 else 1.0 if k == n else float(beta.ppf(1 - alpha, k + 1, n - k))


def tables(folder: Path) -> str:
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*/*.json"))]
    out = []
    for opt in OPTIMIZERS:
        mine = [r for r in records if r.get("optimizer") == opt]
        if not mine:
            continue
        errors = [r for r in mine if "derive_error" in r]
        nulls = [r for r in mine if r.get("kind") == "null" and "error" not in r]
        plants = [r for r in mine if r.get("kind") == "plant" and "error" not in r]
        out += [f"## {opt}", ""]
        if errors:
            out.append("derivation failures: " + "; ".join(f"{r['case']}: {r['derive_error']}" for r in errors))
        failed_runs = Counter(f"{r['case']} {r.get('error')}" for r in mine if "error" in r)
        out += [f"run errors: {dict(failed_runs)}" if failed_runs else "run errors: none"]
        refusals = Counter((r["case"], r["refused"][:90]) for r in nulls + plants if r.get("refused"))
        out.append("refusals (case, reason: runs): " + ("; ".join(f"{c}, {t}: {n}" for (c, t), n in refusals.items())
                                                        or "none"))
        if nulls:
            n = len(nulls)
            kl, ka = sum(r["any_failed_lr"] for r in nulls), sum(r["any_failed"] for r in nulls)
            quantities = Counter(q for r in nulls for q, c in r["quantities"].items() for _ in range(c))
            out.append(f"null: {n} runs; any lr cell FAILED {kl}/{n} (CP95 upper {cp_upper(kl, n):.3f}); "
                       f"any cell FAILED {ka}/{n} (CP95 upper {cp_upper(ka, n):.3f}); failing checks by quantity "
                       f"{dict(quantities) or 'none'}")
        out += ["", "| delta | detection (balanced) | + rate | - rate | n(+/-) | detected(+/-) | excluded | misattributed |",
                "|---|---|---|---|---|---|---|---|"]
        for delta in sorted({r["delta"] for r in plants}, key=Fraction, reverse=True):
            rows = [r for r in plants if r["delta"] == delta]
            counted = {s: [r for r in rows if r["sign"] == s and not r["excluded"]] for s in (1, -1)}
            hits = {s: sum(r["detected"] for r in v) for s, v in counted.items()}
            rates = {s: hits[s] / len(v) if v else math.nan for s, v in counted.items()}
            balanced = (rates[1] + rates[-1]) / 2
            why = Counter(r["excluded"].split(":")[0] for r in rows if r["excluded"])
            out.append(f"| {delta} | {balanced:.2f} | {rates[1]:.2f} | {rates[-1]:.2f} | "
                       f"{len(counted[1])}/{len(counted[-1])} | {hits[1]}/{hits[-1]} | {dict(why) or 0} | "
                       f"{sum(r['misattributed'] for r in rows)} |")
        reasons = Counter(r["excluded"] for r in plants if r["excluded"])
        out += ["", "excluded, by reason: " + ("; ".join(f"{t} x{n}" for t, n in reasons.most_common()) or "none"), ""]
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--cases", nargs="*")
    parser.add_argument("--optimizers", nargs="*", default=list(OPTIMIZERS))
    parser.add_argument("--deltas", nargs="*", default=["1/2", "1/4"])
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--classes", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv)
    out = Path("results/lr_power") / args.label
    if not args.report_only:
        tasks = [(c.name, o, str(out), [Fraction(d) for d in args.deltas], args.replicates, args.classes)
                 for c in all_cases(args.cases) for o in args.optimizers]
        with ProcessPoolExecutor(args.workers) as pool:
            for line in pool.map(work, tasks):
                print(line, flush=True)
    print(tables(out))


if __name__ == "__main__":
    main()
