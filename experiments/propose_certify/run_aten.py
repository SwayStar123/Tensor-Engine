"""The proposer and the engine on the coverage tracker's probe of every Core ATen overload.

    python -m experiments.propose_certify.run_aten [--only aten.tanh.default ...] [--jobs 3] [--out results/...]

Each overload sits between two linear maps (the tracker's `Sandwich`, branch `cl-coverage-tracker-2`, read with
``git show``). The engine side traces and derives at the tracker's widths and checks its certificate with the core;
the proposer measures the same layout at widths 8p for distinct primes p. One JSON row per overload and optimizer."""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import importlib.util
import itertools
import json
import operator
import os
import signal
import subprocess
import sys
import tempfile
import time
import warnings
from collections import Counter
from fractions import Fraction
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
TRACKER = "origin/cl-coverage-tracker-2:tools/calculus_coverage.py"
WIDTHS = (88, 184, 376, 776)        # 8 x (11, 23, 47, 97): the probe's layouts need a factor 8, the rest is prime
# 192 seeds: a probe whose op reduces the features has a 1 x 1 readout, whose log scale is heavy-tailed
BATCH, SEEDS, DEGREE_SEEDS, TIMEOUT = 16, 192, 2, 900
OPTIMIZERS = ("adam", "sgd")


def tracker():
    source = subprocess.run(["git", "show", TRACKER], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    path = Path(tempfile.gettempdir()) / f"propose_certify_tracker_{os.getpid()}.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("propose_certify_tracker", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def batch(cc, size):
    old, cc.BATCH = cc.BATCH, size
    try:
        yield
    finally:
        cc.BATCH = old


def layout(cc, op, engine_widths):
    """The first candidate layout that builds at the tracker's widths (batch 3) and at ours (batch 16)."""
    reason, rank = "no compatible layout", -1
    with batch(cc, BATCH):
        ours = [list(cc.candidates(op._schema, n)) for n in WIDTHS]
    theirs = [list(cc.candidates(op._schema, n)) for n in engine_widths]
    for k in range(min(map(len, (*ours, *theirs)))):
        try:
            with torch.no_grad():
                for n, specs in zip(engine_widths, theirs):
                    cc.build(n, op, specs[k], {})(torch.randn(cc.BATCH, n))
                with batch(cc, BATCH):
                    for n, specs in zip(WIDTHS, ours):
                        cc.build(n, op, specs[k], {})(torch.randn(BATCH, n))
            return ({n: s[k] for n, s in zip(engine_widths, theirs)}, {n: s[k] for n, s in zip(WIDTHS, ours)})
        except cc.NoProbe as error:
            if (r := int(error.__cause__ is None)) > rank:
                reason, rank = str(error), r
    raise cc.NoProbe(reason)


def exponent(mono) -> str | None:
    return None if mono is None else str(sum((e for _, e in mono.powers), Fraction(0)))


def engine_side(cc, make, name: str) -> dict:
    import tensor_engine as te
    from tensor_engine import certificate
    optimizer = {"adam": te.ADAM, "sgd": te.SGD}[name]
    try:
        traced = cc.trace_probe(make)
    except Exception as error:      # every refusal class the frontend raises is a result here
        return {"stage": "refused at trace", "reason": f"{type(error).__name__}: {str(error).splitlines()[0][:300]}"}
    try:
        derivation, emitted = certificate.emit(lambda: te.derive_for(traced.graph, optimizer))
        rules = te.parameterize(derivation, optimizer)
    except Exception as error:
        return {"stage": "refused at derive", "reason": f"{type(error).__name__}: {str(error).splitlines()[0][:300]}"}
    out = {"stage": "derived", "ops": [type(cc.of(o)).__name__ for o in traced.graph.ops], "table": {}}
    for param, rule in rules.items():
        out["table"][param] = {"init": exponent(rule.init_std), "lr": exponent(rule.lr),
                               "multiplier": exponent(rule.multiplier)}
        if name == "adam":
            out["table"][param]["eps"] = exponent(rule.eps)
    try:
        verdicts = {}
        for e, report in zip(emitted, certificate.check(emitted)):
            for v, verdict in report.verdicts.items():
                verdicts[str(e.variables[v]) if isinstance(v, int) else str(v)] = verdict
        out["certificate"] = verdicts
    except Exception as error:
        out["certificate_error"] = f"{type(error).__name__}: {str(error).splitlines()[0][:200]}"
    return out


def proposer_side(make, name: str) -> dict:
    from . import check, propose
    start = time.perf_counter()
    try:
        p = propose.propose(make, WIDTHS, SEEDS, name, degree_seeds=DEGREE_SEEDS)
    except propose.Unproposed as error:
        return {"stage": "unproposed", "reason": str(error)}
    except Exception as error:      # a measurement that crashes is a result: the proposer has no answer
        return {"stage": "crash", "reason": f"{type(error).__name__}: {str(error).splitlines()[0][:300]}"}
    verdicts = check.verdicts(p)
    return {
        "stage": "proposed", "seconds": round(time.perf_counter() - start, 1),
        "table": {k: {a: None if b is None else str(b) for a, b in v.items()} for k, v in p.table.items()},
        "verdicts": {f"{k[0]}:{k[1]}": [v.status, v.reason, v.order_free] for k, v in verdicts.items()},
        "dual": check.dual_ok(p) or "ok", "exchange_rows": len(check.exchange_rows(p)), "rows": len(p.rows),
        "pinned": p.pinned, "notes": p.notes, "sites": p.sites,
    }


def one(target: str) -> dict:
    warnings.simplefilter("ignore")
    torch.set_num_threads(1)        # one worker per core: intra-op threads of several workers starve each other
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("timeout")))
    signal.alarm(TIMEOUT)
    cc = tracker()
    row = {"op": target}
    try:
        op = operator.attrgetter(target.removeprefix("aten."))(torch.ops.aten)
        engine_widths = (*cc.WIDTHS, cc.frontend._third_value("width", *cc.WIDTHS))
        try:
            theirs, ours = layout(cc, op, engine_widths)
        except cc.NoProbe as error:
            return row | {"probe": str(error)[:300]}
        row["layout"] = repr(ours[WIDTHS[0]])[:200]

        engines = {name: engine_side(cc, lambda n: cc.build(n, op, theirs[n], {}), name) for name in OPTIMIZERS}
        cc.BATCH = BATCH        # the probe's forward reads it: the proposer's runs come after the engine's
        torch.Tensor.float = lambda t: t.double()      # the probe casts bool and integer results: measured in float64
        for name in OPTIMIZERS:
            row[name] = {"engine": engines[name],
                         "proposer": proposer_side(lambda n: (cc.build(n, op, ours[n], {}), (torch.randn(BATCH, n),)),
                                                   name)}
    except TimeoutError:
        row["timeout"] = True
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {str(error).splitlines()[0][:300]}"
    finally:
        signal.alarm(0)
    return row


def compare(side: dict) -> str | None:
    """agree / differ on the parameters both sides answer (init, lr, eps), or None where one has no table."""
    engine, proposer = side["engine"], side["proposer"]
    if engine["stage"] != "derived" or proposer["stage"] != "proposed":
        return None
    for param, theirs in engine["table"].items():
        ours = proposer["table"].get(param, {})
        if theirs.get("multiplier") not in (None, "0"):
            return "gauge"
        for kind in ("init", "lr", "eps"):
            if theirs.get(kind) is not None and ours.get(kind) is not None and theirs[kind] != ours[kind]:
                return "differ"
    return "agree"


def summary(rows: list[dict]) -> str:
    lines = [f"overloads {len(rows)}, probed {sum('adam' in r for r in rows)}, no probe "
             f"{sum('probe' in r for r in rows)}, died or timed out {sum('error' in r or 'timeout' in r for r in rows)}"]
    for name in OPTIMIZERS:
        sides = [r[name] for r in rows if name in r]
        cells = Counter((s["engine"]["stage"], s["proposer"]["stage"]) for s in sides)
        lines.append(f"{name}: " + ", ".join(f"engine {e} / proposer {p}: {c}" for (e, p), c in sorted(cells.items())))
        lines.append(f"{name} where both answer: {dict(Counter(filter(None, map(compare, sides))))}")
        coefficients = Counter(v[0] for s in sides if s["proposer"]["stage"] == "proposed"
                               for v in s["proposer"]["verdicts"].values())
        lines.append(f"{name} proposed coefficients by checker status: {dict(coefficients)}")
    return "\n".join(lines)


def recheck(target: str) -> dict:
    """The proposals for one overload again, each with its coordinate self-check (`propose.self_check`)."""
    from . import propose
    warnings.simplefilter("ignore")
    torch.set_num_threads(1)
    cc = tracker()
    op = operator.attrgetter(target.removeprefix("aten."))(torch.ops.aten)
    _, ours = layout(cc, op, (*cc.WIDTHS, cc.frontend._third_value("width", *cc.WIDTHS)))
    cc.BATCH = BATCH
    torch.Tensor.float = lambda t: t.double()

    def make(n):
        return cc.build(n, op, ours[n], {}), (torch.randn(BATCH, n),)

    row = {"op": target}
    for name in OPTIMIZERS:
        try:
            p = propose.propose(make, WIDTHS, SEEDS, name, degree_seeds=DEGREE_SEEDS)
            row[name] = propose.self_check(make, WIDTHS, SEEDS // 4, name, p)
        except propose.Unproposed as error:
            row[name] = {"unproposed": str(error)}
        except Exception as error:      # a crash of the measurement is a result
            row[name] = {"crash": f"{type(error).__name__}: {str(error).splitlines()[0][:200]}"}
    return row


def isolated(target: str, mode: str = "--worker") -> dict:
    """``one(target)`` in its own process: an op that kills the interpreter is a row, not the end of the sweep."""
    try:
        done = subprocess.run([sys.executable, "-m", "experiments.propose_certify.run_aten", mode, target],
                              cwd=ROOT, capture_output=True, text=True, timeout=2 * TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"op": target, "timeout": 2 * TIMEOUT}
    lines = done.stdout.strip().splitlines()
    if done.returncode or not lines:
        return {"op": target, "error": f"the process died (exit {done.returncode})"}
    return json.loads(lines[-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--worker")
    parser.add_argument("--recheck-worker")
    parser.add_argument("--self-check", action="store_true",
                        help="coordinate-check the proposals of --out's rows where the engine refuses")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "propose_certify" / "aten.json")
    args = parser.parse_args()
    if args.worker or args.recheck_worker:
        print(json.dumps(one(args.worker) if args.worker else recheck(args.recheck_worker)))
        return
    if args.self_check:
        done = json.loads(args.out.read_text(encoding="utf-8"))
        targets = [r["op"] for r in done if any(
            r.get(o, {}).get("proposer", {}).get("stage") == "proposed" and r[o]["engine"]["stage"] != "derived"
            for o in OPTIMIZERS)]
        out = args.out.with_name(args.out.stem + "_selfcheck.json")
        rows = []
        with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
            for row in pool.map(lambda t: isolated(t, "--recheck-worker"), targets):
                rows.append(row)
                out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"{len(rows)} overloads rechecked -> {out}")
        return
    targets = args.only or list(tracker().universe())
    rows = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for row in pool.map(isolated, targets):
            rows.append(row)
            print(json.dumps(row)[:400], flush=True)
            args.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(summary(rows))


if __name__ == "__main__":
    main()
