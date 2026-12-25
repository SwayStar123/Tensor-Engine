"""The proposer and the engine on the community model corpus (`tests/test_community_model_corpus.py`), under Adam.

    python -m experiments.propose_certify.run_corpus [--only hf_gpt2 ...] [--out results/...]

The engine traces at the corpus's widths (8, 16); the proposer runs the same builds at 8p for primes p, as a black box.
Its cost is quadratic in the number of parameter tensors (each term's degree in each parameter's scale is measured),
so a case past the time limit is reported as such, not as a refusal."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import signal
import time
import warnings
from collections import Counter
from pathlib import Path

import torch

from . import check, propose
from .run_aten import ROOT, compare, exponent

WIDTHS = (88, 184, 376)
SEEDS, DEGREE_SEEDS, TIMEOUT = 24, 2, 1200


def engine_side(case) -> dict:
    import tensor_engine as te
    from tensor_engine import certificate
    from tensor_engine.errors import FrontendError
    from tensor_engine.frontend import trace
    start = time.perf_counter()
    try:
        traced = trace(case.build, case.example, (8, 16), case.layouts, **case.options)
    except FrontendError as error:
        return {"stage": "refused at trace", "reason": str(error).splitlines()[0][:300]}
    try:
        derivation, emitted = certificate.emit(lambda: te.derive_for(traced.graph, te.ADAM))
        rules = te.parameterize(derivation, te.ADAM)
    except Exception as error:      # any refusal past the trace is a result here
        return {"stage": "refused at derive", "reason": f"{type(error).__name__}: {str(error).splitlines()[0][:300]}"}
    out = {"stage": "derived", "seconds": round(time.perf_counter() - start, 1), "table": {
        p: {"init": exponent(r.init_std), "lr": exponent(r.lr), "eps": exponent(r.eps),
            "multiplier": exponent(r.multiplier)} for p, r in rules.items()}}
    verdicts = [v for report in certificate.check(emitted) for v in report.verdicts.values()]
    out["certified"] = [sum(v == "certified" for v in verdicts), len(verdicts)]
    return out


def proposer_side(case) -> dict:
    def make(n):
        model = case.build(n)
        return model, tuple(case.example(model))

    start = time.perf_counter()
    try:
        p = propose.propose(make, WIDTHS, SEEDS, "adam", degree_seeds=DEGREE_SEEDS)
    except propose.Unproposed as error:
        return {"stage": "unproposed", "reason": str(error), "seconds": round(time.perf_counter() - start, 1)}
    except TimeoutError:
        return {"stage": "timeout", "reason": f"over {TIMEOUT} s"}
    except Exception as error:      # a measurement that crashes is a result: the proposer has no answer
        return {"stage": "crash", "reason": f"{type(error).__name__}: {str(error).splitlines()[0][:300]}"}
    verdicts = check.verdicts(p)
    return {
        "stage": "proposed", "seconds": round(time.perf_counter() - start, 1),
        "table": {k: {a: None if b is None else str(b) for a, b in v.items()} for k, v in p.table.items()},
        "statuses": sorted({v.status for v in verdicts.values()}),
        "coefficients": len(verdicts), "refused_coefficients": sum(v.status == "refused" for v in verdicts.values()),
        "order_dependent": sum(v.order_free is False for v in verdicts.values()),
        "dual": check.dual_ok(p) or "ok", "exchange_rows": len(check.exchange_rows(p)), "rows": len(p.rows),
        "pinned": len(p.pinned), "notes": p.notes, "sites": len(p.sites),
    }


def one(name: str) -> dict:
    from tests.test_community_model_corpus import CASES
    warnings.simplefilter("ignore")
    torch.set_num_threads(1)
    case = next(c for c in CASES if c.name == name)
    row = {"case": name, "engine": engine_side(case)}
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("timeout")))
    signal.alarm(TIMEOUT)
    try:
        row["proposer"] = proposer_side(case)
    except TimeoutError:
        row["proposer"] = {"stage": "timeout", "reason": f"over {TIMEOUT} s"}
    finally:
        signal.alarm(0)
    if row["proposer"]["stage"] == "proposed" and row["engine"]["stage"] == "derived":
        row["agreement"] = compare(row)
        row["differences"] = {
            f"{p}:{k}": [theirs[k], ours.get(k)] for p, theirs in row["engine"]["table"].items()
            for k in ("init", "lr", "eps") if (ours := row["proposer"]["table"].get(p, {})).get(k) != theirs[k]}
    return row


def recorded_ops(out: Path) -> None:
    """Per case, the ATen overloads one forward dispatches (at the first width) and how many are sites."""
    from tests.test_community_model_corpus import CASES
    from . import measure
    warnings.simplefilter("ignore")
    rows = {}
    for case in CASES:
        torch.manual_seed(0)
        model = case.build(WIDTHS[0])
        run = measure.forward(model, tuple(case.example(model)), grads=False, test_sites=True)
        rows[case.name] = {"calls": Counter(node.name for node in run.nodes),
                           "sites": Counter(node.name for node in run.nodes if node.degree is None)}
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")


def main() -> None:
    from tests.test_community_model_corpus import CASES
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--ops", action="store_true", help="only record each case's ATen calls")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "propose_certify" / "corpus.json")
    args = parser.parse_args()
    if args.ops:
        recorded_ops(args.out.with_name("corpus_ops.json"))
        return
    names = args.only or [c.name for c in CASES]
    rows = []
    with concurrent.futures.ProcessPoolExecutor(args.jobs, max_tasks_per_child=1) as pool:
        for row in pool.map(one, names):
            rows.append(row)
            print(json.dumps(row)[:600], flush=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
