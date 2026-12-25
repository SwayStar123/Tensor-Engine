"""Derive-and-emit on a release replica (its golden trace, `tools.behaviour_dump`), then the core's replay, split by
phase; a running tally goes to stderr every minute, so a run stopped early still reports where its time went.

    python -m experiments.profile.certify deepseek_v41|kimi_k3 [--optimizer adam] [--scope]
"""
from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import os
import pickle
import sys
import threading
import time

import torch

from experiments.frontier_rules import OPTIMIZERS
from experiments.models.frontier import REDUCED
from tensor_engine import certificate, core, derive_for, rule_memo, trace
from tensor_engine.claims import solver_certificates as sc
from tensor_engine.objectives import CROSS_ENTROPY

SECONDS = collections.defaultdict(float)
CALLS = collections.Counter()
OPEN: list[str] = []
START = time.perf_counter()


def timed(owner, attribute, name):
    fn = getattr(owner, attribute)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        OPEN.append(name)
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            SECONDS[name] += time.perf_counter() - start
            CALLS[name] += 1
            OPEN.pop()
    setattr(owner, attribute, wrapper)


def tally(label):
    rows = " ".join(f"{k}={v:.0f}s/{CALLS[k]}" for k, v in sorted(SECONDS.items(), key=lambda kv: -kv[1]))
    print(f"TALLY {label} t={time.perf_counter() - START:.0f}s open={'>'.join(OPEN)} {rows}", file=sys.stderr,
          flush=True)


def heartbeat():
    while True:
        time.sleep(60)
        tally("running")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=("deepseek_v41", "kimi_k3"))
    ap.add_argument("--optimizer", default="adam")
    ap.add_argument("--scope", action="store_true",
                    help="hold one `rule_memo.scope` over everything emit does after the derivation (the what-if)")
    ap.add_argument("--save", help="write each solve's certificate text, as emitted before `redual`, into this folder")
    args = ap.parse_args()
    if args.save:
        redual = certificate.redual

        def saving(emitted, *a, **k):
            os.makedirs(args.save, exist_ok=True)
            with open(os.path.join(args.save, f"{args.model}.pickle"), "wb") as handle:
                pickle.dump(emitted, handle)
            print(f"SAVED {len(emitted)} solves", file=sys.stderr, flush=True)
            raise SystemExit(0)
        certificate.redual = saving
    held = []
    if args.scope:
        capture = sc.capture

        def scoped_capture(*a, **k):
            out = capture(*a, **k)
            held.append(rule_memo.scope())
            held[0].__enter__()
            return out
        sc.capture = scoped_capture
    for attribute, name in (("redual", "emit: redual (re-solve duals; includes its core replay)"),
                            ("check", "core replay (certificate.check)"), ("_bounds", "emit: step bound proofs"),
                            ("_upper_bounds", "emit: upper bounds"), ("_whys", "emit: row justifications"),
                            ("graph_lines", "emit: graph lines"), ("_decisions", "emit: decisions"),
                            ("_premise_lines", "emit: premise lines")):
        timed(certificate, attribute, name)
    timed(sc, "certify", "emit: exact solve certificates (sc.certify)")
    timed(sc, "capture", "derive (inside emit's capture)")
    timed(core, "request", "core request (all, nested in the phases above)")
    threading.Thread(target=heartbeat, daemon=True).start()
    replica = REDUCED[args.model]
    torch.manual_seed(0)
    start = time.perf_counter()
    traced = trace(replica.build, lambda m: (torch.randint(0, 256, (2, replica.seq)),), None, {"idx": "BT"},
                   axes=replica.trace_axes, objective=CROSS_ENTROPY)
    SECONDS["trace"] = time.perf_counter() - start
    opt = OPTIMIZERS[args.optimizer]
    tally("traced")
    start = time.perf_counter()
    _, emitted = certificate.emit(lambda: derive_for(traced.graph, opt))
    if held:
        held.pop().__exit__(None, None, None)
    SECONDS["emit total (derive + certificate)"] = time.perf_counter() - start
    tally("emitted")
    print("SOLVES", len(emitted), "bytes", [len(e.text) for e in emitted],
          "sha", [hashlib.sha256(e.text.encode()).hexdigest()[:12] for e in emitted], file=sys.stderr, flush=True)
    start = time.perf_counter()
    reports = certificate.check(emitted)
    SECONDS["final strict check"] = time.perf_counter() - start
    verdicts = collections.Counter(v for r in reports for v in r.verdicts.values())
    tally("checked")
    print("VERDICTS", verdicts.most_common(5), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
