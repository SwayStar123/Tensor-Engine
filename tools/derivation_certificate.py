"""Certify a model's derivation under Adam (`tensor_engine.certificate`) and report: rows justified, the solved
exponents certified, the first blockers by class, and what-ifs (never verdicts): the coverage with the engine's decided
premises stated, with the decided reads accepted (the core's `cert-whatif`), and with both.

    python tools/derivation_certificate.py <model> [--save <dir>]

Models: `llama-dense` (the dense Llama release proxy, as `experiments.release.arms` traces it) and the model zoo's
`ZOO`."""
from __future__ import annotations

import argparse
import re
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from tensor_engine import ADAM, certificate, derive_for
from tensor_engine.model_zoo import models as M

# blocker classes: (name, pattern of a first-rejection reason)
CLASSES = [
    ("recipe row left out", r"violates a row the recipe imposes"),
    ("recipe rows not rebuilt", r"the recipe's rows are not rebuilt"),
    ("decided read", r"decided by the engine: no core fact checker"),
    ("attained update", r"update as attained"),
    ("attained inputs", r"at their attained parts"),
    ("decided premise", r"decided by the engine \("),
    ("premise not stated", r"not stated"),
    ("frozen read", r"frozen_reads"),
    ("pinned variable", r"reads pinned variable"),
    ("pinned exponent", r"pinned to a previous solve"),
    ("union piece", r"union piece"),
    ("desideratum not rebuilt", r"desideratum"),
    ("unbound unknown", r"not read at its forward variable|not its change variable|the parameter's|reads another|"
                        r"parameter scales"),
    ("symbolic branch", r"compares an unknown"),
    ("replay mismatch", r"no replayed term"),
    ("x* infeasible", r"x\* violates"),
    ("LP", r"LP certificate does not check"),
]
ZOO = ("mlp", "lookup_mlp", "prenorm_mlp_stack", "transformer", "gpt", "deep_transformer", "attention_block")


def plain(name: str):
    """The model's derivation without emission."""
    if name == "llama-dense":
        from experiments.demos.predictions import TRACE_SEQ, proxy_config
        from experiments.release import arms
        return arms.derived(proxy_config("dense", seq=TRACE_SEQ))[1]
    return derive_for(getattr(M, name)(), ADAM)


def classify(verdict: str) -> str:
    return next((name for name, pattern in CLASSES if re.search(pattern, verdict)), "other")


def stating_decided(text: str) -> str:
    """The certificate with the engine's decided premises stated instead (a what-if)."""
    lines = text.split("\n")
    stated = [f"stated {line.split()[1]}" for line in lines if line.startswith("decided ")]
    return "\n".join([line for line in lines if not line.startswith("decided ")] + stated)


def what_if(e: certificate.Emitted, text: str, reads: bool) -> int:
    """Exponents certified in a what-if: ``text`` checked as bound lines, with the decided reads accepted where
    ``reads``."""
    bound = certificate.digest([line for line in text.split("\n") if line.startswith(certificate.BOUND)])
    report = certificate.check(replace(e, text=text, bound_digest=bound), what_if=reads)
    return sum(v == "certified" for v in report.verdicts.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("llama-dense", *ZOO))
    parser.add_argument("--save", type=Path, help="write each certificate's text there")
    args = parser.parse_args()
    start = time.perf_counter()
    base = plain(args.model)
    g = base.graph
    print(f"trace and derive {time.perf_counter() - start:.1f} s, {len(g.ops)} ops")
    start = time.perf_counter()
    derivation, emitted = certificate.emit(lambda: derive_for(g, ADAM))
    print(f"derive with emission {time.perf_counter() - start:.1f} s")
    print(f"exponents equal to a plain derive's: {derivation.scales == base.scales}")
    for k, e in enumerate(emitted):
        start = time.perf_counter()
        report = certificate.check(e)
        print(f"solve {k}: certificate {len(e.text.encode())} bytes ({e.text.count(chr(10)) + 1} lines), "
              f"checker {time.perf_counter() - start:.2f} s, bound digest {e.bound_digest}")
        if args.save:
            args.save.mkdir(parents=True, exist_ok=True)
            (args.save / f"{args.model}.solve{k}.cert").write_text(e.text, encoding="utf-8")
        print(f"rows justified {report.rows[0]}/{report.rows[1]}" if report.rows else "rows: core unavailable")
        verdicts = report.verdicts
        print(f"certified {sum(v == 'certified' for v in verdicts.values())}/{len(verdicts)}")
        for v, verdict in verdicts.items():
            reads = f"  reads {report.reads[v]}, {'fragment' if report.fragment[v] else 'syntactic'}" \
                if v in report.reads else ""
            print(f"  {v}: {verdict[:200]}{reads}")
        print("first blockers:")
        for name, n in Counter(classify(v) for v in verdicts.values() if v != "certified").most_common():
            print(f"  {n:3d}  {name}")
        if report.rows:
            print("what-ifs (not verdicts), certified:")
            print(f"  decided premises stated: {what_if(e, stating_decided(e.text), False)}")
            print(f"  decided reads accepted: {what_if(e, e.text, True)}")
            print(f"  both: {what_if(e, stating_decided(e.text), True)}")


if __name__ == "__main__":
    main()
