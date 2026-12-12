"""Certify a model's derivation under Adam (`tensor_engine.certificate`) and report: rows justified, the solved
exponents certified, the first blockers by class, and a what-if (never a verdict): the coverage with blocker families
accepted (the core's `cert-whatif`; `decided`: the engine's decisions; `tools/cert_whatif.py` searches them).

    python tools/derivation_certificate.py <model> [--save <dir>] [--accept <family>|...]

Models: `llama-dense` (the dense Llama release proxy, as `experiments.release.arms` traces it) and the model zoo's
`ZOO`."""
from __future__ import annotations

import argparse
import re
import time
from collections import Counter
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
    ("pinned exponent", r"pinned:"),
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


def checked(emitted: list[certificate.Emitted], accept: frozenset) -> list[certificate.Report]:
    """Check a derivation with duals re-solved over the rows and pins the what-if accepts."""
    return certificate.check(certificate.redual(emitted, accept) if accept else emitted, accept)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("llama-dense", *ZOO))
    parser.add_argument("--save", type=Path, help="write the chain there")
    parser.add_argument("--accept", default="decided", help="the families the what-if accepts, |-separated")
    args = parser.parse_args()
    start = time.perf_counter()
    base = plain(args.model)
    g = base.graph
    print(f"trace and derive {time.perf_counter() - start:.1f} s, {len(g.ops)} ops")
    start = time.perf_counter()
    derivation, emitted = certificate.emit(lambda: derive_for(g, ADAM))
    print(f"derive with emission {time.perf_counter() - start:.1f} s")
    print(f"exponents equal to a plain derive's: {derivation.scales == base.scales}")
    start = time.perf_counter()
    reports = certificate.check(emitted)
    print(f"checker {time.perf_counter() - start:.2f} s")
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        text = "\nsolve\n".join(e.text for e in emitted)
        (args.save / f"{args.model}.cert").write_text(text, encoding="utf-8")
    alternatives = checked(emitted, frozenset(args.accept.split("|")))
    for k, (e, report) in enumerate(zip(emitted, reports)):
        print(f"solve {k}: certificate {len(e.text.encode())} bytes, bound digest {e.bound_digest}")
        print(f"rows justified {report.rows[0]}/{report.rows[1]}" if report.rows else "rows: core unavailable")
        verdicts = report.verdicts
        print(f"certified {sum(v == 'certified' for v in verdicts.values())}/{len(verdicts)}")
        for v, verdict in verdicts.items():
            reads = f"  reads {report.reads[v]}, {'fragment' if report.fragment[v] else 'syntactic'}" \
                if v in report.reads else ""
            if report.pins.get(v):
                reads += "  holding " + ", ".join(map(str, report.pins[v]))
            if v in report.justified:
                reads = f"  {report.justified[v]}"
            print(f"  {v}: {verdict[:200]}{reads}")
        print("first blockers:")
        for name, n in Counter(classify(v) for v in verdicts.values() if v != "certified").most_common():
            print(f"  {n:3d}  {name}")
        if report.rows:
            certified = sum(v == "certified" for v in alternatives[k].verdicts.values())
            print(f"what-if (not a verdict) accepting {args.accept}: certified {certified}")


if __name__ == "__main__":
    main()
