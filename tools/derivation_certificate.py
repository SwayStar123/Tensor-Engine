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
from pathlib import Path

from tensor_engine import ADAM, certificate, core, derive_for, trace
from tensor_engine.model_zoo import models as M
from tensor_engine.objectives import CROSS_ENTROPY

# blocker classes: (name, pattern of a first-rejection reason)
CLASSES = [
    ("decided read", r"decided by the engine: no core fact checker"),
    ("attained update", r"update as attained"),
    ("attained inputs", r"at their attained parts"),
    ("decided premise", r"decided by the engine \("),
    ("premise not stated", r"not stated"),
    ("frozen read", r"frozen_reads"),
    ("pinned variable", r"reads pinned variable"),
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


def llama_dense():
    from experiments.demos.predictions import TRACE_SEQ, proxy_config
    from experiments.release import arms
    key = arms._engine_key(proxy_config("dense", seq=TRACE_SEQ))
    builder, example = arms._builders(key)
    axes, (batch, tokens) = dict(key[6]), key[7]
    return trace(builder, example, None, {"idx": "BT"}, axes=axes, scale_bases={"batch": batch, "tokens": tokens},
                 objective=CROSS_ENTROPY).graph


def graph(name: str):
    return llama_dense() if name == "llama-dense" else getattr(M, name)()


def classify(verdict: str) -> str:
    return next((name for name, pattern in CLASSES if re.search(pattern, verdict)), "other")


def stating_decided(text: str) -> str:
    """The certificate with the engine's decided premises stated instead (a what-if)."""
    lines = text.split("\n")
    stated = [f"stated {line.split()[1]}" for line in lines if line.startswith("decided ")]
    return "\n".join([line for line in lines if not line.startswith("decided ")] + stated)


def what_if(e: certificate.Emitted, text: str, reads: bool) -> int:
    """Exponents certified in a what-if: ``text`` checked, with the decided reads accepted where ``reads``."""
    answer = core.request(("cert-whatif" if reads else "cert") + "\n" + text)
    if not answer.startswith("ok "):
        raise core.CoreError(answer)
    return sum(line.endswith("certified") or " certified " in line for line in answer.split("\n")[1:])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("llama-dense", *ZOO))
    parser.add_argument("--save", type=Path, help="write each certificate's text there")
    args = parser.parse_args()
    start = time.perf_counter()
    g = graph(args.model)
    print(f"trace {time.perf_counter() - start:.1f} s, {len(g.ops)} ops")
    plain = derive_for(g, ADAM)
    start = time.perf_counter()
    derivation, emitted = certificate.emit(lambda: derive_for(g, ADAM))
    print(f"derive with emission {time.perf_counter() - start:.1f} s")
    print(f"exponents equal to a plain derive's: {derivation.scales == plain.scales}")
    for k, e in enumerate(emitted):
        start = time.perf_counter()
        report = certificate.check(e)
        print(f"solve {k}: certificate {len(e.text.encode())} bytes ({e.text.count(chr(10)) + 1} lines), "
              f"checker {time.perf_counter() - start:.2f} s, graph {e.graph}")
        if args.save:
            args.save.mkdir(parents=True, exist_ok=True)
            (args.save / f"{args.model}.solve{k}.cert").write_text(e.text, encoding="utf-8")
        print(f"rows justified {report.rows[0]}/{report.rows[1]}" if report.rows else "rows: core unavailable")
        verdicts = report.verdicts
        print(f"certified {sum(v == 'certified' for v in verdicts.values())}/{len(verdicts)}")
        for v, verdict in verdicts.items():
            print(f"  {v}: {verdict[:200]}" + (f"  reads {report.reads[v]}" if v in report.reads else ""))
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
