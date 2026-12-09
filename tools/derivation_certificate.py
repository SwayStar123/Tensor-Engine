"""Certify a model's derivation (`tensor_engine.certificate`) and report: rows justified, the solved exponents
certified, the first blockers, the coverage each blocker class alone withholds, and the costs.

    python tools/derivation_certificate.py llama-dense [--save <dir>]

Models: `llama-dense` (the dense Llama release proxy under Adam, as `experiments.release.arms` traces it)."""
from __future__ import annotations

import argparse
import re
import time
from collections import Counter
from pathlib import Path

from tensor_engine import ADAM, certificate, derive_for, trace
from tensor_engine.objectives import CROSS_ENTROPY

# blocker classes: (name, pattern of a first-rejection reason, how a what-if lifts its rows / premises)
CLASSES = [
    ("fact decided in Python", r"decided by the engine"),
    ("frozen read", r"frozen_reads"),
    ("union piece", r"union piece"),
    ("symbolic branch", r"compares an unknown"),
    ("premise not stated", r"not stated"),
    ("replay mismatch", r"no replayed term"),
    ("LP", r"LP certificate does not check"),
]


def llama_dense():
    from experiments.demos.predictions import TRACE_SEQ, proxy_config
    from experiments.release import arms
    key = arms._engine_key(proxy_config("dense", seq=TRACE_SEQ))
    builder, example = arms._builders(key)
    axes, (batch, tokens) = dict(key[6]), key[7]
    return trace(builder, example, None, {"idx": "BT"}, axes=axes, scale_bases={"batch": batch, "tokens": tokens},
                 objective=CROSS_ENTROPY).graph


MODELS = {"llama-dense": llama_dense}


def classify(verdict: str) -> str:
    return next((name for name, pattern in CLASSES if re.search(pattern, verdict)), "other")


def lifted(text: str, name: str) -> str:
    """The certificate with one blocker class's rows justified by a what-if premise (decided premises: stated)."""
    lines = text.split("\n")
    if name == "fact decided in Python":
        return "\n".join(lines + [f"stated {line.split()[1]}" for line in lines if line.startswith("decided ")])
    pattern = {"frozen read": "frozen_reads", "union piece": "union%20piece"}[name]
    out = ["why premise what-if" if line.startswith("why none ") and pattern in line else line for line in lines]
    return "\n".join(out + ["stated what-if"])


def coverage(report: dict) -> int:
    return sum(v == "certified" for v in report.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=sorted(MODELS))
    parser.add_argument("--save", type=Path, help="write each certificate's text there")
    args = parser.parse_args()
    start = time.perf_counter()
    graph = MODELS[args.model]()
    print(f"trace {time.perf_counter() - start:.1f} s, {len(graph.ops)} ops")
    start = time.perf_counter()
    plain = derive_for(graph, ADAM)
    derive = time.perf_counter() - start
    derivation, emitted = certificate.emit(lambda: derive_for(graph, ADAM))
    print(f"derive {derive:.1f} s; derive with emission {sum(e.seconds for e in emitted):.1f} s")
    print(f"exponents equal to a plain derive's: {derivation.scales == plain.scales}")
    for k, e in enumerate(emitted):
        start = time.perf_counter()
        report = certificate.check(e)
        print(f"solve {k}: certificate {len(e.text.encode())} bytes ({e.text.count(chr(10)) + 1} lines), "
              f"checker {time.perf_counter() - start:.2f} s")
        if args.save:
            args.save.mkdir(parents=True, exist_ok=True)
            (args.save / f"solve{k}.cert").write_text(e.text, encoding="utf-8")
        if e.justified:
            print(f"rows justified {e.justified[0]}/{e.justified[1]}")
        print(f"certified {coverage(report)}/{len(report)}")
        for v, verdict in report.items():
            print(f"  {v}: {verdict[:160]}")
        print("first blockers:")
        for name, n in Counter(classify(v) for v in report.values() if v != "certified").most_common():
            print(f"  {n:3d}  {name}")
        print("certified with one class lifted (a what-if premise):")
        for name in ("fact decided in Python", "frozen read", "union piece"):
            print(f"  {name}: {coverage(certificate.check(certificate.Emitted(lifted(e.text, name), e.variables)))}")
        everything = e.text
        for name in ("fact decided in Python", "frozen read", "union piece"):
            everything = lifted(everything, name)
        rest = certificate.check(certificate.Emitted(everything, e.variables))
        print(f"  all three: {coverage(rest)}; then first blockers:")
        for reason, n in Counter(v for v in rest.values() if v != "certified").most_common():
            print(f"  {n:3d}  {reason[:160]}")


if __name__ == "__main__":
    main()
