"""Whether holding `rule_memo.scope` over `certificate.emit`'s post-derivation work leaves the certificate text unchanged,
and what it saves, on small models (`tools/derivation_certificate.py`'s).

    python -m experiments.profile.scope_equivalence MODEL...
"""
from __future__ import annotations

import sys
import time

from tensor_engine import certificate, rule_memo
from tensor_engine.claims import solver_certificates as sc
from tools.derivation_certificate import plain


def emit(graph, scoped: bool):
    from tensor_engine import ADAM, derive_for
    capture, held = sc.capture, []
    if scoped:
        def scoped_capture(*args, **kwargs):
            out = capture(*args, **kwargs)
            held.append(rule_memo.scope())
            held[0].__enter__()
            return out
        sc.capture = scoped_capture
    start = time.perf_counter()
    try:
        emitted = certificate.emit(lambda: derive_for(graph, ADAM))[1]
    finally:
        sc.capture = capture
        if held:
            held[0].__exit__(None, None, None)
    return [e.text for e in emitted], time.perf_counter() - start


def main() -> None:
    for name in sys.argv[1:]:
        base, before = emit(plain(name).graph, False)
        scoped, after = emit(plain(name).graph, True)
        print(f"{name}: identical={base == scoped} derive+emit {before:.1f} s -> {after:.1f} s", flush=True)


if __name__ == "__main__":
    main()
