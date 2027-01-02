"""Prototype measurement: the monomial algebra's hot operations, Python vs Lean (List model and dense form).

python bench_algebra.py <case>  (small | hf): records the `_combine` / `_powers_le` calls a derivation makes, then
times them in Python (raw, lru-cached as shipped) and in the core (one batched call), outputs asserted equal."""
import os
import sys
import time
from fractions import Fraction

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402

torch.set_num_threads(1)

from tensor_engine import core, derive_for, exponents  # noqa: E402
from tensor_engine.exponents import Mono  # noqa: E402

LIMIT = 200_000


def record(case):
    import run_case
    graph, opt = getattr(run_case, case)()
    calls = []
    combine, powers_le = exponents._combine, exponents._powers_le

    def rec_combine(a, b, sign):
        if len(calls) < LIMIT:
            calls.append(("add" if sign > 0 else "sub", a, b))
        return combine(a, b, sign)

    def rec_le(a, b):
        if len(calls) < LIMIT:
            calls.append(("le", a, b))
        return powers_le(a, b)

    exponents._combine, exponents._powers_le = rec_combine, rec_le
    try:
        derive_for(graph, opt)
    finally:
        exponents._combine, exponents._powers_le = combine, powers_le
    return calls


def text(powers) -> str:
    return ",".join(f"{a}:{p.numerator}/{p.denominator}" for a, p in powers) or "1"


def shown(r) -> str:
    if isinstance(r, bool):
        return "true" if r else "false"
    return ",".join(f"{a}:{p.numerator}" if p.denominator == 1 else f"{a}:{p.numerator}/{p.denominator}"
                    for a, p in r._powers) or "1"


def py_run(calls, raw: bool):
    combine = exponents._combine.__wrapped__ if raw else exponents._combine
    le = exponents._powers_le
    out = []
    for op, a, b in calls:
        out.append(le(a, b) if op == "le" else combine(a, b, 1 if op == "add" else -1))
    return out


def best(f, n=3):
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        f()
        times.append(time.perf_counter() - t0)
    return min(times)


def main(case):
    calls = [c for c in record(case) if all(":" not in ax and "," not in ax and " " not in ax
                                          for ax, _ in c[1] + c[2])]
    distinct = list(dict.fromkeys(calls))
    n = len(calls)
    lines = "\n".join(f"{op} {text(a)} {text(b)}" for op, a, b in calls)
    # exactness: every result in both Lean forms equals Python's
    check = core.request(f"algebra-bench\ncheck\n1\n{lines}")
    assert check.startswith("ok "), check[:200]
    expected = [shown(r) for r in py_run(calls, raw=True)]
    for got, want in zip(check[3:].split("\n"), expected):
        lst, dense, sparse = got.split(" ")
        assert lst == want and dense == want and sparse == want, (lst, dense, sparse, want)
    axes = sorted({ax for _, a, b in calls for ax, _ in a + b})
    ops = {o: sum(1 for c in calls if c[0] == o) for o in ("add", "sub", "le")}
    print(f"{case}: {n} recorded calls ({len(distinct)} distinct), ops {ops}, axes {axes}; Lean results exact")
    exponents._combine.cache_clear()
    py_raw = best(lambda: py_run(calls, raw=True))
    exponents._combine.cache_clear()
    py_run(calls, raw=False)
    py_cached = best(lambda: py_run(calls, raw=False))      # as shipped: lru_cache hits after the first pass
    k = 20
    res = {}
    for mode in ("list", "dense", "sparse"):
        t1 = best(lambda: core.request(f"algebra-bench\n{mode}\n1\n{lines}"))
        tk = best(lambda: core.request(f"algebra-bench\n{mode}\n{k + 1}\n{lines}"))
        res[mode] = ((tk - t1) / k, t1)
    parse_only = res["list"][1] - res["list"][0]
    # one core call per operation (the current protocol's granularity), on a sample
    sample = calls[:5000]
    per_call = best(lambda: [core.request(f"algebra-bench\nsparse\n1\n{op} {text(a)} {text(b)}")
                             for op, a, b in sample], 1) / len(sample)
    ns = 1e9 / n
    print(f"per op: python raw {py_raw * ns:.0f} ns, python lru-cached {py_cached * ns:.0f} ns, "
          f"lean List-Exp {res['list'][0] * ns:.0f} ns, lean dense {res['dense'][0] * ns:.0f} ns, "
          f"lean sparse flat {res['sparse'][0] * ns:.0f} ns, "
          f"text-protocol parse {parse_only * ns:.0f} ns/op (batched), one core call per op {per_call * 1e9:.0f} ns")
    print(f"speedup vs python raw: List {py_raw / res['list'][0]:.1f}x, dense {py_raw / res['dense'][0]:.1f}x, "
          f"sparse {py_raw / res['sparse'][0]:.1f}x; vs lru-cached: List {py_cached / res['list'][0]:.1f}x, "
          f"sparse {py_cached / res['sparse'][0]:.1f}x")


if __name__ == "__main__":
    main(sys.argv[1])
