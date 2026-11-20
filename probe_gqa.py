"""Probe: the gqa_fixed_kv / two_heads_detached selected TP rows that are not (agree, agree)."""
from tensor_engine import Assumptions
from tests import propagation_cases as P

for name in ("gqa_fixed_kv", "two_heads_detached"):
    case = {c.name: c for c in P.CASES}[name]
    sizes = {"virtual": 64, "sample": 256} if "stream" in case.base_depth else {}
    reports = []
    P.tp_rows(case, "sgd", Assumptions(**case.assumptions), robust=0,
              inspect_rows=lambda selected, full: reports.append((selected, full)), **sizes)
    ((selected, full),) = reports
    odd = [r for r in selected if (r.kind, r.verdict) != ("agree", "agree")]
    print(name, "selected", len(selected), "not agree/agree", len(odd), flush=True)
    for r in odd:
        print("  ", repr((r.quantity, r.name, r.step, r.kind, r.verdict, r.note)), flush=True)
