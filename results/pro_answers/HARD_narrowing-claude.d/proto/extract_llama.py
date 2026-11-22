"""Capture the certified solves of the Llama dense release derivation (vocab reduced to fit memory) as data/Llama.json."""
import json, sys, time, os
from fractions import Fraction
from dataclasses import replace
sys.path.insert(0, "/home/user/Tensor-Engine")
import torch
torch.set_num_threads(1)
from tensor_engine.claims.solver_certificates import capture, certify
from experiments.demos.predictions import TRACE_SEQ, proxy_config
from experiments.release import arms
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
q = lambda x: str(Fraction(x))
row = lambda r: [{str(i): q(c) for i, c in r[0].items()}, q(r[1])]
cfg = replace(proxy_config("dense", seq=TRACE_SEQ), vocab=int(sys.argv[1]))
t = time.time()
calls = capture(lambda: arms.derived(cfg))
print("captured", len(calls), "calls", round(time.time() - t, 1), "s", flush=True)
out = []
for k, call in enumerate(calls):
    t = time.time()
    try:
        cert = certify(call, f"lp{k}")
    except Exception as e:
        print(k, "certify failed", type(e).__name__, str(e)[:200], flush=True)
        continue
    out.append(dict(name="LlamaDense", solve=k, description=f"arms.derived(proxy dense, vocab={sys.argv[1]})", axis=str(call.axis),
                    enforced=call.enforced, requested=len(call.requested), names=cert.names, whys=cert.whys,
                    rows=[row(r) for r in cert.rows], base_row_count=cert.base_row_count, n_engine_rows=len(call.rows),
                    pins={str(i): q(v) for i, v in cert.pin_values.items()}, order=cert.order, objectives=cert.objectives,
                    point=[q(v) for v in cert.point], steps=[[t_, {str(i): q(c) for i, c in y.items()}] for t_, y in cert.steps],
                    disjunctions=[[row(r) for r in alts] for alts in cert.disjunctions], disjunction_whys=cert.disjunction_whys,
                    levels=[q(l) for l in cert.levels], frozen=cert.frozen, loss=cert.loss, lex=[], pivots=[]))
    print(k, call.axis, "vars", len(cert.names), "rows", len(cert.rows), "base", cert.base_row_count, "disj", [len(a) for a in cert.disjunctions],
          "order", len(cert.order), "pins", len(cert.pin_values), "enforced", call.enforced, round(time.time() - t, 1), "s", flush=True)
json.dump(out, open(os.path.join(OUT, "LlamaDense.json"), "w"))
