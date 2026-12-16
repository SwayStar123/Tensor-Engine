"""Powered shipped conformance (23 seeds, gate 0.30/0.25) of the gpt mutants dff_w2 and hd_grows_free (read-only audit).

    flock heavy.lock python audit/conformance_mutants.py [ratios e.g. 1,2,4,8] mutant ..."""
import sys, time
sys.path.insert(0, "audit")
from mut_graphs import gptm, MUTANTS  # noqa: E402
from tensor_engine import ADAM, validate  # noqa: E402

ROWS = {"dff_w2": [("forward", "W_down0"), ("forward", "W_down1"), ("delta", "W_down0"), ("delta", "W_down1"),
                   ("update", "W_down0"), ("update", "W_down1"), ("update", "W_up0"), ("update", "W_up1"),
                   ("delta", "act0"), ("delta", "act1")],
        "hd_grows_free": [("forward", "scores0"), ("forward", "scores1"), ("delta", "scores0"), ("delta", "scores1"),
                          ("delta", "probs0"), ("delta", "probs1"), ("update", "W_q0"), ("update", "W_k0")]}
BASES = {"dff_w2": {"vocab": 64, "ctx": 8, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 32},
         "hd_grows_free": {"vocab": 64, "ctx": 8, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}}
ratios = tuple(int(x) for x in sys.argv[1].split(","))
for name in sys.argv[2:]:
    t = time.time()
    seeds = validate.powered_seeds(18)
    cs = validate.conformance(gptm(**MUTANTS[name]), ADAM, "width", ratios=ratios, base=BASES[name], base_depth={},
                              batch=1, seq=8, gradient_scale="init", seeds=seeds)
    print(f"##### {name} ratios {ratios} seeds {seeds} {time.time()-t:.0f}s checks {len(cs)}", flush=True)
    nt = validate.n_tests(cs)
    for al in (0.30, 0.25):
        f, u = validate.gate(cs, al)
        print(f"GATE {name} allowance {al}: failing {len(f)} unresolved {len(u)}")
        for s in f: print("  FAIL", s[:400])
        for s in u: print("  UNRES", s[:250])
    print("undetermined", sum(1 for c in cs if getattr(c, "undetermined", None)),
          "refuted", sum(1 for c in cs if getattr(c, "refuted", None)))
    for q, n in ROWS[name]:
        for c in cs:
            if (c.quantity, c.name) == (q, n):
                lo, hi = c.band(0.3)
                bad = c.failure(0.3, validate.ERROR_RATE / nt)
                print(f"ROW {q:7s}{n:9s} exp {c.engine:+.2f} meas {c.measured:+.3f}±{c.se:.3f} band[{lo:+.2f},{hi:+.2f}] "
                      f"{'FAIL' if bad else 'pass'} undet={getattr(c,'undetermined',None)} refuted={getattr(c,'refuted',None)}")
