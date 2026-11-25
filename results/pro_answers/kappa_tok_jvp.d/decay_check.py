"""T1 under decoupled decay (lam = lr wd = 0.1): off the event the held rows only shrink, theta0 (1 - c lam). Per width,
over seeds, the executed loss's a, b and the limit readout's a, b_half, b_full (finite_tok.off_event).
Usage: decay_check.py n seeds K"""
import math, sys, time, torch
sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d")
import finite_tok as FT, limit_tok as L
n, seeds, K = map(int, sys.argv[1:4])
w = 1 / torch.arange(1, K + 1, dtype=L.DT)
law = w / w.sum()
t0 = time.time()
rows = [FT.off_event(n, K, law, L.Arch(), math.sqrt(256 / 3), 0.1, 1e-3, 3000 + s) for s in range(seeds)]
r = {k: torch.tensor([x[k] for x in rows]) for k in rows[0]}
print(n, seeds, K, "  ".join("%s %.4g +- %.2g" % (k, v.mean(), v.std() / seeds ** .5) for k, v in r.items()),
      "| n*mean:", "  ".join("%s %.4g" % (k, n * v.mean()) for k, v in r.items()), round(time.time() - t0), "s", flush=True)
