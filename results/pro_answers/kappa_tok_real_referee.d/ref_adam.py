"""End to end at width n (finite_tok.ab, decay 0): the actual Adam first step psi_eps(G) on the SUMMED autograd gradient
of every tok row (all ids at once, one physical update), fdot by one JVP of the held row along it, a and b_half from a
sampled limit readout. Seed means against joint.ab on the referee replica. Usage: ref_adam.py n seeds"""
import sys, time, torch
sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_real_referee.d")
from common import *
import finite_tok as FT
torch.set_num_threads(1)
HERE = "/home/user/wt-tok/results/pro_answers/kappa_tok_real_referee.d"
n, seeds = map(int, sys.argv[1:3])
ref = [torch.load(f"{HERE}/joint_{s}.pt", weights_only=False) for s in (1, 2)]
ra, rb = sum(r["a"] for r in ref) / 2, sum(r["b"] for r in ref) / 2
rep = L.Replica(step, Y, held)
t0 = time.time()
rows = [FT.ab(rep, LAW, n, L.Arch(), OMEGA, ETA, EPS * NB / n, 0.0, 9000 + s) for s in range(seeds)]
r = {k: torch.tensor([x[k] for x in rows]) for k in rows[0]}
m = {k: (float(v.mean()), float(v.std() / seeds ** .5)) for k, v in r.items()}
print(f"n {n} seeds {seeds} ({time.time() - t0:.0f} s): a {m['a'][0]:.5g} +- {m['a'][1] / m['a'][0]:.1%} "
      f"({m['a'][0] / ra - 1:+.2%} vs joint {ra:.5g}); b_half {m['b_half'][0]:.5g} +- {m['b_half'][1] / m['b_half'][0]:.1%} "
      f"({m['b_half'][0] / rb - 1:+.2%} vs joint {rb:.5g}); b_full {m['b_full'][0]:.5g}", flush=True)
torch.save(r, f"{HERE}/adam_{n}_{seeds}.pt")
