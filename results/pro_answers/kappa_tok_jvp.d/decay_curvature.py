"""The on-event loss curvature under decoupled decay: check_ab's replica (held 15 = step 3) at width n, per seed,
lam = 0 and lam = 0.1 on the same seeds. b_loss = b - g2 with g2 = sum_c (pi_c - 1/K) fddot_c (`finite_tok.ab`); the
engine's b is the Gauss-Newton b. Scale-invariant prediction: g2 difference = 2 lam a.
Usage: decay_curvature.py n seeds | decay_curvature.py h (g2's step-size check, n = 64, seed 2000, lam 0.1)"""
import math, sys, time, torch
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import finite_tok as FT, limit_tok as L
P, K = 32, 50304
w = 1 / torch.arange(1, K + 1, dtype=L.DT)
law = w / w.sum()
y = torch.multinomial(law, P, True, generator=torch.Generator().manual_seed(5))
held = 100 + torch.arange(P)
held[15] = 3
rep = L.Replica(torch.arange(P)[None], y[None], held)
omega, eps, n_base = math.sqrt(256 / 3), 1e-8, 256


def ms(v):
    return "%.4g +- %.2g" % (v.mean(), v.std() / math.sqrt(len(v)))


if sys.argv[1] == "h":
    for h in (1e-3, 1e-4, 1e-5):
        FT.second.__defaults__ = (h,)
        print(f"h {h:g}: g2 {FT.ab(rep, law, 64, L.Arch(), omega, 1.0, eps * n_base / 64, 0.1, 2000)['g2']:.10g}")
    sys.exit()
n, seeds = map(int, sys.argv[1:3])
t0 = time.time()
r = {lam: [FT.ab(rep, law, n, L.Arch(), omega, 1.0, eps * n_base / n, lam, 2000 + s) for s in range(seeds)]
     for lam in (0.0, 0.1)}
r = {lam: {k: torch.tensor([x[k] for x in rows]) for k in rows[0]} for lam, rows in r.items()}
for lam, d in r.items():
    print(f"n {n} lam {lam} seeds {seeds}: a {ms(d['a'])}  g2 {ms(d['g2'])}  b_half {ms(d['b_half'])}  "
          f"b_loss = b_half - g2 {ms(d['b_half'] - d['g2'])}  g2 / (2 lam a) {d['g2'].mean() / (2 * lam * d['a'].mean()) if lam else float('nan'):.4g}")
d0, d1 = r[0.0], r[0.1]
print(f"n {n} paired lam 0.1 - 0: g2 {ms(d1['g2'] - d0['g2'])}  2 lam a {ms(0.2 * d1['a'])}  "
      f"b_half {ms(d1['b_half'] - d0['b_half'])}  ({time.time() - t0:.0f} s)", flush=True)
torch.save(r, HERE / f"decay_curvature_{n}_{seeds}.pt")
