"""a, b of one B = 1 replica (check_grams' pattern: held 15 = step 3; step targets Zipf over K = 50304, seed 5) in the
limit (from grams_limit_4096_*.pt) and at finite width (finite_tok.ab, limit readout), with decay lam = 0.1 and 0.
Usage: check_ab.py n seeds lam (finite) | check_ab.py cond n seeds (readout integrated) | check_ab.py limit"""
import math, sys, time, torch
sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d")
import limit_tok as L
HERE = "/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d"
P, K = 32, 50304
w = 1 / torch.arange(1, K + 1, dtype=L.DT)
law = w / w.sum()
y = torch.multinomial(law, P, True, generator=torch.Generator().manual_seed(5))
step = torch.arange(P)[None]
held = 100 + torch.arange(P)
held[15] = 3
rep = L.Replica(step, y[None], held)
omega, eta, eps, n_base = math.sqrt(256 / 3), 1.0, 1e-8, 256
sigma_o = omega / n_base
if sys.argv[1] == "limit":
    labels = torch.unique(y)
    for f in sorted(__import__("glob").glob(f"{HERE}/grams_limit_4096_*.pt")):
        F = torch.load(f)
        t = F[64:, 64:]
        x, vp, e, h = L.contribution(t[P:, :P], t[:P, :P], y, labels, K, eta, omega, eps, sigma_o, P)
        print(f.split("/")[-1], "a %.6g b %.6g" % L.gain_curvature(x, law, labels), "V' %.5g e %.3g h/sqrt(2/pi) %.6f"
              % (vp, e, h / math.sqrt(2 / math.pi)))
elif sys.argv[1] == "cond":
    import finite_tok as FT
    n, seeds = int(sys.argv[2]), int(sys.argv[3])
    t0 = time.time()
    rows = [FT.conditional(rep, law, n, L.Arch(), omega, eta, eps * n_base / n, 2000 + s) for s in range(seeds)]
    r = {k: torch.tensor([x[k] for x in rows]) for k in rows[0]}
    print("cond", n, seeds, {k: "%.6g +- %.2g" % (v.mean(), v.std() / seeds ** .5) for k, v in r.items()},
          round(time.time() - t0), "s")
    torch.save(r, f"{HERE}/ab_cond_{n}_{seeds}.pt")
else:
    import finite_tok as FT
    n, seeds, lam = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    t0 = time.time()
    rows = [FT.ab(rep, law, n, L.Arch(), omega, eta, eps * n_base / n, lam, 2000 + s) for s in range(seeds)]
    r = {k: torch.tensor([x[k] for x in rows]) for k in rows[0]}
    print(n, seeds, lam, {k: "%.6g +- %.2g" % (v.mean(), v.std() / seeds ** .5) for k, v in r.items()},
          round(time.time() - t0), "s")
    torch.save(r, f"{HERE}/ab_finite_{n}_{seeds}_{lam}.pt")
