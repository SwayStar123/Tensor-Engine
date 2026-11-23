import sys, numpy as np, g1
name, mode = sys.argv[1], sys.argv[2]
p = g1.law(name); V = len(p); m = 8
octs = np.arange(-10, -1.9, 0.5)
print("oct  ", " ".join(f"{o:6.1f}" for o in octs))
for n in (64, 128, 256, 512):
    ll = 0
    for sd in range(2):
        E0 = np.random.default_rng(sd).standard_normal((V, 512)); W0 = np.random.default_rng(40000+sd).standard_normal((m, 512)); A = np.random.default_rng(20000+sd).standard_normal((m, V))
        with np.errstate(all="ignore"):
            ll = ll + g1.losses(p, A, E0, W0, n, sd, octs, mode, 128, 64, 1.0) / 2
    print(f"n={n:4d}", " ".join(f"{v:6.3f}" if v < 99 else "   inf" for v in ll), flush=True)
