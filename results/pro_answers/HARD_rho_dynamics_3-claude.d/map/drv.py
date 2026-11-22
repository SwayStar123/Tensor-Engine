"""python drv.py OUT job [job ...]; job = case:n:opt:e0:seeds:lo:hi:step   (seeds a-b). One row per grid point."""
import json, sys, time
import numpy as np, torch, sim
CASES = {"A": (5, 0.3, 16), "E": (20, 0.3, 32)}
for a in sys.argv[2:]:      # extra cells for the (eta, T) scan: S_eta_T
    k = a.split(":")[0]
    if k.startswith("S_"):
        _, e, T = k.split("_")
        CASES[k] = (int(T), float(e), 16)
fh = open(sys.argv[1], "a")
t0 = time.time()
for job in sys.argv[2:]:
    case, n, opt, e0, seeds, lo, hi, step = job.split(":")
    T, eta, L = CASES[case]
    a, b = map(int, seeds.split("-"))
    grid = np.arange(float(lo), float(hi) + 1e-9, float(step))
    for seed in range(a, b + 1):
        import os
        pr = {"big": torch.randn(512, 32, generator=torch.Generator().manual_seed(88_000 + seed), dtype=sim.DT),
              "p2k": torch.randn(2048, 32, generator=torch.Generator().manual_seed(99_000 + seed), dtype=sim.DT)}
        if os.environ.get("NO2K"):
            pr["p2k"] = pr["big"]
        for r in grid:
            o = sim.run(int(n), L, eta, T, seed, [float(r)], opt=opt, e0=float(e0), probes=pr)
            row = dict(case=case, n=int(n), opt=opt, e0=float(e0), seed=seed, rho_in=round(float(r), 6), c=o["c"][0],
                       J=o["J_big"][0], J2k=o["J_p2k"][0], Jtr=o["J_train"][0],
                       loss=[v[0] for v in o["loss"]], alpha=[v[0] for v in o["alpha"]], xi=[v[0] for v in o["xi"]],
                       agree=[v[0] for v in o["agree"]])
            fh.write(json.dumps(row) + "\n")
        fh.flush()
        print(job, seed, round(time.time() - t0), flush=True)
