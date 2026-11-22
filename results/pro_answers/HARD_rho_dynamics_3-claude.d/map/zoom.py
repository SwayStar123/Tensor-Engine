"""Zoom on each seed's steepest native grid step: python zoom.py case n seeds(a-b) halfwidth step  -> out/Zoom.jsonl"""
import json, glob, sys, os
import numpy as np, torch, sim
case, n, seeds, hw, step = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
T, eta, L = {"A": (5, 0.3, 16), "E": (20, 0.3, 32)}[case]
rows = [json.loads(l) for f in sorted(glob.glob("out/p[0-9].jsonl")) for l in open(f)]
a, b = map(int, seeds.split("-"))
fh = open("out/Zoom.jsonl", "a")
for seed in range(a, b + 1):
    rs = sorted((r for r in rows if (r["case"], r["n"], r["opt"], r["seed"]) == (case, n, "sign", seed)), key=lambda r: r["rho_in"])
    lj = np.log([r["J"] for r in rs])
    i = int(np.argmax(np.abs(np.diff(lj))))
    mid = (rs[i]["rho_in"] + rs[i + 1]["rho_in"]) / 2
    pr = {"big": torch.randn(512, 32, generator=torch.Generator().manual_seed(88_000 + seed), dtype=sim.DT)}
    for r in np.arange(max(mid - hw, 0), mid + hw + 1e-9, step):
        o = sim.run(n, L, eta, T, seed, [float(r)], probes=pr)
        fh.write(json.dumps(dict(case=case, n=n, seed=seed, mid=mid, native=rs[i + 1]["rho_in"] - rs[i]["rho_in"], rho_in=float(r), c=o["c"][0], J=o["J_big"][0],
                                 Jtr=o["J_train"][0], loss=[v[0] for v in o["loss"]], agree=[v[0] for v in o["agree"]], fbar=[v[0] for v in o["fbar"]])) + "\n")
    fh.flush()
    print(case, n, seed, mid, flush=True)
