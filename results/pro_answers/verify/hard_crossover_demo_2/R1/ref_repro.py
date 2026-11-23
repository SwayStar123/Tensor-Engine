"""NSR prediction of the round-1 referee toys' optimum drift (REF_T2 toy_scan*.out), from feature draws independent of
the referee's. Usage: python ref_repro.py"""
import numpy as np
import core

CASES = [
    ("gaussA", dict(V=128, p=np.full(128, 1 / 128), m=16), [128, 256, 512, 1024, 2048], 64, 128,
     {"adam": [2.603, 1.440, 0.581, 0.134, -0.104], "sgd": [5.417, 4.141, 3.271, 2.802, 2.576]}),
    ("gaussA T=512", dict(V=128, p=np.full(128, 1 / 128), m=16), [256, 512, 1024, 2048], 64, 512,
     {"adam": None, "sgd": None}),
    ("teacher", dict(V=1024, p=core.zipf(1024), m=16, target="teacher"), [64, 128, 256, 512, 1024], 256, 128,
     {"adam": [-0.715, 0.160, 1.175, 1.897, 2.212], "sgd": [2.562, 3.716, 4.799, np.nan, np.nan]}),
    ("orth", dict(V=256, p=np.full(256, 1 / 256), m=16, feat="orth"), [256, 512, 1024, 2048], 64, 128,
     {"adam": [0.530, 0.504, 0.498, 0.493], "sgd": [3.224, np.nan, 3.224, np.nan]}),
]
DRAWS = 3
for name, cfg, widths, P, T, ref in CASES:
    for opt in ("adam", "sgd"):
        opts = np.zeros((DRAWS, len(widths)))
        for d in range(DRAWS):
            for i, n in enumerate(widths):
                lam, Q2, e0, null = core.spectrum(cfg, n, 1000 + d)
                fn = lambda e: core.nsr(lam, Q2, e0, null, cfg["p"], n, e, opt, T, P, 1.0)
                opts[d, i], edge, _, _ = core.find_opt(fn)
        mo = opts.mean(0)
        dr = np.diff(opts, axis=1) / np.diff(np.log2(widths))
        r = ref[opt]
        print(f"[{name}] {opt} widths {widths}")
        print("   NSR opt log2 eta0 :", " ".join(f"{v:+.3f}" for v in mo))
        if r is not None:
            print("   referee sim       :", " ".join(f"{v:+.3f}" for v in r))
        print("   NSR drift/doubling:", " ".join(f"{v:+.3f}" for v in dr.mean(0)),
              "  (sd over draws", " ".join(f"{v:.3f}" for v in dr.std(0, ddof=1)), ")")
        if r is not None:
            print("   referee drift     :", " ".join(f"{v:+.3f}" for v in np.diff(r) / np.diff(np.log2(widths))), flush=True)
