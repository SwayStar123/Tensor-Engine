"""The prompt's sanity table re-run in the prompt's model (one uniform eta, B1 variances, RMS stream, V = 64, P = 32,
kappa = 1/2, F = 32/g at k = 2g), ratio of expectations over 64 seeds; eta -> 0 and eta = 0.1; frozen E at D = 2."""
import sys
from sim import b1_cfg, run

for D in (2, 8, 32):
    for k in (2, 8, 32):
        cfg = b1_cfg(D, 64, 32, k, 0.5, 64 // k, stream="rms", frozen_E=(sys.argv[1] == "frozen"))
        r = run(cfg, 64, etas=(0.0, 0.1), start=9000)
        print(sys.argv[1], f"D={D} k={k}", *(f"eta={e}: {m:+.4f} +- {s:.4f}" for e, (m, s) in r.items()), flush=True)
