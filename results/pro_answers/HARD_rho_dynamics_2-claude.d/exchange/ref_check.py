import os, sys
os.environ["OMP_NUM_THREADS"]="2"; os.environ["OPENBLAS_NUM_THREADS"]="2"
sys.path.insert(0, "<scratchpad>/r2/exch")
import numpy as np, check
K = check.constants(M=1_000_000, seed=7)
print("rho limit", K["rho"], "S", np.round(K["S"],4), "th", np.round(K["th"],4), "ka", np.round(K["ka"],4))
rms = check.rms
for n in (200, 800, 3200):
    gaps=[]; rh=[]; sc=[]; signfrac=[]
    for seed in (11,12,13,14):
        T, I = check.run(n, seed, "true"), check.run(n, seed, "ideal", K)
        gaps.append(max(rms(T[k]-I[k]) for k in T if k!="rho"))
        rh.append(T["rho"])
        signfrac.append(max(np.mean(np.sign(T[k])!=np.sign(I[k])) for k in T if k.startswith(("u_","d_","h0_","z0_"))))
    print(n, "gap", np.mean(gaps), "gap*n^.25", np.mean(gaps)*n**.25, "rho", np.mean(rh), "+-", np.std(rh)/2, "max sign-mismatch frac", np.mean(signfrac), "*sqrt n", np.mean(signfrac)*n**.5)
