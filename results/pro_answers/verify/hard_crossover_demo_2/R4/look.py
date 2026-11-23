import sys, json, math, numpy as np
d = np.load(sys.argv[1]); meta = json.loads(str(d["meta"])); g = meta["groups"]; lr = np.array(meta["lr"]); M = meta["metrics"]
FF, TT, CORR = d["FF"], d["TT"], d["CORR"]
def kind(nm):
    p = nm.split(".")
    if p[0] != "blocks": return p[0] if p[0] != "norm" else "fnorm"
    leaf = p[-2] if p[-1] == "weight" else p[-1]
    return leaf
kinds = sorted(set(kind(n) for n in g), key=lambda k: [kind(n) for n in g].index(k))
for mi in [M.index(m) for m in sys.argv[2].split(",")]:
    L = np.outer(lr, lr)
    A, T, Cc = FF[mi] * L, TT[mi] * L, CORR[mi] * L
    tot = A.sum()
    print(f"== {M[mi]}: joint meas {tot:.5g} pred {(T+Cc).sum():.5g}; per group (lr-weighted): meas |f|^2, pred, log, share of joint; cos(f_g, f_all)")
    for i, nm in enumerate(g):
        if A[i, i] <= 0: continue
        pr = T[i, i] + Cc[i, i]
        print(f"  {nm:32s} {A[i,i]:.4g} {pr:.4g} {math.log(A[i,i]/pr):+.3f} share {A[i,i]/tot:.4f} t-share {T[i,i]/A[i,i]:.3f} cos_all {A[i].sum()/math.sqrt(A[i,i]*tot):+.3f}")
