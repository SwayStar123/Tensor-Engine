"""Tables from joint.py outputs.  python agg.py VARIANT"""
import sys, glob, json, math, re
import numpy as np
variant = sys.argv[1]
files = sorted(glob.glob(f"{variant}_w*_s*.npz"))
runs = {}
for f in files:
    d = np.load(f); meta = json.loads(str(d["meta"]))
    runs.setdefault(meta["width"], []).append((meta, d["FF"], d["TT"], d["CORR"]))


def kind(nm):
    p = nm.split(".")
    if p[0] != "blocks":
        return {"tok": "embed", "norm": "gains", "out": "head"}[p[0]]
    leaf = p[-2] if p[-1] == "weight" else p[-1]
    return "gains" if "norm" in leaf else leaf


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():+.4f} ± {v.std(ddof=1)/math.sqrt(len(v)):.4f}" if len(v) > 1 else f"{v.mean():+.4f} (1 seed)"


widths = sorted(runs)
M = runs[widths[0]][0][0]["metrics"]
print(f"# {variant}: widths {widths}, seeds per width {[len(runs[w]) for w in widths]}; P = {runs[widths[0]][0][0]['P']}, V = {runs[widths[0]][0][0]['V']}")
print("\n## joint row: log(executed first-order |dZ|^2 / formula), mean ± se over seeds; then t-only and quadrature (sum of groups' own) as controls")
tab = {}
for w in widths:
    for mi, mname in enumerate(M):
        a, b, q, vals = [], [], [], []
        for meta, FF, TT, CORR in runs[w]:
            lr = np.array(meta["lr"]); L = np.outer(lr, lr)
            meas, pred = (FF[mi] * L).sum(), ((TT[mi] + CORR[mi]) * L).sum()
            a.append(math.log(meas / pred)); b.append(math.log(meas / (TT[mi] * L).sum())); q.append(math.log(meas / (np.diag(FF[mi]) * lr**2).sum()))
            vals.append(meas / meta["P"])
        tab[w, mname] = vals
        print(f"  width {w:4d} {mname:7s}: formula {ms(a)} | t-only {ms(b)} | quadrature {ms(q)} | per position, unit base lr^2: {np.mean(vals):.5g}")
print("\n## joint row slope per doubling of the RMS (0.5 * d log2 |dZ|^2 / d log2 n), measured, seeds paired")
for mname in M:
    for a_, b_ in zip(widths, widths[1:]):
        k = min(len(tab[a_, mname]), len(tab[b_, mname]))
        s = [0.5 * math.log2(tab[b_, mname][i] / tab[a_, mname][i]) / math.log2(b_ / a_) for i in range(k)]
        print(f"  {mname:7s} {a_}->{b_}: {ms(s)}")
print("\n## pair terms by kind (summed over blocks, lr-weighted, share of the joint): measured | formula; diagonal = kinds' own incl. cross-block")
for mname in ("logitF", "logitH", M[-3] if variant == "dense" else "z2"):
    mi = M.index(mname)
    for w in widths:
        g = runs[w][0][0]["groups"]; kinds = [kind(x) for x in g]
        order = [k_ for k_ in ("embed", "gains", "wq", "wk", "wv", "wo", "w1", "w3", "w2", "head") if k_ in kinds] + sorted(set(kinds) - {"embed", "gains", "wq", "wk", "wv", "wo", "w1", "w3", "w2", "head"})
        A = np.zeros((len(runs[w]), len(order), len(order))); Bm = np.zeros_like(A)
        own_err, cross_err, cross_share, cosv = [], [], [], []
        for si, (meta, FF, TT, CORR) in enumerate(runs[w]):
            lr = np.array(meta["lr"]); L = np.outer(lr, lr)
            Fm, Pm = FF[mi] * L, (TT[mi] + CORR[mi]) * L
            tot = Fm.sum()
            for i, ki in enumerate(order):
                for j, kj in enumerate(order):
                    sel = np.ix_([x == ki for x in kinds], [x == kj for x in kinds])
                    A[si, i, j], Bm[si, i, j] = Fm[sel].sum() / tot, Pm[sel].sum() / tot
            dg = np.diag(Fm) > 0
            own_err.append(np.sqrt(np.mean(np.log(np.diag(Fm)[dg] / np.diag(Pm)[dg]) ** 2)))
            off = ~np.eye(len(g), dtype=bool)
            cross_share.append(Fm[off].sum() / tot); cross_err.append((Fm[off].sum() - Pm[off].sum()) / tot)
            dd = np.sqrt(np.outer(np.diag(Fm), np.diag(Fm))); dd[dd == 0] = np.inf
            big = np.diag(Fm) > 1e-3 * np.diag(Fm).max()
            cosv.append((Fm / dd)[np.ix_(big, big)][~np.eye(big.sum(), dtype=bool)])
        print(f"### {mname}, width {w}: groups' own |f_g|^2 rms log error {np.mean(own_err):.3f}; cross-group terms carry {np.mean(cross_share):.3f} of the joint, formula misses them by {ms(cross_err)} of the joint;"
              f" pair cosines (groups above 1e-3 of the largest): mean {np.mean(np.concatenate(cosv)):+.3f}, min {np.min(np.concatenate(cosv)):+.3f}, share negative {np.mean(np.concatenate(cosv) < 0):.3f}")
        if w == widths[-1]:
            Am, Bmm = A.mean(0), Bm.mean(0)
            print("      " + " ".join(f"{k_:>13s}" for k_ in order))
            for i, ki in enumerate(order):
                print(f"{ki:>6s}" + " ".join(f"{Am[i,j]:+.3f}|{Bmm[i,j]:+.3f}" for j in range(len(order))))
print("\n## split of the logits row (per position, unit base lr^2): head own, stream (all other groups), 2 x cross; aligned gain; executed/first-order")
for w in widths:
    rowsF, rowsH, gain, ex = [], [], [], {}
    for meta, FF, TT, CORR in runs[w]:
        g = meta["groups"]; lr = np.array(meta["lr"]); L = np.outer(lr, lr); io = g.index("out.weight"); P = meta["P"]
        st = np.ones(len(g), bool); st[io] = False
        for mname, rows in (("logitF", rowsF), ("logitH", rowsH)):
            mi = M.index(mname)
            rows.append([FF[mi, io, io] * lr[io] ** 2 / P, (FF[mi] * L * np.outer(st, st)).sum() / P, 2 * (FF[mi, io] * lr * lr[io] * st).sum() / P])
        l1 = np.array(meta["l1"])
        gain.append([(lr * l1).sum(), lr[io] * l1[io]])
        for k_, v in meta["executed"].items():
            ex.setdefault(k_, []).append([v["F"] * 1.0 / ((FF[M.index('logitF')] * L).sum()), v["H"] / ((FF[M.index('logitH')] * L).sum()), v["gain"] / (lr * l1).sum(),
                                         v["bilinear_F"] / (FF[M.index('logitF'), io, io] * lr[io] ** 2), v["dloss"]])
    rF, rH, gn = np.array(rowsF), np.array(rowsH), np.array(gain)
    se = lambda a: a.std(0, ddof=1) / math.sqrt(len(a)) if len(a) > 1 else a.std(0) * 0
    print(f"  width {w}: F head {rF[:,0].mean():.4g} ± {se(rF)[0]:.2g}, stream {rF[:,1].mean():.4g} ± {se(rF)[1]:.2g}, 2cross {rF[:,2].mean():.3g} ± {se(rF)[2]:.2g} | H head {rH[:,0].mean():.4g} ± {se(rH)[0]:.2g}, stream {rH[:,1].mean():.4g} ± {se(rH)[1]:.2g}, 2cross {rH[:,2].mean():.4g} ± {se(rH)[2]:.2g}"
          f" | aligned gain sum eta|G|_1 {gn[:,0].mean():.4g} ± {se(gn)[0]:.2g} (head {gn[:,1].mean():.4g})")
    for k_ in sorted(ex, key=int):
        e_ = np.array(ex[k_]).mean(0)
        print(f"      base lr 2^{k_}: executed/first-order |dZ|^2 F {e_[0]:.3f} H {e_[1]:.3f}, gain {e_[2]:.3f}; bilinear |dU dh|^2 / |dU h|^2 {e_[3]:.3g}; loss change {e_[4]:+.4f}")
print("\n## stream: rms(dz_l)^2 per unit base lr^2 (joint, first order), per width; log(meas/formula)")
for mname in [m_ for m_ in M if m_[0] in "za"]:
    mi = M.index(mname)
    out = []
    for w in widths:
        v, lg = [], []
        for meta, FF, TT, CORR in runs[w]:
            lr = np.array(meta["lr"]); L = np.outer(lr, lr)
            v.append((FF[mi] * L).sum() / (meta["P"] * FF.shape[0] ** 0 * (w if mname[0] == 'z' else w))); lg.append(math.log((FF[mi] * L).sum() / ((TT[mi] + CORR[mi]) * L).sum()))
        out.append(f"{w}: {np.mean(v):.5g} (log {ms(lg)})")
    print(f"  {mname}: " + "; ".join(out))
