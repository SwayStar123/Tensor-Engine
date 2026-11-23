"""Leading-order closed form against the executed first-order step (npz of joint.py), same batch (rebuilt here).
Closed inputs: the batch's (token, next token) count table, the unigram table, consts.py, the rendered init/lr law
(hidden std (3 fan_in)^-1/2, lr nu/n; head std sigma0 nu/n, lr nu/n; nu = 256, sigma0^2 = 1/768; embedding rms 1, lr 1).

    python closedform.py FILE.npz [...]
"""
import sys, json, math
import numpy as np
import scipy.sparse as sp
import consts as K
D = "<scratch>/work/DATA/"
tok = np.load(D + "tokens.npy", mmap_mode="r")
pi = np.load(D + "unigram.npy").astype(np.float64); pi /= pi.sum()
V = len(pi); c = K.C; nu = 256.0; s0 = 1 / 768
HOLD = 2_000_000


def kernels(x, y, mc=400, seed=0):
    P = len(x)
    N = sp.coo_matrix((np.ones(P), (x, y)), shape=(V, V)).tocsr(); N.sum_duplicates()
    cx = np.asarray(N.sum(1)).ravel(); a = cx / V
    N2 = N.multiply(N)
    row2 = np.asarray(N2.sum(1)).ravel() - cx**2 / V
    T = row2.sum()
    q1 = np.asarray(N2 @ pi).ravel() - 2 * a * np.asarray(N @ pi).ravel() + a**2
    m1 = np.asarray(N @ pi).ravel() - a
    chiH = (cx * (q1 - m1**2)).sum() / (P * T)
    col2 = np.asarray(N2.sum(0)).ravel() - 2 * np.asarray(N.T @ a).ravel() + (a**2).sum()
    sig = np.sqrt(col2)
    wF = 1 / sig
    xF = np.asarray(N2 @ wF).ravel() - 2 * a * np.asarray(N @ wF).ravel() + a**2 * wF.sum()
    wH = pi / sig
    xH = np.asarray(N2 @ wH).ravel() - 2 * a * np.asarray(N @ wH).ravel() + a**2 * wH.sum() - (np.asarray(N @ wH).ravel() - a * wH.sum()) * m1
    cn2 = np.asarray(N2.T @ cx).ravel() - 2 * np.asarray(N.T @ (a * cx)).ravel() + (a**2 * cx).sum()
    invPv = cn2 / (P * col2)
    r = np.random.default_rng(seed)
    acc = []
    for _ in range(mc):
        u = r.standard_normal(V)
        Dv = N @ u - a * u.sum()
        acc.append((cx * Dv**2).sum() / (P * (Dv**2).sum()))
    return dict(P=P, Ps_roe=P * T / (cx * row2).sum(), Ps=1 / np.mean(acc), chiH=chiH, XF=(cx * xF).sum() / (P * math.sqrt(T)),
                XH=(cx * xH).sum() / (P * math.sqrt(T)), Ph=1 / invPv.mean(), Ph_pi=1 / (pi * invPv).sum(), gh=sig.sum() / P, gs=math.sqrt(T) / P)


def joint_closed(n, k, Kamp, quad_sum):
    """Per position, per unit base lr^2: (head, stream, cross) in F (sum over V logits) and H(unigram).
    Kamp: sum of the aligned groups' kappa; quad_sum: sum_g kappa_g^2 (pi/2) / n_g (their incoherent parts)."""
    etaU2 = (nu / n) ** 2
    sU2 = s0 * (nu / n) ** 2
    headF = etaU2 * n * V * (1 + c * (n - 1) / k["Ph"])
    headH = etaU2 * n * (1 + c * (n - 1) / k["Ph_pi"])
    coh = nu**2 * Kamp**2                               # x 1/P_s: coherent stream step per coordinate
    flu = nu**2 * quad_sum                              # incoherent stream step per coordinate
    strF = sU2 * (coh / k["Ps_roe"] * n * (n + 1 + V) + flu * n * V)
    strH = sU2 * (coh * (n * (n + 1) * k["chiH"] + n * (1 - (pi**2).sum()) / k["Ps_roe"]) + flu * n * (1 - (pi**2).sum()))
    crossF = nu**3 * Kamp * math.sqrt(s0 * c) * k["XF"]
    crossH = nu**3 * Kamp * math.sqrt(s0 * c) * k["XH"]
    return (headF, strF, crossF), (headH, strH, crossH)


if __name__ == "__main__":
    for f in sys.argv[1:]:
        d = np.load(f); meta = json.loads(str(d["meta"])); g = meta["groups"]; lr = np.array(meta["lr"]); M = meta["metrics"]
        n, B, S, seed, P = meta["width"], meta["B"], meta["S"], meta["seed"], meta["P"]
        rng = np.random.default_rng(1000 + seed)
        offs = rng.integers(0, len(tok) - HOLD - S - 2, size=B)
        w = np.stack([np.asarray(tok[o:o + S + 1], dtype=np.int64) for o in offs])
        k = kernels(w[:, :-1].ravel(), w[:, 1:].ravel(), seed=seed)
        FF, TT, CORR = d["FF"], d["TT"], d["CORR"]
        L = np.outer(lr, lr)
        nh = 11 * n // 4
        print(f"== {f}: n {n} P {P} | batch kernels P_s {k['Ps']:.1f} (roe {k['Ps_roe']:.1f}) chi_H {k['chiH']:.3e} P_h {k['Ph']:.1f} P_h^pi {k['Ph_pi']:.1f}")
        hi = M.index("logitF")
        # (a) w2's own stream step (P300 at the stream; read at z_{l+1} for l < 3)
        for l in range(3):
            i = g.index(f"blocks.{l}.mlp.w2.weight"); zi = M.index(f"z{l+1}")
            meas = FF[zi, i, i]
            law = n * P * nh * K.s2 * (1 + c * (nh - 1) / k["Ps"])
            print(f"  w2 block {l} own step at z{l+1}: measured {meas:.4g} closed {law:.4g} log {math.log(meas/law):+.3f}")
        # (b) alignment of the token-determined groups' executed steps at the stream z3 (closed: 1)
        zi = M.index("z3")
        ids = [g.index(f"blocks.{l}.mlp.{q}.weight") for l in range(3) for q in ("w1", "w3", "w2")]
        A = FF[zi][np.ix_(ids, ids)]; Tm = TT[zi][np.ix_(ids, ids)]
        cosF = A / np.sqrt(np.outer(np.diag(A), np.diag(A))); cosT = Tm / np.sqrt(np.outer(np.diag(Tm), np.diag(Tm)))
        w2 = [2, 5, 8]; rd = [0, 1, 3, 4, 6, 7]
        off = lambda Cm, a_, b_: np.mean([Cm[i, j] for i in a_ for j in b_ if i != j])
        print(f"  cosines at z3 (executed f / tangent t): w2-w2 {off(cosF, w2, w2):.3f} / {off(cosT, w2, w2):.3f}; w2-reader {off(cosF, w2, rd):.3f} / {off(cosT, w2, rd):.3f}; reader-reader {off(cosF, rd, rd):.3f} / {off(cosT, rd, rd):.3f}")
        # (c) joint stream at z_l: measured against the MLP-only aligned closed form (a lower bound on the coherent part)
        for l in (1, 2, 3):
            zi = M.index(f"z{l}")
            meas = (FF[zi] * L).sum() / (P * n)
            lowb = (nu * l * K.K_mlp) ** 2 / k["Ps"]
            print(f"  rms(dz_{l})^2 per unit base lr^2: measured {meas:.5g}; MLP-only aligned closed form {lowb:.5g} (ratio {meas/lowb:.2f}, implied K/K_mlp {math.sqrt(meas/lowb):.2f})")
        # (d) joint logits, closed (MLP + head only; and with K from the measured stream)
        zi = M.index("z3")
        measF, measH = (FF[hi] * L).sum() / P, (FF[hi + 1] * L).sum() / P
        qs = 4 * (K.kap_w2**2 / nh + (K.kap_w1**2 + K.kap_w3**2) / n) * math.pi / 2
        for label, Ka in (("MLP only", 4 * K.K_mlp),):
            (hF, sF, xF), (hH, sH, xH) = joint_closed(n, k, Ka, qs)
            print(f"  logits F: measured {measF:.5g}; closed [{label}] head {hF:.4g} + stream {sF:.4g} + 2 cross {2*xF:.4g} = {hF+sF+2*xF:.5g} (log {math.log(measF/(hF+sF+2*xF)):+.3f})")
            print(f"  logits H: measured {measH:.5g}; closed [{label}] head {hH:.4g} + stream {sH:.4g} + 2 cross {2*xH:.4g} = {hH+sH+2*xH:.5g} (log {math.log(measH/(hH+sH+2*xH)):+.3f})")
        io = g.index("out.weight")
        print(f"  head own F: measured {FF[hi, io, io]*lr[io]**2/P:.5g} closed {(nu/n)**2*n*V*(1+c*(n-1)/k['Ph']):.5g}; H: measured {FF[hi+1, io, io]*lr[io]**2/P:.5g} closed {(nu/n)**2*n*(1+c*(n-1)/k['Ph_pi']):.5g}")
        l1 = np.array(meta["l1"])
        print(f"  aligned gain: head measured {lr[io]*l1[io]:.4g} closed nu sqrt(c) sum_v sigma_v / P = {nu*math.sqrt(c)*k['gh']:.4g}; stream groups measured {(lr*l1).sum()-lr[io]*l1[io]:.4g}, MLP groups measured "
              f"{sum(lr[i]*l1[i] for i, x in enumerate(g) if '.mlp.w' in x):.4g} closed nu^2 K_mlp sigma0 sqrt(T)/P = {nu**2*4*K.K_mlp*math.sqrt(s0)*k['gs']:.4g}")
        strm = np.ones(len(g), bool); strm[io] = False
        Ls = L * np.outer(strm, strm)
        print(f"  measured split F: head {FF[hi, io, io]*lr[io]**2/P:.4g} stream {(FF[hi]*Ls).sum()/P:.4g} 2cross {2*(FF[hi, io]*lr*lr[io]*strm).sum()/P:.4g}; "
              f"H: head {FF[hi+1, io, io]*lr[io]**2/P:.4g} stream {(FF[hi+1]*Ls).sum()/P:.4g} 2cross {2*(FF[hi+1, io]*lr*lr[io]*strm).sum()/P:.4g}")
        rH = (FF[hi+1]*Ls).sum() / (FF[hi]*Ls).sum() * V * (1 + (n + 1) / V)
        print(f"  curvature/Frobenius readout ratio of the joint stream step, Stream_H V / Stream_F: measured {rH:.3f}; closed (1-pi2) + (n+1) chi_H P_s = {1-(pi**2).sum() + (n+1)*k['chiH']*k['Ps_roe']:.3f}")
        # stream F from the stream change: V sigma_U^2 |dh|^2
        print(f"  stream F / (V sigma_U^2 n rms(dh)^2): h not stored; z3-based ratio {(FF[hi]*Ls).sum()/ (V*s0*(nu/n)**2 * (FF[zi]*L).sum()):.3f}")
