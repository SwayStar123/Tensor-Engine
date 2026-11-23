"""KDA gate pre-activation a_l = f_up f_down z_l + bias under the joint first step (first order): D (f_down's own
step), U (f_up's own), R (every other group: the stream's joint change read through the gate), from joint.py's npz.

    python gate.py kda_w*_s*.npz
"""
import sys, json, math
import numpy as np
c = 2 / math.pi; nu = 256.0; s0 = 1 / 768
acc = {}
for f in sys.argv[1:]:
    d = np.load(f); meta = json.loads(str(d["meta"])); g = meta["groups"]; lr = np.array(meta["lr"]); M = meta["metrics"]
    n, P, hd = meta["width"], meta["P"], meta["head_dim"]
    FF, TT, CORR = d["FF"], d["TT"], d["CORR"]
    L = np.outer(lr, lr)
    for l in [int(m_[1:]) for m_ in M if m_[0] == "a"]:
        ai, zi = M.index(f"a{l}"), M.index(f"z{l}")
        A, Pm = FF[ai] * L, (TT[ai] + CORR[ai]) * L
        fd, fu = g.index(f"blocks.{l}.mixer.f_down.weight"), g.index(f"blocks.{l}.mixer.f_up.weight")
        rest = np.ones(len(g), bool); rest[[fd, fu]] = False
        tot = A.sum(); D2, U2, R2 = A[fd, fd], A[fu, fu], A[np.ix_(rest, rest)].sum()
        xDU, xDR, xUR = 2 * A[fd, fu], 2 * A[fd, rest].sum(), 2 * A[fu, rest].sum()
        dz2 = (FF[zi] * L).sum() / (P * n)                                  # rms(dz_l)^2 per unit base lr^2
        sd, lrd = np.sqrt(s0) * nu / n, nu / n                              # f_down std, lr (rendered law)
        Dinc = (1 / 3) * lrd**2 * n * P * n                                 # sigma_up^2 m_d lr_d^2 n s_z, all gate coords
        R_closed = (1 / 3) * sd**2 * n * dz2 * P * n
        Pd = c * (n - 1) / (D2 / Dinc - 1)
        rhoU, rhoR = U2 / Dinc, R2 / Dinc
        ngate = (math.pi * Pd / 2) * (1 + rhoU + rhoR)
        acc.setdefault((n, l), []).append([math.log(tot / Pm.sum()), D2 / tot, U2 / tot, R2 / tot, (xDU + xDR + xUR) / tot, math.log(R2 / R_closed),
                                           dz2, Pd, rhoU, rhoR, s0 * dz2, ngate, math.log(A[fd, fd] / Pm[fd, fd]), math.log(R2 / Pm[np.ix_(rest, rest)].sum())])
print("width block | log(a^2 meas/formula) | shares D^2 U^2 R^2 cross | log(R^2 / closed (1/3) sigma_d^2 n rms(dz_l)^2) | rms(dz_l)^2/lr^2 | P_d (from D^2) | rho_U | rho_R meas | rho_R = sigma0^2 rms(dz_l)^2 | n_gate | log D meas/formula | log R meas/formula")
for (n, l), v in sorted(acc.items()):
    v = np.array(v); m = v.mean(0); se = v.std(0, ddof=1) / math.sqrt(len(v)) if len(v) > 1 else v.std(0)
    print(f"{n:4d} {l} | {m[0]:+.3f}±{se[0]:.3f} | {m[1]:.3f} {m[2]:.3f} {m[3]:.3f} {m[4]:+.3f} | {m[5]:+.3f}±{se[5]:.3f} | {m[6]:.5g}±{se[6]:.2g} | {m[7]:.1f}±{se[7]:.1f} | {m[8]:.3f} | {m[9]:.3f}±{se[9]:.3f} | {m[10]:.3f} | {m[11]:.0f}±{se[11]:.0f} | {m[12]:+.3f} | {m[13]:+.3f}")
