"""Norm-growth profile law for a token read followed by a per-token normalisation (wq, wk under QK-norm).

Premises (DETAILS.md section 3): (a) the read's output is RMS-normalised per token, so its cotangent at token u is
eta/nu_u with nu_u = |q_u|/|q_u(0)|; (b) eta's energy per occurrence is token-blind; (c) Gaussian token features, sign
step: token u's output moves by lam*sqrt(2/pi)*D_u/|D| per row (coherent) plus lam/sqrt(n) (white); (d) the step is
orthogonal to q_u.  lam_t = lr_t * fan_in = (base/2^-8) * sched_t at every width.
Clock N (fresh cotangent direction every step): nu_u^2 += 3 lam^2 [(2/pi) phi_u + 1/n], phi_u = p_u w_u / sum p_v w_v.
Clock S (persistent token-blind mean cotangent):  y_u += lam sqrt(6/pi) p_u sqrt(w_u) / sqrt(sum p_v^2 w_v),
                                                  nu_u^2 = 1 + y_u^2 + 3 sum lam^2 / n.          w_u = 1/nu_u^2.
Outputs: P_N = sum p w / sum p^2 w (noise count), P_G = sum p^2 w / sum p^3 w (count of a token-blind mean under w).
No constant is fitted.
"""
import sys, json, math, numpy as np
sys.path.insert(0, "/home/user/Tensor-Engine")
from experiments.release.train import _schedule
SP = "<scratch>"
p = np.load(SP + "/work/DATA/unigram.npy").astype(np.float64)
p = p[p > 0] / p.sum()
p = np.sort(p)[::-1]


def run(clock, n, T, base=1.0, steps=512):
    nu2, y, u = np.ones_like(p), np.zeros_like(p), 0.0
    out = {}
    for t in range(T + 1):
        w = 1 / nu2
        out[t] = {"P_N": float((p * w).sum() / (p * p * w).sum()), "P_G": float((p * p * w).sum() / (p ** 3 * w).sum()),
                  "nu2_top": [float(v) for v in nu2[:8]], "nu2_mean_p": float((p * nu2).sum())}
        lam = base * _schedule(t, steps, 0.02, 0.1)
        u += 3 * lam * lam / n
        if clock == "N":
            phi = p * w / (p * w).sum()
            nu2 = nu2 + 3 * lam * lam * ((2 / math.pi) * phi + 1 / n)
        else:
            y = y + lam * math.sqrt(6 / math.pi) * p * np.sqrt(w) / math.sqrt((p * p * w).sum())
            nu2 = 1 + y * y + u
    return out


if __name__ == "__main__":
    res = {}
    for n in (128, 256, 512, 1024, 2048):
        for clock in "NS":
            r = run(clock, n, 512)
            res[f"{clock}{n}"] = r
            print(f"clock {clock} n {n}: " + "  ".join(f"t={t}: P_N {r[t]['P_N']:.0f} P_G {r[t]['P_G']:.1f} nu2[the] {r[t]['nu2_top'][0]:.2f}" for t in (0, 2, 4, 8, 16, 32, 64, 128, 512)))
    json.dump(res["N128"] | {"S": res["S128"]}, open("profile_law_128.json", "w"))
    for g in (0.5, 1.0):
        print(f"saturation gamma={g}: P_N {(p**(1-g)).sum()/(p**(2-g)).sum():.0f}  P_G {(p**(2-g)).sum()/(p**(3-g)).sum():.1f}")
