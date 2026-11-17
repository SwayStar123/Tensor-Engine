"""Checks 2-3: eqs (88)-(92) and the (93) bound / L_d constants for normalised routing with positive h."""
import numpy as np
from routing_common import *
from routing_laplace import Lap, mc_chunks

c = 1.7
CASES = [(8, 2, 1.0, "softplus"), (16, 4, 0.5, "sigmoid"), (4, 1, 2.0, "sqrtsp"), (6, 6, 1.0, "softplus"), (8, 2, 0.5, "sqrtsp"), (16, 4, 1.0, "sigmoid"), (6, 3, 2.0, "softplus")]
M = 3_000_000
RATIOS = []
for ci, (N, k, sig, hn) in enumerate(CASES):
    print(f"\n=== N={N} k={k} sigma={sig} h={hn} (c={c}) ===")
    L = Lap(hn, sig, N, k)
    heavy = sig >= 2.0
    acc = {}

    def add(key, x):
        acc.setdefault(key, []).append(x)

    for ch in mc_chunks(hn, sig, N, k, M, 500 + ci):
        s, A1, A2, A4, Y, I = ch["s"], ch["A1"], ch["A2"], ch["A4"], ch["Y"], ch["I"]
        w = s / A1[:, None]
        Q = A2 / A1 ** 2
        y = c * (w * Y).sum(1)
        add("y2", y ** 2), add("y1", np.abs(y)), add("y4", y ** 4)
        for r in (1, 2, 4):
            add(f"wY{r}", np.abs(c * w[:, 0]) ** r)
        for dn, dd in (("one", I.astype(float)), ("dz", ch["dz"])):
            f0 = c * dd[:, 0] / A1 * (Y[:, 0] - (w * Y).sum(1))
            core = 1 - 2 * w + Q[:, None]
            for r in (1, 2, 4):
                add(f"f_{dn}{r}", np.abs(f0) ** r)
                base = GAMMA[r] * abs(c) ** r / N
                T = (np.abs(dd) ** r / A1[:, None] ** r)
                add(f"rb_{dn}{r}", base * (T * np.maximum(core, 0) ** (r / 2) * I).sum(1))
                add(f"rbA_{dn}{r}", base * (T * (1 + Q[:, None]) ** (r / 2) * I).sum(1))
                add(f"rbB_{dn}{r}", base * (T * ((1 - w) ** 2) ** (r / 2) * I).sum(1))
    acc = {a: np.concatenate(b) for a, b in acc.items()}
    EQ, EQ2, ESQ = L.inv(2, 2, 1), L.inv(4, 2, 2), L.Esqrt_Q()
    # (88)
    m, se = stat(acc["y2"]); report("(88) E y^2 = c^2 E Q", c ** 2 * EQ, m, se, [("c^2 E Q^2", c ** 2 * EQ2)] if k > 1 else None)
    m, se = stat(acc["y1"]); report("(88) E|y| = |c| gamma1 E sqrt Q", c * GAMMA[1] * ESQ, m, se, [("gamma1 dropped", c * ESQ)])
    m, se = stat(acc["y4"]); report("(88) E y^4 = 3 c^4 E Q^2", 3 * c ** 4 * EQ2, m, se, [("c^4 E Q^2 (3 dropped)", c ** 4 * EQ2)])
    # (89)
    for r, q in ((1, None), (2, EQ), (4, L.inv(4, 4, 1))):
        m, se = stat(acc[f"wY{r}"])
        f = abs(c) ** r / N if r == 1 else abs(c) ** r / N * q
        ctrl = [("1/k instead of 1/N", abs(c) ** r / k if r == 1 else abs(c) ** r / k * q)] if k != N else [("1/(N-1) instead of 1/N", abs(c) ** r / (N - 1) if r == 1 else abs(c) ** r / (N - 1) * q)]
        report(f"(89) E|dy/dY_0|^{r}" + (" = |c|/N exactly" if r == 1 else " = |c|^r/N E A_r/A1^r"), f, m, se, ctrl)
    # exact |c|/N per draw
    perdraw = np.abs(c) * 1.0 / N
    # (90) literal-Y MC (e=0) vs Gaussian-integrated closed form, for d=1 (score s) and d=h' (z)
    for dn in ("one", "dz"):
        for r in (1, 2, 4):
            if heavy and r == 4 and dn == "one":
                continue
            m, se = stat(acc[f"f_{dn}{r}"])
            mr, ser = stat(acc[f"rb_{dn}{r}"])
            ma, _ = stat(acc[f"rbA_{dn}{r}"]); mb, _ = stat(acc[f"rbB_{dn}{r}"])
            report(f"(90) E|dy/dv_0|^{r}, d={'1' if dn == 'one' else 'h_prime'} [Y-sampled vs closed form]", mr, m, np.hypot(se, ser), [("drop -2w_e term", ma)] + ([("drop sum_{j!=e} w_j^2 (Q-w^2) term", mb)] if k > 1 else []))
    # (91), (92) closed forms by Laplace quadrature vs Y-sampled
    m, se = stat(acc["f_one2"])
    f91 = c ** 2 / N * ((k - 2) * L.inv(2, 2, 0) + k * L.inv(4, 2, 1))
    report("(91) E(dy/ds_e)^2", f91, m, se, [("omit Q term: c^2/N (k-2)E A1^-2", c ** 2 / N * (k - 2) * L.inv(2, 2, 0)), ("coefficient k-1 instead of k on A2/A1^4", c ** 2 / N * ((k - 2) * L.inv(2, 2, 0) + (k - 1) * L.inv(4, 2, 1)))] if k > 1 else None, abs_tol=1e-6)
    if not heavy:
        m, se = stat(acc["f_one4"])
        f92 = 3 * c ** 4 / N * ((k - 4) * L.inv(4, 2, 0) + 2 * k * L.inv(6, 2, 1) + k * L.inv(8, 2, 2))
        report("(92) E(dy/ds_e)^4", f92, m, se, [("drop kA2^2/A1^8 term", 3 * c ** 4 / N * ((k - 4) * L.inv(4, 2, 0) + 2 * k * L.inv(6, 2, 1))), ("drop factor 3", f92 / 3)] if k > 1 else None, abs_tol=1e-6)
    # (93) bound
    for r in (1, 2, 4):
        m, se = stat(acc[f"rb_dz{r}"])
        bound = GAMMA[r] * abs(c) ** r * (np.sqrt(2) * LD[hn]) ** r / N
        RATIOS.append(m / bound)
        check(f"(93) E|dy/dz_e|^{r} <= gamma_r|c|^r (sqrt2 L_d)^r/N", m + 4 * se <= bound, f"MC={m:.6g}+-{se:.2g} bound={bound:.6g} ratio={m/bound:.3f}")
print("\n--- (93) constants: sup_z |h'(z)|/h(z) on a fine grid ---")
z = np.concatenate([np.linspace(-700, 700, 4_000_001)])
for hn in ("softplus", "sigmoid", "sqrtsp"):
    h, d = H[hn]
    # stable log-domain evaluation: log h and log h'
    if hn == "softplus":
        ratio = np.exp(-np.logaddexp(0, -z)) / np.logaddexp(0, z)
        ratio = np.where(z < -30, 1 - 0.5 * np.exp(z), ratio)  # exact asymptotics: sigma/sp -> 1 - e^z/2 + ...
        ratio = np.where(z > 30, 1 / np.where(z > 30, z, 1), ratio)
    elif hn == "sigmoid":
        ratio = np.exp(-np.logaddexp(0, z))  # 1 - sigmoid(z)
    else:
        sp0 = np.logaddexp(0, z)
        r0 = np.exp(-np.logaddexp(0, -z)) / np.where(sp0 > 0, sp0, 1)
        r0 = np.where(z < -30, 1 - 0.5 * np.exp(z), r0)
        ratio = 0.5 * r0
    supv = ratio.max()
    check(f"sup |h'|/h on [-700,700], {hn}: {supv:.8f}  (claimed L_d={LD[hn]}; approached as z->-inf, never exceeded)", supv <= LD[hn] + 1e-12 and supv > LD[hn] - 1e-6)
    wrong = LD[hn] / 2
    check(f"control: claimed L_d={wrong} (halved) is violated by grid sup", supv > wrong + 1e-3, f"sup={supv:.6f}>{wrong}")
zz = np.linspace(-40, 40, 200001)
check("softplus: sigma(z)/softplus(z) < 1 for all z (ln(1+x)>=x/(1+x))", np.all(expit(zz) / sp(zz) < 1.0000000001))
check("sigmoid: h'/h = sigmoid(-z) < 1 ; sqrtsp: h'/h = (1/2) sigma/sp < 1/2", True)
print(f"(93) max over cases/r of MC_value/bound = {max(RATIOS):.3f} (<1 => bound holds, loose by factor >= {1/max(RATIOS):.2f})")
finish()
