"""Shipped-path measurements at the engine's own coefficients (PR #383's operating point: softplus(-y), batch 1,
probe = the training input, both maps trained, base eps 1e-12; width 512, 3 seeds):
1. rho_T at T = 0, 1, 5, 20 and depths 4, 16, 64 at both ends (sol's quoted numbers; the drift g between depths);
2. the build's constants in the theorems' units (a = c L, eta_hat, eps_hat, b_1) and both certificates there;
3. `depth_factors` (shipped) against the transfer identity astra (10) / sol section 6, with a drift control."""
from fractions import Fraction
from math import log, sqrt

import numpy as np
import torch
import torch.nn.functional as F

import harness as H
import ref
from tensor_engine import ADAM, Coherence, RunCoherence, depth_factors

WIDTH, DEPTHS, TIMES, SEEDS = 512, (4, 16, 64), (1, 5, 20), (0, 1, 2)
torch.set_num_threads(4)

print("## 1. rho_T on the shipped path (mean over 3 seeds; max-min spread)")
table = {}
for how in (Coherence.INDEPENDENT, Coherence.ALIGNED):
    for L in DEPTHS:
        rows = []
        for seed in SEEDS:
            model, opt, x = H.build(how, WIDTH, L, seed)
            row = [H.rho(H.writes(model, x)[0])]
            for t in range(1, max(TIMES) + 1):
                opt.zero_grad()
                F.softplus(-H.output(model, x)).sum().backward()
                opt.step()
                if t in TIMES:
                    row.append(H.rho(H.writes(model, x)[0]))
            rows.append(row)
        rows = np.array(rows)
        table[how, L] = rows.mean(0)
        print(f"{how.name:11s} L={L:2d}: rho_T (T = 0, 1, 5, 20) = {np.round(rows.mean(0), 4).tolist()} "
              f"spread {np.round(rows.max(0) - rows.min(0), 4).tolist()} "
              f"L* = {np.round((1 - rows.mean(0)[1:]) / rows.mean(0)[1:], 2).tolist()}")
    for i, T in enumerate(TIMES, 1):
        g = [-log(table[how, b][i] / table[how, a][i]) / log(b / a) for a, b in ((4, 16), (16, 64))]
        monotone = all(table[how, L][i] >= table[how, L][1] for L in DEPTHS)
        print(f"  T={T}: drift g (4->16, 16->64) = {np.round(g, 3).tolist()}; rho_T >= rho_1 at every depth: {monotone}")
        r0, r1 = table[how, 4][i], table[how, 64][i]
        h = lambda L, r: r + (1 - r) / L
        print(f"        residual transfer 4 -> 64 over the coherent end's: measured rho at each end "
              f"{sqrt(h(4, r0) / h(64, r1)):.3f}; common rho (g = 0) at the base's {sqrt(h(4, r0) / h(64, r0)):.3f}")

print("\n## 2. the shipped build in the theorems' units (coherent end, n = 256, L = 4, seed 0)")
n, L = 256, 4
model, opt, x = H.build(Coherence.ALIGNED, n, L, 0)
rms = {k: float(p.detach().pow(2).mean().sqrt()) for k, p in model.params.items()}
groups = {g["name"]: g for g in opt.param_groups}
c, sigma1 = rms[model.key(H.W_B, 0)] * sqrt(n), rms[model.key(H.W_A, 0)] * sqrt(n)        # sigma2 = 1: W_b = c W2
R = rms["out.weight__0"] * n
s = float(H.writes(model, x)[1].pow(2).mean().sqrt())
gb, ga = groups[model.key(H.W_B, 0)], groups[model.key(H.W_A, 0)]
eta2, eta1, eps_hat = gb["lr"] * n / c, ga["lr"] * n, gb["eps"] * n / R
print(f"a = c L = {c * L:.3f}, eta_2 = {eta2:.3f}, eta_1 = {eta1:.3f}, eps_hat (read RMS scaled to 1) = {eps_hat:.3e}, "
      f"sigma1 = {sigma1:.3f}, s = {s:.3f}, betas = {gb['betas']}")
for T in (1, 5, 20):
    b1 = sum(eta1 * ref.C(H.BETAS, t) for t in range(1, T + 1))
    Fr = ref.F_single(np.linspace(-4, 4, 801), np.ones(T), [eta2] * T, H.BETAS, sigma1, s, eps_hat)
    w = np.exp(-0.5 * np.linspace(-4, 4, 801) ** 2)
    V = float((w * Fr ** 2).sum() / w.sum())
    for label, kw in (("as built", dict(a=c * L, b1=b1)), ("W_a frozen", dict(a=c * L, b1=0.0)),
                      ("W_a frozen, a = 1e-12", dict(a=1e-12, b1=0.0))):
        e, lo, hi = ref.astra_cert(L=L, T=T, etas=[eta2] * T, betas=H.BETAS, eps_hat=eps_hat, sigma1=sigma1,
                                   sigma2=1.0, s=s, R=1.0, M=1.0, Mp=0.25, V=V, **kw)
        width = ref.sol_cert(kw["a"], L, T, [eta2] * T, H.BETAS, eps_hat, sigma1, 1.0, s, 1.0, 1.0, 0.25, b=kw["b1"])
        print(f"T={T:2d} {label:22s}: reference rho = {ref.rho_ref(V, sigma1, 1.0):.3f}; astra e_T = {e:.3e} "
              f"(S_T = {sqrt(sigma1 ** 2 / 2 + V):.2f}), enclosure [{lo:.3f}, {hi:.3f}]; sol half-width {width}")

print("\n## 3. depth_factors (shipped) against sqrt(h0 / h1)")
d = H.end(Coherence.ALIGNED)[0]
for rho0, g, L0, L1 in ((Fraction(3, 10), Fraction(0), 4, 64), (Fraction(1, 20), Fraction(0), 19, 4096),
                        (Fraction(11, 100), Fraction(1, 4), 4, 64)):
    law = depth_factors(d, ADAM, L0, L1, RunCoherence(rho0, g))
    f = law.factors[H.W_B, "init_std"]
    r0, r1 = float(rho0), float(rho0) * (L1 / L0) ** -float(g)
    h0, h1 = r0 + (1 - r0) / L0, r1 + (1 - r1) / L1
    print(f"rho0={rho0} g={g} L {L0}->{L1}: W_b init ratio {f.ratio:.9f} (e_ind, e_coh = {f.independent}, {f.coherent}); "
          f"(L0/L1) sqrt(h0/h1) = {L0 / L1 * sqrt(h0 / h1):.9f}; common-rho formula (control when g != 0) "
          f"{L0 / L1 * sqrt(h0 / (r0 + (1 - r0) / L1)):.9f}")
    lr = law.factors[H.W_B, "lr"]
    print(f"    W_b lr ratio {lr.ratio:.9f} (e_ind, e_coh = {lr.independent}, {lr.coherent}); "
          f"(L1/L0)^e_coh (h1/h0)^(e_coh - e_ind) = "
          f"{(L1 / L0) ** float(lr.coherent) * (h1 / h0) ** float(lr.coherent - lr.independent):.9f}")
