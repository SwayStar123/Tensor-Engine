# Small numerical checks for kappa_enclosure_theorem1.md (each section prints the number it checks).
import math, sys
import mpmath as mp
import numpy as np
import torch
sys.path.insert(0, "/home/user/Tensor-Engine/results/pro_answers/kappa_limit_direct_referee.d/limit_direct")
from common import a_out, R

mp.mp.dps = 30
K, P = 50304, 32
H = mp.fsum(mp.mpf(1) / c for c in range(1, K + 1))
pi = [1 / (c * H) for c in range(1, K + 1)]
hit = [1 - (1 - p) ** P for p in pi]                       # P(class c is a step target)
Pi1 = mp.fsum(abs(p - mp.mpf(1) / K) * h for p, h in zip(pi, hit))
ED = mp.fsum(hit)
print("[budget] E sum_C |pi_c - 1/K| =", mp.nstr(Pi1, 10), "  E D =", mp.nstr(ED, 10))
print("[budget] B_a_out = 2 sqrt(2/pi) Pi1 =", mp.nstr(2 * mp.sqrt(2 / mp.pi) * Pi1, 8))
print("[budget] K B_b_out = (8/pi) E D =", mp.nstr(8 / mp.pi * ED, 8))
print("[budget] B_a_norm / eta = 16 (2/pi) Pi1 / sqrt(1 - 32/K) =", mp.nstr(16 * 2 / mp.pi * Pi1 / mp.sqrt(1 - mp.mpf(32) / K), 8))

# c_32 = min_p (32 E y^p)^(1/p), y = 64/chi2_64, E y^p = 32^p Gamma(32-p)/Gamma(32)
Ey = lambda p: mp.mpf(32) ** p * mp.gamma(32 - p) / mp.gamma(32)
f = lambda p: (32 * Ey(p)) ** (1 / p)
pst = mp.findroot(lambda p: mp.diff(f, p), 12.5)
print("[c32] min at p =", mp.nstr(pst, 6), " c_32 =", mp.nstr(f(pst), 8), "  p=13:", mp.nstr(f(13), 8))

# E Z^2 confidence: ||Z||_{2p} <= 2 rho + 2 c1 rho(1+rho) + 4 c2 rho(1+3 rho); E[Z^2 1_Gc] <= ||Z||_{2p}^2 P(Gc)^(1-1/p)
PGc = 320 * mp.gammainc(32, 0, 8, regularized=True)
for p in (2, 7):
    q = 2 * p
    c1 = Ey(q) ** (mp.mpf(1) / q)                          # ||p_u p_v||_{2p} <= (E y^{2p})^(1/2p)
    c2 = min((64 * Ey(r)) ** (mp.mpf(1) / r) for r in range(q, 32))
    lin, quad = 2 + 2 * c1 + 4 * c2, 2 * c1 + 12 * c2
    print(f"[EZ2] p={p}: ||Z||_{q} <= {mp.nstr(lin, 6)} rho + {mp.nstr(quad, 6)} rho^2;"
          f" factor P(Gc)^(1-1/p) = {mp.nstr(PGc ** (1 - mp.mpf(1) / p), 4)}")

# Adam eps: E[psi_eps(g) z] = (1 - r) E[sign(g) z] for (g, z) jointly Gaussian; r(t) <= t sqrt(pi/2)
def r_exact(t):  # g ~ N(0,1): r = E[t|g|/(|g|+t)] / E|g|
    return mp.quad(lambda x: t * x / (x + t) * 2 * mp.npdf(x), [0, t, 1, mp.inf]) / mp.sqrt(2 / mp.pi)
for t in (1e-6, 1e-3, 0.1, 1.0):
    print(f"[eps] t={t}: r={mp.nstr(r_exact(t), 8)}  bound t sqrt(pi/2)={mp.nstr(t * mp.sqrt(mp.pi / 2), 8)}")
rng = np.random.default_rng(0)
s, rho_gz, eps = 0.3, 0.6, 0.05
g = rng.standard_normal(4_000_000)
z = rho_gz * g + math.sqrt(1 - rho_gz ** 2) * rng.standard_normal(g.size)
g *= s
lhs = np.mean(g / (np.abs(g) + eps) * z)
rhs = (1 - float(r_exact(eps / s))) * np.mean(np.sign(g) * z)
print(f"[eps] MC identity: E[psi z] = {lhs:.5f}, (1 - r) E[sign z] = {rhs:.5f} (MC se ~{np.std(z) / 2000:.1e})")

# E min(1, u/|m|) <= sqrt(2/pi) u (1 + E1(1/2)/2 + ln(1/u)), m ~ N(0, v), v >= 1, u <= 1
c0 = 1 + mp.e1(0.5) / 2
print("[eps] 1 + E1(1/2)/2 =", mp.nstr(c0, 8))
worst = 0
for u in (1e-9, 1e-6, 1e-3, 0.1, 1.0):
    for v in (1, 2, 10, 100):
        sv = mp.sqrt(v)
        val = mp.quad(lambda x: min(1, u / x) * 2 * mp.npdf(x, 0, sv), [0, u, sv, mp.inf])
        worst = max(worst, val / (mp.sqrt(2 / mp.pi) * u * (c0 + mp.log(1 / u))))
print("[eps] max over grid of E min(1,u/|m|) / bound =", mp.nstr(worst, 6), "(<= 1)")

# eps sizes. out.weight: eps_c = eps_base; s_c >= sqrt(1 - 64/K)/32, s_R >= sqrt(32)/(32 K).
# norm.weight: u = sqrt(pi/2) * 32 * 16 * eps_base / sqrt(1 - 32/K)  (eps n^-1 and sigma = 16/n, base width 256)
for eb in (1e-8, 1e-12):
    rc = mp.sqrt(mp.pi / 2) * eb * 32 / mp.sqrt(1 - mp.mpf(64) / K)
    rR = mp.sqrt(mp.pi / 2) * eb * 32 * K / mp.sqrt(32)
    u = mp.sqrt(mp.pi / 2) * 32 * 16 * eb / mp.sqrt(1 - mp.mpf(32) / K)
    cn = 16 * mp.sqrt(2 / mp.pi) / mp.sqrt(1 - mp.mpf(32) / K) * u * (1 + 2 / mp.pi * (c0 + mp.log(1 / u)))
    print(f"[eps] eps_base={eb}: r_c <= {mp.nstr(rc, 4)}, r_R <= {mp.nstr(rR, 4)} (any pattern);"
          f" norm: u = {mp.nstr(u, 4)}, |Delta a_norm| <= {mp.nstr(cn * Pi1, 4)} * mean_a kappa_a * eta")

# Pattern (15, 0) from a limit recursion (limit_k.py): Prop F written vs corrected, eps terms
L = torch.load("/home/user/Tensor-Engine/results/pro_answers/kappa_enclosure_theorem1.d/Kt_p15q0.pt")
Kt = L.mean(0)
one = torch.ones(R, dtype=torch.float64)
KSS, KHS = Kt[:R, :R], Kt[R:, :R]
q1 = (one @ KSS @ one).item()
rho1 = (KHS @ one) / math.sqrt(q1)
kap = torch.einsum("as,st,at->a", KHS, torch.linalg.pinv(KSS), KHS).clamp_min(0).sqrt()
print(f"[p15q0] 1^T K~_SS 1 = {q1:.4f}, lambda_min(K~_SS) = {torch.linalg.eigvalsh(KSS).min().item():.4f},"
      f" min K~ = {Kt.min().item():.2e}, mean_a rho_a(1_S) = {rho1.mean().item():.4e}, mean_a kappa_a = {kap.mean().item():.4e}")
for sign, nm in ((+1, "corrected l_c = 1_S/K - 1_I"), (-1, "written   l_c = 1_I       ")):
    m, se = a_out(Kt, K, torch.Generator().manual_seed(4), draws=1500, sign=sign)
    print(f"[PropF] a_out {nm}: {m:.4e} +- {se:.1e}")
for eb in (1e-8, 1e-12):
    rR = math.sqrt(math.pi / 2) * eb * 32 * K / math.sqrt(q1)
    rc = math.sqrt(math.pi / 2) * eb * 32 / math.sqrt(1 - 64 / K)
    bound = math.sqrt(2 / math.pi) * float(Pi1) * (rR * rho1.mean().item() + rc)
    print(f"[p15q0] eps_base={eb}: r_R = {rR:.3e}; |Delta a_out| <= {bound:.3e}")

# norm.weight main term: 1 - psi_eps^2 <= 2 min(1, eps/|g|); drop <= 2 * 2 E[(1 + M^2) min(1, u'/|M G|)],
# u' = 512 eps_base / sqrt(1 - 32/K), M, G iid N(0,1) (proof in the theorem file). Inner E_G in closed form:
# E_G min(1, w/|G|) = P(|G| <= w) + w sqrt(2/pi) E1(w^2/2)/2 (exact); the outer |M| integral by quadrature.
def EG(w):
    return mp.erf(w / mp.sqrt(2)) + w * mp.sqrt(2 / mp.pi) * mp.e1(w * w / 2) / 2
for eb in (1e-8, 1e-12):
    up = 512 * eb / mp.sqrt(1 - mp.mpf(32) / K)
    I = mp.quad(lambda x: (1 + x * x) * EG(up / x) * 2 * mp.npdf(x), [0, up, 1e-3, 1, mp.inf])
    print(f"[eps] norm main term, eps_base={eb}: u' = {mp.nstr(up, 4)}, relative drop of b <= 4 E[(1+M^2)min] = {mp.nstr(4 * I, 4)}")
