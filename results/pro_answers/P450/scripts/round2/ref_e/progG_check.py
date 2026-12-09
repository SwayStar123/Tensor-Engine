"""Referee check of Program G (E_symmetry.md section 2), with a genuine n x n matrix W (no in-law shortcut).

Checks: limit constants A, B; roots of chi1bar(t, s1); alpha_2 = 0 and sign chi_1 = -s_1 on I; exact finite-n
decomposition S/n = alpha_2 <u, u-ubar>/n + t T0 - t sig1 T1; rho_3 = O(n^-1/2); E[T1 | G] = 0 (C6) by averaging T1
over fresh draws of W with (U, R0) fixed.
"""
import numpy as np
import mpmath as mp

# exact constants
Ex = 1 / mp.sqrt(2 * mp.pi)
A = Ex + mp.sqrt(2 / mp.pi)                   # coefficient of t
Eu = mp.sqrt(0.5) / mp.sqrt(2 * mp.pi)        # E relu(N(0, 1/2))
B = mp.mpf(1) / 2 * Eu                        # P(x>0) E u
print('A =', mp.nstr(A, 8), ' B =', mp.nstr(B, 8), ' 3/sqrt(2pi) =', mp.nstr(3 / mp.sqrt(2 * mp.pi), 8),
      ' 1/(4 sqrt pi) =', mp.nstr(1 / (4 * mp.sqrt(mp.pi)), 8))
for s1 in (-1, 1):
    roots = mp.polyroots([-B * s1, A, -1])
    print(f's1={s1:+d}: roots of chi1bar =', [mp.nstr(r, 8) for r in roots])

rng = np.random.default_rng(7)
d = 3
xi = np.array([1.0, -0.4, 0.7])
xi = xi / np.linalg.norm(xi) * np.sqrt(d)     # Var Z^{U xi} = 1 with U ~ N(0, 1/d)


def run(n, t, W=None, U=None, R0=None):
    U = rng.normal(0, 1 / np.sqrt(d), (n, d)) if U is None else U
    R0 = rng.normal(size=n) if R0 is None else R0
    W = rng.normal(0, 1 / np.sqrt(n), (n, n)) if W is None else W
    x = np.maximum(U @ xi, 0)
    u = np.maximum(W @ x, 0)
    R, c, al = R0.copy(), np.zeros(n), 0.0
    sg = []
    for step in range(2):
        y = x + al * u + c
        chi = R @ y / n - 1
        gR, gc, ga = chi * y / n, chi * R / n, chi * (R @ u) / n
        sg.append((np.sign(ga), np.sign(chi)))
        R, c, al = R - t * np.sign(gR), c - t * np.sign(gc), al - t * np.sign(ga)
    uc = u - u.mean()
    d3y = al * u + c
    S = d3y @ uc
    T0 = np.sign(R0) @ uc / n
    T1 = np.sign(R0 + t * (x > 0)) @ uc / n
    sig1 = sg[1][1]
    decomp = al * (u @ uc) / n + t * T0 - t * sig1 * T1
    rho = S / (np.linalg.norm(d3y) * np.linalg.norm(uc))
    return dict(s1=sg[0][0], s2=sg[1][0], sig1=sig1, al=al, rho=rho, err=abs(S / n - decomp), T1=T1, U=U, R0=R0)


for t in (0.8, 0.85, 0.93):
    for n in (2000, 8000):
        rs = [run(n, t) for _ in range(5)]
        print(f't={t} n={n}: s1={[int(r["s1"]) for r in rs]} s2={[int(r["s2"]) for r in rs]} '
              f'alpha2={[r["al"] for r in rs]} sqrt(n)|rho3|max={np.sqrt(n) * max(abs(r["rho"]) for r in rs):.2f} '
              f'decomp err max={max(r["err"] for r in rs):.1e}')
# outside I: t = 0.6 (alpha_2/t in {0, 2})
rs = [run(4000, 0.6) for _ in range(8)]
print('t=0.6 n=4000 alpha2/t =', [round(r['al'] / 0.6, 3) for r in rs], ' rho3 =', [round(r['rho'], 3) for r in rs])
# C6: E[T1 | U, R0] = 0, average over fresh W
r0 = run(3000, 0.85)
vals = [run(3000, 0.85, U=r0['U'], R0=r0['R0'])['T1'] for _ in range(300)]
print(f'C6: mean of T1 over 300 fresh W (U, R0 fixed) = {np.mean(vals):+.2e} +- {np.std(vals) / np.sqrt(300):.1e}')
