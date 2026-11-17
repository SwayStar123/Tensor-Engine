"""Supplement to brackets.py (5.4): where does the Gauss/Radau width stall as rho grows? Toy row T=3 and T=4, k up to 12."""
import mpmath as mp
from common import check, summary
from brk_lib import MomentTable, toy_R, gauss_from_moments, radau_from_moments, rule, exactness, truth_gh

inv2 = lambda z: z ** -2
for T, KM, dps in ((3, 12, 400), (4, 9, 300)):
    mp.mp.dps = dps
    MT = MomentTable(toy_R(T), 2 * KM)
    for rho2 in (16, 32, 64, 128):
        M = MT.moments(rho2)
        tru = truth_gh(toy_R(T), rho2, 120 if T == 3 else 52)
        ws, ok = [], True
        for k in range(1, KM + 1):
            xs, w, _ = gauss_from_moments(M, k)
            xr, wr, _ = radau_from_moments(M, k)
            G, R = rule(xs, w, inv2), rule(xr, wr, inv2)
            ok &= bool(min(w) > 0 and min(wr) > 0 and exactness(xs, w, M, 2 * k - 1) < 1e-30 and exactness(xr, wr, M, 2 * k) < 1e-30)
            ok &= float(G) <= tru + 1e-9 and float(R) >= tru - 1e-9
            ws.append(float(R - G))
        check(f"T={T} rho2={rho2} (v_max ~ {rho2 / 64 * 0.78:.2f}): valid rules, G <= truth <= R, k=1..{KM}", ok,
              f"truth {tru:.8f}; widths " + " ".join(f"{x:.2e}" for x in ws) + f"; last ratio {ws[-1] / ws[-2]:.3f}; rel width {ws[-1] / tru:.2e}")
summary()
