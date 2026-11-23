"""Recode the demo-shape rows from the DETAILS §2 closed forms (kernels: R4's demo_B256.out MEAN; kappas recomputed)."""
import json, math
c, nu, s0sq, V = 2 / math.pi, 256.0, 1 / 768, 50304
s0 = math.sqrt(s0sq)
k = json.loads(next(l for l in open("../R4/demo_B256.out") if l.startswith("MEAN")).split(" ", 1)[1])
pi2 = 0.007731721378934297
Ps, chi, XF, XH, Ph, Php, T, P = k["Ps_roe"], k["chiH"], k["XF"], k["XH"], k["Ph_unif_all"], k["Ph_pi"], k["T"], 262144
print(f"n2H = (1-pi2)/(Ps chi) = {(1-pi2)/(Ps*chi):.2f}; with exact P_s {k['Ps_exact']:.1f}: {(1-pi2)/(k['Ps_exact']*chi):.1f}")
k1, k2, k3 = 0.24679, 0.40014, 0.24130
Kmlp = 4 * (k1 + k2 + k3)
hJ_closed = (math.pi * Ps / 2) * 4 * (k2**2 / 2.75 + k1**2 + k3**2) / Kmlp**2   # n_g = 11n/4 for w2 rows' fan
def rows(n, K, hJ):
    sU2 = s0sq * (nu / n) ** 2
    hF = (nu / n) ** 2 * n * V * (1 + c * (n - 1) / Ph)
    hH = (nu / n) ** 2 * n * (1 + c * (n - 1) / Php)
    coh = nu**2 * K**2 / Ps
    inc = coh * hJ / n
    sF = s0sq * nu**4 * K**2 / Ps * (1 + (V + 1) / n) + sU2 * n * V * inc
    sH = s0sq * nu**4 * K**2 * ((1 + 1 / n) * chi + (1 - pi2) / (n * Ps)) + sU2 * n * (1 - pi2) * inc
    xF, xH = 2 * nu**3 * K * s0 * math.sqrt(c) * XF, 2 * nu**3 * K * s0 * math.sqrt(c) * XH
    gain = nu**2 * K * s0 * math.sqrt(T) / P
    return hF + sF + xF, hH + sH + xH, gain, sF / (hF + sF + xF), sH / (hH + sH + xH)
for lab, K, hJ in (("theory-only K_mlp, h_J closed", Kmlp, hJ_closed), ("1.85 K_mlp, h_J 17 (CPU-measured inputs)", 1.85 * Kmlp, math.pi * k["Ps_exact"] / 2 / 3.6)):
    r = {n: rows(n, K, hJ) for n in (256, 512, 1024, 2048)}
    sF = 0.5 * math.log2(r[2048][0] / r[256][0]) / 3
    sH = 0.5 * math.log2(r[2048][1] / r[256][1]) / 3
    e256, e2048 = math.log2(r[256][2] / r[256][1]), math.log2(r[2048][2] / r[2048][1])
    print(f"{lab}: h_J {hJ:.2f}; F share {r[256][3]:.2f}->{r[2048][3]:.2f}; H share {r[256][4]:.3f}->{r[2048][4]:.3f}; "
          f"secant F {sF:+.3f}, H {sH:+.4f}, |dZ|_H^2 {2*sH:+.4f}; gain {r[256][2]:.1f}; eta* 2^{e256:.2f}->2^{e2048:.2f} ({(e2048-e256)/3:+.3f}/doubling)")
# KDA gate n_gate with rho_R(0) = 2/768 + 3n/nu^2 as DETAILS states (the script used 2/768 only)
for Pd in (k["Ps_exact"], 129.3):
    rU = 0.25 * (1 + c * 63 / Pd)
    for n in (256, 2048):
        r0 = 2 / 768 + 3 * n / nu**2
        print(f"P_d {Pd:.1f} n {n}: rho_U {rU:.3f} rho_R(0) {r0:.4f} n_gate(0) {(math.pi*Pd/2)*(1+rU+r0):.0f}")
    for l in (1, 2):
        dz2 = 2 + (nu * l * Kmlp / 4) ** 2 / Ps
        print(f"   l {l}: dz2 {dz2:.0f} rho_R {s0sq*dz2:.3f} n_gate {(math.pi*Pd/2)*(1+rU+s0sq*dz2):.0f}  (with exact P_s in dz2: {(math.pi*Pd/2)*(1+rU+s0sq*(2+(nu*l*Kmlp/4)**2/k['Ps_exact'])):.0f})")
