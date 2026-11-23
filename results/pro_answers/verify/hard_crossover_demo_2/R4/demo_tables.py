"""Demo-shape joint row from the leading-order closed form (demo.py kernels at B = 256, S = 1024; consts.py).
K scenarios: MLP groups only (derived), and x KFAC for the attention groups and the readers' non-aligned parts
(KFAC is the CPU-shape measured ratio: a numerical bracket, not an input of the closed form)."""
import json, math, sys
import consts as K
c = K.C; nu = 256.0; s0 = 1 / 768; V = 50304
pi2 = 0.007731721378934297
ker = json.loads(next(l for l in open("demo_B256.out") if l.startswith("MEAN")).split(" ", 1)[1])
Ps, Psx, chi, XF, XH, Ph, Phpi = ker["Ps_roe"], ker["Ps_exact"], ker["chiH"], ker["XF"], ker["XH"], ker["Ph_unif_all"], ker["Ph_pi"]
print(f"kernels: P_s roe {Ps:.2f} exact {Psx:.2f}; chi_H {chi:.4e}; n2H = (1-pi2)/(P_s chi_H) = {(1-pi2)/(Ps*chi):.1f}; X_F {XF:.4f} X_H {XH:.4e}; P_h {Ph:.1f} P_h^pi {Phpi:.1f}")
quad = 4 * (K.kap_w2**2 / (11 / 4) + K.kap_w1**2 + K.kap_w3**2) * math.pi / 2          # x 1/n
print(f"aligned amplitude K_mlp(4 blocks) = {4*K.K_mlp:.3f}; joint stream fan h_J = (pi P_s / 2) sum kappa^2 (n/n_g) / K^2 = {quad*Ps/(4*K.K_mlp)**2:.2f} (single group: {math.pi*Psx/2-1:.0f})")


def row(n, Ka, hJ):
    eU2, sU2 = (nu / n) ** 2, s0 * (nu / n) ** 2
    coh = nu**2 * Ka**2
    flu = coh / Ps * hJ / n
    hF = eU2 * n * V * (1 + c * (n - 1) / Ph); hH = eU2 * n * (1 + c * (n - 1) / Phpi)
    sF = sU2 * (coh / Ps * n * (n + 1 + V) + flu * n * V)
    sH = sU2 * (coh * (n * (n + 1) * chi + n * (1 - pi2) / Ps) + flu * n * (1 - pi2))
    xF = nu**3 * Ka * math.sqrt(s0 * c) * XF; xH = nu**3 * Ka * math.sqrt(s0 * c) * XH
    gain = nu**2 * Ka * math.sqrt(s0) * math.sqrt(ker["T"]) / 262144
    return (hF, sF, 2 * xF), (hH, sH, 2 * xH), gain, coh / Ps + flu


hJ_closed = quad * Ps / (4 * K.K_mlp) ** 2
for KF, hJ in ((1.0, hJ_closed), (1.5, hJ_closed), (1.5, math.pi * Psx / 2 / 4), (1.85, math.pi * Psx / 2 / 3.6)):
    Ka = 4 * K.K_mlp * KF
    print(f"\n== K = {KF} x K_mlp = {Ka:.2f}, joint stream fan h_J = {hJ:.1f}  (per position, per unit base lr^2; F summed over the V logits)")
    prev = None; first = None
    for n in (256, 512, 1024, 2048):
        F, H, gain, st = row(n, Ka, hJ)
        JF, JH = sum(F), sum(H)
        sl = "" if prev is None else f" | slope/doubling F {0.5*math.log2(JF/prev[0]):+.3f} H {0.5*math.log2(JH/prev[1]):+.3f}"
        print(f"  n {n:4d}: F head {F[0]:.4g} ({F[0]/JF:.2f}) stream {F[1]:.4g} ({F[1]/JF:.2f}) 2cross {F[2]:.3g} | H head {H[0]:.4g} ({H[0]/JH:.3f}) stream {H[1]:.5g} ({H[1]/JH:.3f}) 2cross {H[2]:.4g} ({H[2]/JH:.3f})"
              f" | rms(dh_L)^2 {st:.5g} | stream aligned gain {gain:.4g}, one-step eta* = gain/J_H {gain/JH:.3e} = 2^{math.log2(gain/JH):.2f}{sl}")
        prev = (JF, JH); first = first or (JF, JH)
    print(f"  secant 256->2048: F {0.5*math.log2(prev[0]/first[0])/3:+.3f}  H {0.5*math.log2(prev[1]/first[1])/3:+.3f} per doubling (RMS); curvature second moment J_H^2: {math.log2(prev[1]/first[1])/3:+.3f}")

print("\n== KDA gate at the demo shape: rho_R(l) = sigma0^2 rms(dz_l)^2 / lr^2, n_gate = (pi P_d / 2)(1 + rho_U + rho_R)")
for KF in (1.0, 1.5):
    for l in (0, 1, 2, 3):
        dz2 = 2.0 if l == 0 else (nu * l * K.K_mlp * KF) ** 2 / Ps + 2.0
        rhoR = s0 * dz2
        out = []
        for Pd in (Psx, 129.3):
            rhoU = 0.25 * (1 + c * 63 / Pd)
            out.append(f"P_d {Pd:.1f}: rho_U {rhoU:.2f} n_gate {(math.pi*Pd/2)*(1+rhoU+rhoR):.0f}")
        print(f"  K = {KF} K_mlp, block {l}: rms(dz_l)^2 {dz2:.5g}, rho_R {rhoR:.3g}; " + "; ".join(out))
