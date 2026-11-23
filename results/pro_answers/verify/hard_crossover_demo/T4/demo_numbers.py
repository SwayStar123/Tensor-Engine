"""Target 4 numbers at the demo shape, from the refereed laws and the real-corpus statistics. Nothing fitted."""
import math
W = (256, 512, 1024, 2048)
TAU = 0.083
c = 2 / math.pi

def h_of(p): return math.pi * p / 2 - 1
def amp(n, h): return math.sqrt(1 + h / n)          # eta*A up to a width-flat factor (lr ~ 1/n, A^2 ~ n(n+h))
def secant(h, a=256, b=2048): return math.log2(amp(b, h) / amp(a, h)) / math.log2(b / a)
def doublings(h): return [math.log2(amp(2 * n, h) / amp(n, h)) for n in W[:-1]]
def row(name, p=None, h=None):
    h = h_of(p) if h is None else h
    s = secant(h)
    d = doublings(h)
    print(f"{name:46s} P_eff {'' if p is None else format(p, '6.1f'):>6} h {h:6.1f}  F-drift {-s:+.3f} (2F {-2*s:+.3f}) "
          f"doublings {' '.join(format(-x, '.3f') for x in d)}  step(2048)/step(256) {amp(2048, h)/amp(256, h):.3f}  "
          f"{'within' if -s <= TAU else 'OUTSIDE'} tau; 2F {'within' if -2*s <= TAU else 'OUTSIDE'}")

print("== step 1, own action, real law, B=256 x S=1024 (P300 law; counts from T1 + referee) ==")
for name, p in [("gaussian-row reference (exact, real windows)", 40.2), ("w1/w3 low", 46.5), ("w1/w3 high", 47.9),
                ("w2 low (direct sign MC)", 54.0), ("w2 high", 57.7), ("head uniform rows (real windows)", 46.6),
                ("head target-weighted rows", 74.3), ("wv low (roe)", 33.0), ("wv high (exact est.)", 41.0),
                ("wo upper", 15.6), ("collision only, independent cotangents", 134.9),
                ("uniform ids (diagnosis law)", 42206.0)]:
    row(name, p)
print("h at which the 256->2048 secant equals tau under F:", end=" ")
lo, hi = 1.0, 1e5
for _ in range(80):
    m = (lo + hi) / 2
    lo, hi = (m, hi) if -secant(m) < TAU else (lo, m)
print(f"{lo:.1f} (P_eff {(lo+1)*2/math.pi:.1f});  under Q (=2F):", end=" ")
lo, hi = 1.0, 1e5
for _ in range(80):
    m = (lo + hi) / 2
    lo, hi = (m, hi) if -2 * secant(m) < TAU else (lo, m)
print(f"{lo:.1f} (P_eff {(lo+1)*2/math.pi:.1f})")

print("\n== past step 1: accumulated fresh action (T2 L4), token-level kernel numbers of the real corpus ==")
pi2, pi3, b2, b3, b1 = 0.0077317, 2.3625e-4, 2.5398e-4, 7.1023e-6, 0.062966
Px, PG, PGc = 1 / pi2, b2 / b3, 2.4079e-4 / 6.8486e-6
c2c2 = 0.979326 / 0.985347 ** 2
print(f"P_x = 1/pi_2 = {Px:.1f}; P_G = b2/b3 = {PG:.2f} (centred {PGc:.2f}; replica 35.72); c2/c^2 = {c2c2:.5f}")
for rho2, label in [(40.84, "replica rho^2 at P=262144"), (66.5, "multinomial rho^2")]:
    h1 = (math.pi / 2) * (1 + rho2) / (rho2 / PG + 1 / Px) - 1
    print(f"  {label}: T_mix = {PG/(rho2*Px):.4f} steps; step-1 roe fan h(1) = {h1:.1f}")
print(f"  noise-only limit h = {c2c2*Px-1:.1f}; signal limits h_inf in [{PG-1:.1f}, {math.pi/2*PG-1:.1f}] "
      f"(centred [{PGc-1:.1f}, {math.pi/2*PGc-1:.1f}])")
for h in (PG - 1, math.pi / 2 * PG - 1, c2c2 * Px - 1):
    row(f"  accumulated fan h={h:.1f}", h=h)

print("\n== logits read, one stream writer (m = n), T3 count law; Frobenius (uniform softmax) vs curvature metric ==")
def R(n, PJ, Veff, Q=None, kappa=1.0):
    m = kappa * n
    Q = PJ * Veff if Q is None else Q
    return 1 + c * (n - 1) / PJ + c * (m - 1) / Veff + c * (m - 1) * (n - 1) / Q
VH = (1 - pi2) / (pi2 - pi3)
print(f"V_eff^H at pi = unigram: (1-pi2)/(pi2-pi3) = {VH:.1f}")
for PJ in (40.2, 47.0, 56.0, 74.3, 134.9):
    for name, V in (("Frobenius V=50304", 50304.0), (f"curvature V^H={VH:.0f}", VH)):
        rms = [math.sqrt(R(n, PJ, V)) / n for n in W]
        sl = [math.log2(rms[i + 1] / rms[i]) for i in range(3)]
        print(f"  P^J {PJ:6.1f} {name:22s} slopes/doubling {' '.join(format(x, '+.3f') for x in sl)} mean {sum(sl)/3:+.3f} "
              f"2048/256 {rms[-1]/rms[0]:.3f}  n1 {(math.pi/2)/(1/PJ+1/V):.0f} n2 {PJ+V:.0f}")
