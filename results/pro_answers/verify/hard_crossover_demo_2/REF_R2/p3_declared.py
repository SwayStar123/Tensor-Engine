"""Referee: P3 recursion re-implemented; kappa from declared inputs only (P2 sigma/tau formulas), no choice."""
import math, numpy as np
from scipy.special import erfcx
SP = "<scratch>"
p = np.load(SP + "/work/DATA/unigram.npy"); p = p/p.sum(); PI2 = float((p*p).sum())
C1, RHO = math.sqrt(2/math.pi), 1/math.sqrt(3)
psi = lambda c: c*math.sqrt(math.pi/2)*float(erfcx(c/math.sqrt(2)))
H = lambda S: sum(1/q for q in range(1, S+1))
kap = lambda sig, tau, b=1.0: math.sqrt(1 - psi(math.sqrt((1-sig)*b/(sig*tau))))
def kappas(B, S):
    tau = 1 + B*S*PI2
    k_o = kap(PI2/(PI2 + H(S)/S), tau)
    k_v = kap(PI2, tau*S/H(S))
    return k_o, k_v
def s_of(lam, ko, kv, L=4):
    A = C1*ko*RHO*lam + C1**2*kv*RHO*lam + C1**2*ko*kv*lam**2
    coh, inc = 0.0, PI2/(1-PI2)
    for _ in range(L):
        m = math.sqrt((coh**2+inc)/(1+coh**2+inc)); coh += A*m; inc += (RHO*RHO*m)**2
    mu2 = coh**2 + inc
    return mu2/(1+mu2)
def sched(t, steps):
    w = max(1, round(steps*0.02))
    if t < w: return (t+1)/w
    pr = (t+1-w)/max(1, steps-w); return 0.1 + 0.9*(1+math.cos(math.pi*pr))/2
def Lam(t, steps, l2): return 2**(l2+8)*sum(sched(u, steps) for u in range(t))
def lamstar(ko, kv, target=0.5):
    lo, hi = 0.0, 60.0
    for _ in range(80):
        mid = (lo+hi)/2; lo, hi = (mid, hi) if s_of(mid, ko, kv) < target else (lo, mid)
    return hi
runs = {  # (B, S, steps, log2 lr): measured s_t of the head input from R2/NUM2 logs
 "w128 S64 B8 lr-8": (8, 64, 256, -8, {2: .023, 3: .078, 4: .359, 5: .843, 8: .978}),
 "w64 S64 B8 lr-8": (8, 64, 256, -8, {2: .030, 3: .126, 4: .583, 5: .904, 8: .978}),
 "w128 S64 B8 lr-9": (8, 64, 256, -9, {4: .058, 5: .176, 6: .454, 7: .749, 8: .888}),
 "w128 S64 B8 lr-7": (8, 64, 256, -7, {2: .059, 3: .484, 4: .937}),
 "w128 S64 B8 demo-sched lr-8": (8, 64, 512, -8, {5: .176, 6: .515, 7: .837, 8: .940}),
 "w128 S64 B2 lr-8": (2, 64, 256, -8, {4: .080, 5: .232, 6: .603, 7: .843}),
 "w128 S16 B8 lr-8": (8, 16, 256, -8, {4: .075, 5: .271, 6: .594, 7: .798}),
 "w256 S128 B8 lr-8": (8, 128, 256, -8, {2: .035, 3: .191, 4: .775, 5: .949}),
 "w256 S128 B8 lr-9": (8, 128, 256, -9, {3: .037, 4: .128, 5: .456, 6: .808}),
 "w256 S128 B8 lr-7": (8, 128, 256, -7, {2: .151, 3: .862}),
}
for name, (B, S, steps, l2, meas) in runs.items():
    ko, kv = kappas(B, S)
    cells = []
    for t, sm in meas.items():
        L = Lam(t, steps, l2); cells.append(f"t{t}(L{L:.2f}): {s_of(L, ko, kv):.3f}/{sm:.3f}")
    # measured Lambda* by log-odds interpolation between bracketing t
    ts = sorted(meas); lm = None
    for a, b in zip(ts, ts[1:]):
        if meas[a] < .5 <= meas[b]:
            la, lb = Lam(a, steps, l2), Lam(b, steps, l2); ga, gb = math.log(meas[a]/(1-meas[a])), math.log(meas[b]/(1-meas[b]))
            lm = la + (lb-la)*(0-ga)/(gb-ga)
    print(f"{name}: k_o={ko:.3f} k_v={kv:.3f} Lam*_model={lamstar(ko, kv):.2f} Lam*_meas={lm if lm is None else round(lm,2)} | " + "; ".join(cells))
print("demo B256 S1024:", "k_o=%.3f k_v=%.3f" % kappas(256, 1024), "Lam*(0.5)=%.3f Lam*(0.1)=%.3f" % (lamstar(*kappas(256, 1024)), lamstar(*kappas(256, 1024), target=0.1)))
# k* at the demo schedule for base lr 2^-7..2^-11 and Lam* values
def kstar(L, l2, steps=512):
    t = 0
    while Lam(t, steps, l2) < L: t += 1
    return t
for Ls in (0.80, 1.1, 1.6, 2.57, 3.5):
    print(f"Lam*={Ls}: k* at log2 lr -7..-11: " + " ".join(str(kstar(Ls, l2)) for l2 in (-7, -8, -9, -10, -11)))
# noise weight before k*
w = np.array([sched(t, 512) for t in range(512)])
print("demo noise weight (sum w^2 before k* / total):", {k: round(float((w[:k]**2).sum()/(w**2).sum()), 4) for k in (4, 7, 10, 15, 26)})
print("lr weight (sum w before k*/total):", {k: round(float(w[:k].sum()/w.sum()), 4) for k in (4, 7, 10)})
for smin in (0.5, 0.31, 0.2, 0.1, 0.05):
    for k in (10,):
        inv = (w[:k]**2).sum()*PI2 + (w[k:]**2).sum()*(smin**2 + (1-smin**2)*PI2)
        px = (w**2).sum()/inv
        print(f"s_min={smin}: P_x,run={px:.2f} h<= {1.0087*px-1:.2f}")
