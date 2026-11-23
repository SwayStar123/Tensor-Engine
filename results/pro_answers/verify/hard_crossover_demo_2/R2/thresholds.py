"""Share s needed for a fan target, kappa from the declared law, and the run-long noise-side bound."""
import io, contextlib, math, numpy as np
from scipy.optimize import brentq
with contextlib.redirect_stdout(io.StringIO()):
    import fan_spike as fs, model
pi2, pi3 = fs.pi2, fs.pi3
print("## s needed so that the step-1 fan h = (pi/2) P_eff(s) - 1 <= target (P0 = 1/pi2 = 129.3)")
for label, f in (("white cotangents, exact closed form", lambda s: fs.closed_white(s, pi2)),
                 ("common-mean cotangent gamma=0.0077, P=1024", lambda s: fs.closed_general(s, pi2 + 1 / 1024, pi3, 0.0077, 1024)[0]),
                 ("common-mean cotangent gamma=0.0077, P=262144", lambda s: fs.closed_general(s, pi2, pi3, 0.0077, 262144)[0]),
                 ("noise side 1.0087 P_x(s) - 1 (accumulated, T2.2)", None)):
    out = []
    for h in (128.2, 71, 56.6, 51, 12):
        if f is None:
            g = lambda s: 1.0087 / (s * s + (1 - s * s) * pi2) - 1 - h
        else:
            g = lambda s: math.pi / 2 / f(s) - 1 - h
        out.append(f"h<={h}: " + (f"s>={brentq(g, 1e-6, 0.999):.3f}" if g(1e-6) > 0 else "s>=0"))
    print(f"  {label}: " + "  ".join(out))
print("## kappa^2 = 1 - psi(c), c^2 = (1-sigma) bulk/(sigma tau); sigma_wo = pi2/(pi2 + a H_S/S), tau = 1 + B S pi2' ")
H = lambda S: sum(1 / q for q in range(1, S + 1))
for B, S in ((8, 64), (8, 128), (256, 1024)):
    for a_att in (1.0, math.e):
        sigma = pi2 / (pi2 + a_att * H(S) / S)
        tau = 1 + B * S * pi2
        c2 = (1 - sigma) / (sigma * tau)
        print(f"  B={B} S={S} attention count factor {a_att:.2f}: sigma_wo={sigma:.3f} tau={tau:.1f} kappa_o={math.sqrt(1 - fs.psi(math.sqrt(c2))):.3f}")
print("## token-input reader at init, population limit: cos^2 = pi2 gamma/(pi2 gamma + theta), theta = b_2c = 2.4079e-4:", round(math.sqrt(pi2 * 0.0077 / (pi2 * 0.0077 + 2.4079e-4)), 3))
print("## run-long noise-side count: 1/P_x,run = sum_t w_t^2 / P_x(s_t) / sum_t w_t^2, s_t = pi2-level before k*, s_min after")
for steps, name in ((512, "demo"), (256, "TRAIN")):
    w = np.array([model.sched(t, steps) for t in range(steps)])
    for kstar in (4, 7, 10):
        for smin in (0.31, 0.5):
            inv = (w[:kstar] ** 2).sum() * pi2 + (w[kstar:] ** 2).sum() * (smin ** 2 + (1 - smin ** 2) * pi2)
            px = (w ** 2).sum() / inv
            print(f"  {name}: k*={kstar} s_min={smin}: weight before k* {(w[:kstar]**2).sum()/(w**2).sum():.4f}  P_x,run={px:.2f}  h<= {1.0087*px-1:.2f}")
