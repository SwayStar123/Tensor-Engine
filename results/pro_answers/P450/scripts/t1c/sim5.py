# In-law scalar gate under H_sym: y = x + alpha*u, f = <R,y>/n, alpha0 = 0, R ~ N(0,1). Train alpha (lr t) and R (lr t).
# Report Delta alpha at theta_1 and theta_2 over seeds (units of t).
import numpy as np, sys
def run(n, opt, t, seed, betas):
    rng = np.random.default_rng(seed); d = 3
    xi = rng.standard_normal(d)*0 + np.array([1.0, 0.5, -0.3]); xi *= np.sqrt(d)/np.linalg.norm(xi)
    x = np.maximum(rng.standard_normal((n, d))@xi/np.sqrt(d), 0)
    u = np.maximum(rng.standard_normal((n, n))@x/np.sqrt(n), 0)
    R = rng.standard_normal(n); a = 0.0; st = {}; b1, b2 = betas; out = []
    for step in (1, 2):
        y = x + a*u; f = R@y/n; chi = f - 1.0
        g = {"a": chi*(R@u)/n, "R": chi*y/n}
        for name in ("a", "R"):
            gg = g[name]
            if opt == "sign": up = np.sign(gg)
            elif opt == "lion":
                m = st.get(name, 0*gg); up = np.sign(b1*m + (1-b1)*gg); st[name] = b2*m + (1-b2)*gg
            else:
                m, v = st.get(name, (0*gg, 0*gg)); m = b1*m + (1-b1)*gg; v = b2*v + (1-b2)*gg*gg; st[name] = (m, v)
                up = (m/(1-b1**step))/(np.sqrt(v/(1-b2**step)) + 1e-30)
            if name == "a": a = a - t*up
            else: R = R - t*up
        out.append(a/t)
    return out
t = float(sys.argv[1]); n = int(sys.argv[2])
for opt, betas in (("sign", (0, 0)), ("lion", (0.9, 0.99)), ("adam", (0.9, 0.999)), ("adam", (0.1, 0.21))):
    vals = np.array([run(n, opt, t, s, betas) for s in range(16)])
    print(opt, betas, "Delta alpha/t at theta1:", np.round(vals[:, 0], 3), " at theta2:", np.round(vals[:, 1], 3), flush=True)
