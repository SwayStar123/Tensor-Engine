# Mean-type sum: width mean of hidden preactivation h2(xi) at theta_{k-1} minus at theta_0, B=1, relu, sign/Adam on W and R.
import numpy as np
d = 2; b1, b2 = 0.9, 0.999
def run(n, opt, t, k, seed):
    rng = np.random.default_rng(seed)
    xi_u = np.array([1.0, 0.0])*np.sqrt(d); xi = np.array([0.3, np.sqrt(1-0.09)])*np.sqrt(d)
    U = rng.standard_normal((n, d))/np.sqrt(d)
    W0 = rng.standard_normal((n, n))/np.sqrt(n); W = W0.copy(); R = rng.standard_normal(n)
    x1u = np.maximum(U@xi_u, 0); x1 = np.maximum(U@xi, 0); st = {}
    for step in range(1, k):
        h2 = W@x1u; x2 = np.maximum(h2, 0); chi = R@x2/n - 1.0
        gW = np.outer((h2 > 0)*R*chi/n, x1u); gR = chi*x2/n
        for name, g, lr in (("W", gW, t/n), ("R", gR, t)):
            if opt == "sign": u = np.sign(g)
            else:
                m, v = st.get(name, (0*g, 0*g)); m = b1*m + (1-b1)*g; v = b2*v + (1-b2)*g*g; st[name] = (m, v)
                u = (m/(1-b1**step))/(np.sqrt(v/(1-b2**step)) + 1e-30)
            if name == "W": W = W - lr*u
            else: R = R - lr*u
    return np.mean((W - W0)@x1)
for opt in ("sign", "adam"):
    for k in (2, 3):
        out = []
        for t in (0.25, 0.5, 1.0):
            v = [run(3000, opt, t, k, s) for s in range(3)]
            out.append("t=%.2f mean/t=%.4f mean/t^2=%.4f" % (t, np.mean(v)/t, np.mean(v)/t**2))
        print(opt, "k=%d" % k, " | ".join(out), flush=True)
