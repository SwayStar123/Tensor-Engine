# Small-eta check of Thm 1 for the cell DeltaW.x: x1 = relu(U xi) (U frozen), h2 = W x1, x2 = relu(h2), f = <R,x2>/n.
# Train W (lr eta/n) and R (lr eta) by sign / Adam(eps~0, bias-corrected) / Lion for k-1 steps, B=1, MSE target y.
# rho_k = rms_j((DeltaW x(xi))_j) / (n rms(DeltaW) rms(x(xi))). Prediction rho_* = (1+c)/sqrt(2 pi), c = corr(h_u, h_xi).
import numpy as np, sys
def run(n, opt, t, k, seed, c):
    rng = np.random.default_rng(seed)
    d = 2
    xi_u = np.array([1.0, 0.0])*np.sqrt(d); xi = np.array([c, np.sqrt(1-c*c)])*np.sqrt(d)
    U = rng.standard_normal((n, d))/np.sqrt(d)
    W0 = rng.standard_normal((n, n))/np.sqrt(n); W = W0.copy()
    R = rng.standard_normal(n); y = 1.0
    x1u = np.maximum(U@xi_u, 0); x1 = np.maximum(U@xi, 0)
    st = {}
    b1, b2 = 0.9, 0.999
    for step in range(1, k):
        h2 = W@x1u; x2 = np.maximum(h2, 0); f = R@x2/n; chi = f - y
        dh2 = (h2 > 0)*R*chi/n          # d f/d h2 scaled; gradient wrt W = outer(dh2, x1u)
        gW = np.outer(dh2, x1u); gR = chi*x2/n
        for name, g, lr in (("W", gW, t/n), ("R", gR, t)):
            if opt == "sign": u = np.sign(g)
            elif opt == "adam":
                m, v = st.get(name, (0*g, 0*g)); m = b1*m + (1-b1)*g; v = b2*v + (1-b2)*g*g; st[name] = (m, v)
                mh = m/(1-b1**step); vh = v/(1-b2**step); u = mh/(np.sqrt(vh) + 1e-30)
            elif opt == "lion":
                m = st.get(name, 0*g); u = np.sign(b1*m + (1-b1)*g); st[name] = b2*m + (1-b2)*g
            if name == "W": W = W - lr*u
            else: R = R - lr*u
    D = W - W0; S = D@x1
    rms = lambda a: np.sqrt(np.mean(a*a))
    return rms(S)/(n*rms(D)*rms(x1))
if __name__ == "__main__":
  pass
c = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
print("prediction rho_* =", (1+c)/np.sqrt(2*np.pi))
for opt in ("sign", "adam", "lion"):
    for t in (0.02, 0.2, 1.0):
        row = []
        for k in (2, 3, 4):
            vals = [run(2000, opt, t, k, s, c) for s in range(2)]
            row.append("k=%d %.4f" % (k, np.mean(vals)))
        print(opt, "t=%.2f" % t, " ".join(row))
