# B=2 version: psi = sign(sum_u chi_u r_u s_u) is not rank one. Train W (lr t/n) and R (lr t); U frozen.
import numpy as np, sys
d = 3
XI = np.array([[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.2, -0.5, np.sqrt(1-0.04-0.25)]])*np.sqrt(d)  # xi_1, xi_2, test
Y = np.array([1.0, -0.5])
b1, b2 = 0.9, 0.999
rms = lambda a: np.sqrt(np.mean(a*a))
def run(n, opt, t, k, seed):
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n, d))/np.sqrt(d)
    W0 = rng.standard_normal((n, n))/np.sqrt(n); W = W0.copy(); R = rng.standard_normal(n)
    X1 = np.maximum(U@XI.T, 0)          # n x 3
    st = {}
    for step in range(1, k):
        H2 = W@X1[:, :2]; X2 = np.maximum(H2, 0); f = R@X2/n; chi = f - Y
        dH = (H2 > 0)*R[:, None]*chi[None, :]/n
        gW = dH@X1[:, :2].T; gR = X2@chi/n
        for name, g, lr in (("W", gW, t/n), ("R", gR, t)):
            if opt == "sign": u = np.sign(g)
            elif opt == "adam":
                m, v = st.get(name, (0*g, 0*g)); m = b1*m + (1-b1)*g; v = b2*v + (1-b2)*g*g; st[name] = (m, v)
                u = (m/(1-b1**step))/(np.sqrt(v/(1-b2**step)) + 1e-30)
            else:
                m = st.get(name, 0*g); u = np.sign(b1*m + (1-b1)*g); st[name] = b2*m + (1-b2)*g
            if name == "W": W = W - lr*u
            else: R = R - lr*u
    D = W - W0; x = X1[:, 2]; S = D@x
    return rms(S)/(n*rms(D)*rms(x))
def limit(N=4000, seed=1):
    rng = np.random.default_rng(seed)
    G = XI@XI.T/d; L = np.linalg.cholesky(G + 1e-12*np.eye(3))
    cols = np.maximum(rng.standard_normal((N, 3))@L.T, 0)            # s = (x1(xi1), x1(xi2), x1(xi))
    K = cols[:, :2].T@cols[:, :2]/N                                    # relu kernel (MC) for h2 covariance
    # exact relu kernel instead of MC:
    def relu_k(a, b):
        ca = a@b/np.sqrt(a@a*b@b); ca = np.clip(ca, -1, 1)
        return np.sqrt(a@a*b@b)/d*(np.sqrt(1-ca**2) + (np.pi-np.arccos(ca))*ca)/(2*np.pi)
    K = np.array([[relu_k(XI[i], XI[j]) for j in range(2)] for i in range(2)])
    rows = rng.standard_normal((N, 2))@np.linalg.cholesky(K).T; Rr = rng.standard_normal(N)
    r = (rows > 0)*Rr[:, None]                                         # backward rows r_u = 1[h2_u>0] R
    chi = -Y
    psi = np.sign((r*chi[None, :])@cols[:, :2].T)                      # N_r x N_s
    num = np.sqrt(np.mean((psi@cols[:, 2]/N)**2)); den = np.sqrt(np.mean(psi**2))*np.sqrt(np.mean(cols[:, 2]**2))
    return num/den
print("limit rho_* (MC, two seeds):", limit(seed=1), limit(seed=2))
n = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
for opt in ("sign", "adam", "lion"):
    for t in (0.01, 0.1, 0.5, 2.0):
        row = []
        for k in (2, 3, 5):
            row.append("k=%d %.4f" % (k, np.mean([run(n, opt, t, k, s) for s in range(2)])))
        print(opt, "t=%.2f" % t, " ".join(row), flush=True)
