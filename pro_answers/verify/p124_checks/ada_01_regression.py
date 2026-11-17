from ada_common import *
rng = np.random.default_rng(7)
# (45) direct: fixed U, many columns
m, K, n = 5, 3, 600000
U = rng.standard_normal((m, K)); A0 = U@U.T/K; T = BETA2*np.eye(m)+ALPHA**2*A0
V = rng.standard_normal((n, K)); Gm = U@V.T; E = rng.standard_normal((m, n))
W = (ALPHA*Gm/np.sqrt(K)+BETA*E)/np.sqrt(n)
Cgw = Gm@W.T/n          # E[g w^T] per column
Cww = W@W.T/n           # E[w w^T] per column (=T/n)
coef = Cgw@np.linalg.inv(Cww)
target = ALPHA*np.sqrt(n*K)*A0@np.linalg.inv(T)
wrong = ALPHA*np.sqrt(n*K)*A0@T   # control
e1 = np.abs(coef-target).max()/np.abs(target).max(); e2 = np.abs(coef-wrong).max()/np.abs(target).max()
check("(45) regression matrix, sample cov vs alpha sqrt(nK) A0 T^-1", e1 < 0.01, "max rel dev %.4g ; wrong-variant (A0 T) dev %.3g" % (e1, e2))
# (46) paired MC for nonlinear phi
def run(m, n, K, N, phi, tag):
    d = []; dw = []; dw2 = []
    for _ in range(N):
        U = rng.standard_normal((m, K)); V = rng.standard_normal((n, K)); G = U@V.T
        W = (ALPHA*G/np.sqrt(K)+BETA*rng.standard_normal((m, n)))/np.sqrt(n)
        A0 = U@U.T/K; T = BETA2*np.eye(m)+ALPHA**2*A0
        Ph = phi(W)
        lhs = (G*Ph).sum()
        M = np.linalg.solve(T, A0)
        rhs = ALPHA*np.sqrt(n*K)*np.sum(M*(Ph@W.T))
        wr = ALPHA*np.sqrt(n*K)*np.sum((A0@T)*(Ph@W.T))
        d.append(lhs-rhs); dw.append(lhs-wr); dw2.append(lhs)
    d = np.array(d); dw = np.array(dw)
    z = d.mean()/(d.std()/np.sqrt(N)); zw = dw.mean()/(dw.std()/np.sqrt(N))
    check("(46)-type identity %s (m,n,K)=(%d,%d,%d)" % (tag, m, n, K), abs(z) < 3.5, "mean lhs=%.4f mean diff=%.4g z=%.2f ; wrong-variant (A0T) z=%.1f" % (np.mean(dw2), d.mean(), z, zw))
F = lambda W: ns_matrix(W)
for (m, n, K) in [(8, 6, 3), (6, 10, 4), (10, 10, 10)]:
    run(m, n, K, 30000, F, "phi=NS5")
    run(m, n, K, 30000, lambda W: np.tanh(3*W)**3, "phi=tanh^3")
# (46) explicit spectral form: W F(W)^T = B^{1/2} p(B^{1/2}/sqrt trB)
W = rng.standard_normal((7, 9))
Fw = ns_matrix(W)
Bh = W@W.T
ev, evec = np.linalg.eigh(Bh)
sq = np.sqrt(ev)
rhs = (evec*(sq*p(sq/np.sqrt(ev.sum())))) @ evec.T
check("(46) W F(W)^T = B^{1/2} p(B^{1/2}/sqrt(tr B))", np.abs(W@Fw.T-rhs).max() < 1e-5*np.abs(rhs).max(), "max abs dev %.3g (scale %.3g)" % (np.abs(W@Fw.T-rhs).max(), np.abs(rhs).max()))
finish()
