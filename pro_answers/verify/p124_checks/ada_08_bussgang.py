from ada_common import *
rng = np.random.default_rng(41)
Sig = np.array([[1, .6, -.3], [.6, 1, .1], [-.3, .1, 1.0]])
Lc = np.linalg.cholesky(Sig)
N = 20_000_000
acc = np.zeros((3, 3)); accz = np.zeros((3, 3)); cross = np.zeros((3, 3)); n_done = 0
for _ in range(10):
    z = rng.standard_normal((N//10, 3))@Lc.T
    s = np.sign(z); e = s-ALPHA*z
    acc += e.T@e; cross += e.T@z; n_done += N//10
acc /= n_done; cross /= n_done
th = ALPHA**2*(np.arcsin(Sig)-Sig)
wrong1 = (np.arcsin(Sig)-Sig)               # missing alpha^2 = 2/pi
wrong2 = 2*ALPHA**2*(np.arcsin(Sig)-Sig)
se = 1/np.sqrt(n_done)
print("MC cov(eps):\n", acc, "\nformula alpha^2(arcsin S - S):\n", th)
d = np.abs(acc-th).max()
check("(60) Cov eps = alpha^2 (arcsin Sigma - Sigma)", d < 4*se, "max abs dev %.2e (MC se ~ %.1e); wrong control (no alpha^2) dev %.3f ; wrong (2 alpha^2) dev %.3f" % (d, se, np.abs(acc-wrong1).max(), np.abs(acc-wrong2).max()))
check("(60) E[eps z^T]=0", np.abs(cross).max() < 4*se, "max |E eps z^T| = %.2e" % np.abs(cross).max())
check("alpha^2 = 2/pi, E[sign z_i sign z_j] = (2/pi) arcsin Sigma", abs(ALPHA**2-2/np.pi) < 1e-15, "alpha^2=%.12f" % ALPHA**2)
finish()
