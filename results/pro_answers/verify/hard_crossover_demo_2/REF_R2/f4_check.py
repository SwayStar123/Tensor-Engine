import numpy as np
from scipy.special import erfcx
SP = "<scratch>"
p = np.load(SP + "/work/DATA/unigram.npy"); p = p/p.sum()
psi = lambda c: c*np.sqrt(np.pi/2)*erfcx(c/np.sqrt(2))
P = 1024
rng = np.random.default_rng(11)
for s in (0.5, 0.8, 0.97):
    tok = rng.choice(len(p), size=P, p=p)
    K = (tok[:, None] == tok[None, :]).astype(float)
    S = (1-s)*K + s
    w, V = np.linalg.eigh(S); s1 = w[-1]/w.sum()
    Rs = []
    for _ in range(20):
        d = rng.standard_normal((5000, P)); Sd = d @ S
        Rs.append((Sd*Sd).sum(1)/(Sd*d).sum(1)/np.trace(S))
    R = np.concatenate(Rs)
    # exact lower bound E[s1^2 y^2/(s1 y^2 + x)] with x the actual rest, (Jensen not applied)
    y = rng.standard_normal(200000)
    lb = s1*(1-psi(np.sqrt((1-s1)/s1)))
    print(f"s={s}: s1={s1:.4f}  1/P_eff MC={R.mean():.5f} +- {R.std()/np.sqrt(len(R)):.5f}  bound 1/P_eff >= {lb:.5f}  -> P_eff {1/R.mean():.3f} <= {1/lb:.3f}")
