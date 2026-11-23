"""Referee: F1, F3 (white Gaussian cotangents) and F4, dense-Gram MC with real unigram token counts; direct sign step."""
import numpy as np
from scipy.special import erfcx
SP = "<scratch>"
p = np.load(SP + "/work/DATA/unigram.npy"); p = p/p.sum()
psi = lambda c: c*np.sqrt(np.pi/2)*erfcx(c/np.sqrt(2))
P = 1024
def closed(s, q): return s + 2*(1-s)*q - (s + (1-s)*q)*psi(np.sqrt((1-s)/s))
print("s | 1/P0 | P_eff: MC(se) closed RoE(trS^2) F1 | top-share s1, F4 bound P_eff<= | sign-step P_eff(se), T1.1 on same Gram")
for s in (0.0, 0.1, 0.31, 0.5, 0.8):
    rng = np.random.default_rng(7)
    outs = []
    for rep in range(4):
        tok = rng.choice(len(p), size=P, p=p)
        K = (tok[:, None] == tok[None, :]).astype(float)
        S = (1-s)*K + s                                 # unit diagonal: trS = P
        q = K.sum()/P**2                                # in-batch 1/P0
        d = rng.standard_normal((4000, P))
        Sd = d @ S
        R = (Sd*Sd).sum(1)/(Sd*d).sum(1)/P
        ev = np.linalg.eigvalsh(S); s1 = ev[-1]/P
        F1 = s*s + 2*s*(1-s)*q + (1-s)**2*q
        RoE = (S*S).sum()/P**2
        bound = 1/(s1*(1-psi(np.sqrt((1-s1)/s1))))
        # direct sign step, n features
        n = 512
        uniq, inv = np.unique(tok, return_inverse=True)
        E = rng.standard_normal((len(uniq), n)); u = rng.standard_normal(n)
        X = np.sqrt(1-s)*E[inv] + np.sqrt(s)*u
        dd = rng.standard_normal((128, P))
        U = np.sign(dd @ X)
        A2 = ((U @ X.T)**2).mean(); sb = (X*X).mean()
        sign_P = (2/np.pi)*(n-1)/(A2/(n*sb) - 1)
        Sx = X @ X.T/n
        d2 = rng.standard_normal((2000, P)); Sd2 = d2 @ Sx
        t11 = np.trace(Sx)/((Sd2*Sd2).sum(1)/(Sd2*d2).sum(1)).mean()
        Sx0 = Sx - np.diag(np.diag(Sx)) + np.diag(np.diag(Sx))  # same
        outs.append((q, R.mean(), R.std()/np.sqrt(len(R)), closed(s, q) if s > 0 else q, RoE, F1, s1, bound, sign_P, t11))
    o = np.array(outs); m = o.mean(0); se = o.std(0)/2
    print(f"{s:.2f} | {m[0]:.5f} | {1/m[1]:7.2f}({se[1]/m[1]**2:.2f})  {1/m[3]:7.2f}  {1/m[4]:7.2f}  {1/m[5]:7.2f} | {m[6]:.3f} {m[7]:7.2f} | {m[8]:7.2f}({se[8]:.2f})  {m[9]:7.2f}")
