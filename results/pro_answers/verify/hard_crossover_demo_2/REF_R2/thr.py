import numpy as np
from scipy.special import erfcx
from scipy.optimize import brentq
SP = "<scratch>"
p = np.load(SP + "/work/DATA/unigram.npy"); p = p/p.sum(); q = float((p*p).sum())
psi = lambda c: c*np.sqrt(np.pi/2)*erfcx(c/np.sqrt(2))
inv = lambda s: s + 2*(1-s)*q - (s+(1-s)*q)*psi(np.sqrt((1-s)/s))
for h in (128.2, 71, 56.6, 51, 12):
    g = lambda s: np.pi/2/inv(s) - 1 - h
    print(f"white exact closed form (P0=1/pi2={1/q:.1f}): h<={h}: s>={brentq(g, 1e-4, 0.999):.3f}")
# MC check at s=0.071 and 0.403, dense Gram with P = 2048 i.i.d. unigram tokens
rng = np.random.default_rng(3); P = 2048
for s in (0.071, 0.156, 0.403):
    vals = []
    for rep in range(3):
        tok = rng.choice(len(p), size=P, p=p); K = (tok[:, None] == tok[None, :]).astype(float); S = (1-s)*K + s
        d = rng.standard_normal((1500, P)); Sd = d @ S
        vals.append(((Sd*Sd).sum(1)/(Sd*d).sum(1)).mean()/P)
    print(f"s={s}: MC h = {np.pi/2/np.mean(vals)-1:.1f} (in-batch P0 differs from 1/pi2 at P=2048)")
