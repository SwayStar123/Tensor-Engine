from pathlib import Path
# F3 limit: per held a, sum_c X_ac^2 (eta = 1) against Jensen's (512/pi)/(1 - D/K), on my K~ of (15,0), a few target draws
import numpy as np, torch, glob
K, R = 50304, 32
Kt = np.mean([torch.load(f).numpy() for f in sorted(glob.glob(str(Path(__file__).parent / "Kt_*.pt")))], 0)
w, V = np.linalg.eigh(Kt)
L = V*np.sqrt(np.clip(w, 0, None))
rng = np.random.default_rng(2)
p = 1/np.arange(1, K+1)
p /= p.sum()
for draw in range(4):
    y = rng.choice(K, R, p=p)
    cls = np.unique(y)
    D = len(cls)
    Z = rng.standard_normal((400000, 64)) @ L.T
    m = np.stack([Z[:, :R][:, y == c].sum(1) for c in cls], 1)
    s = Z[:, :R].sum(1)
    den = np.sqrt((m**2).sum(1) - s**2/K)
    X = -16*np.sqrt(2/np.pi)*(Z[:, R:, None]*(m/den[:, None])[:, None, :]).mean(0)     # (32 held, D)
    sx2 = (X**2).sum(1)
    b0 = ((X**2).sum(1) - X.sum(1)**2/K).mean()/K
    print("draw %d: D=%d  max_a sum_c X^2 = %.3e  bound %.3f;  b0 = %.3e  bound %.3e  (b0>=0: %s)" % (draw, D, sx2.max(), 512/np.pi/(1-D/K), b0, 512/np.pi/((1-D/K)*K), b0 >= 0))
