"""Referee: wo-type read on synthetic causal attention. Input x_p = sum_s a_ps xi_{tok_s}, xi Gaussian per token
(orthogonal embeddings); cotangent d_p = w_{y_p} - mean_y w_y (true targets, Gamma = 1[y=y'] - 1/V) or white (Gamma=I).
1/P_eff = E[d'S^2d/d'Sd]/tr S, S = W W', W = A Z. Exact via A1 in factor form; one direct sign-step MC check."""
import numpy as np, math
from scipy.integrate import quad
rng = np.random.default_rng(777)
V, Sq = 64, 96
pz = np.arange(1, V+1.0)**-1.0; pz /= pz.sum()
T = 0.5*rng.dirichlet(np.ones(V)*0.1, V) + 0.5*pz[None, :]       # Markov chain, Zipf-ish marginal
def ratio_factor(W, Gam):
    """E[E'W'WE/E'E], E = W'd ~ N(0, W'Gam W) (= E[d'S^2d/d'Sd])."""
    Sig = W.T@Gam@W; Sig = Sig/np.trace(Sig); M = W.T@W
    lam, U = np.linalg.eigh(Sig); lam = np.maximum(lam, 0)
    a = lam*np.einsum('ik,ij,jk->k', U, M, U)
    f = lambda u: (lambda t: np.exp(-0.5*np.log1p(2*t*lam).sum())*(a/(1+2*t*lam)).sum())(u/(1-u))/(1-u)**2
    return quad(f, 0, 1, limit=400)[0]
def batch(B):
    toks = np.zeros((B, Sq+1), int)
    toks[:, 0] = rng.choice(V, B, p=pz)
    for t in range(Sq):
        cdf = np.cumsum(T[toks[:, t]], 1); toks[:, t+1] = (rng.random(B)[:, None] > cdf).sum(1)
    x, y = toks[:, :-1], toks[:, 1:]
    P = B*Sq; W = np.zeros((P, V))
    for b in range(B):
        L = rng.standard_normal((Sq, Sq)); L[np.triu_indices(Sq, 1)] = -np.inf
        A = np.exp(L - L.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
        Z = np.eye(V)[x[b]]; W[b*Sq:(b+1)*Sq] = A@Z
    yy = y.ravel(); Gam = (yy[:, None] == yy[None, :]).astype(float) - 1/V
    return W, Gam, x.ravel()
def direct(W, Gam, n=64, draws=300):
    """sign step: G = d' X (X = W Xi), A^2 = mean_p (U.x_p)^2; P_eff = (2/pi) D/C, C=(A^2-nD)/(n(n-1))."""
    P = len(W); Lg = np.linalg.eigh(Gam); Lr = Lg[1]*np.sqrt(np.maximum(Lg[0], 0))
    Dx = (W*W).sum()/P; acc = []
    for _ in range(draws):
        d = Lr@rng.standard_normal(P); Xi = rng.standard_normal((V, n)); X = W@Xi
        U = np.sign(d@X); acc.append(((X@U)**2).mean())
    acc = np.array(acc); C = (acc.mean()-n*Dx)/(n*(n-1)); se = acc.std(ddof=1)/math.sqrt(draws)/(n*(n-1))
    return (2/math.pi)*Dx/C, (2/math.pi)*Dx/C**2*se
for B in (2, 4, 8):
    res = []
    for rep in range(3):
        W, Gam, x = batch(B); P = len(W); trS = (W*W).sum()
        t_ = trS/ratio_factor(W, Gam); w_ = trS/ratio_factor(W, np.eye(P))
        pi2 = ((np.bincount(x, minlength=V)/P)**2).sum()
        res.append((t_, w_, (trS/P)/pi2))
    r = np.array(res)
    print(f"B={B} S={Sq}: true-target P_eff {r[:,0].mean():.2f} (reps {np.round(r[:,0],2)})  white P_eff {r[:,1].mean():.2f}  heuristic <s>/pi2 {r[:,2].mean():.2f}")
W, Gam, x = batch(4); trS = (W*W).sum()
for name, G in (("true", Gam), ("white", np.eye(len(W)))):
    pe, se = direct(W, G)
    print(f"direct sign check B=4 {name}: law P_eff {trS/ratio_factor(W, G):.2f}  direct {pe:.2f} +- {se:.2f}")
