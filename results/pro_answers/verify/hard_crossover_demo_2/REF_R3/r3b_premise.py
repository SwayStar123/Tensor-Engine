"""Referee: is 'cotangent independent of the coordinates' needed? Gaussian coordinates (B1 base case), token batch;
d_{p,i} = g_{y_p,i} + kappa * x_p . r_i / sqrt(n). Law = Gaussian estimand on the realised token sums D (per draw),
direct = sign-step A^2 backed out. kappa=0 is the control."""
import numpy as np, math
rng = np.random.default_rng(4242)
V, P, R, n = 24, 240, 48, 96
p = np.arange(1, V+1.0)**-1.1; p /= p.sum(); q = rng.dirichlet(np.ones(V)*0.3, V)
x = rng.choice(V, P, p=p); y = np.array([rng.choice(V, p=q[u]) for u in x]); c = np.bincount(x, minlength=V).astype(float)
g = rng.standard_normal((R, V)); g -= g.mean(1, keepdims=True); Z = np.eye(V)[x]; Dm0 = g[:, y]@Z
r = rng.standard_normal((R, n))
for kappa in (0.0, 0.3, 1.0, 3.0):
    A2, law = [], []
    for _ in range(4000):
        X = rng.standard_normal((V, n))
        Dm = Dm0 + kappa*(r@X.T)/math.sqrt(n)*c[None, :]
        U = np.sign(Dm@X); A2.append((((U@X.T)**2*c).sum(1)/P).mean())
        law.append(((c*Dm**2).sum(1)/(Dm**2).sum(1)).mean()/P)
    A2 = np.array(A2); C = (A2.mean()-n)/(n*(n-1)); se = A2.std(ddof=1)/math.sqrt(len(A2))/(n*(n-1))
    inv = C*math.pi/2; sei = se*math.pi/2
    print(f"kappa={kappa}: law (realised d) 1/P_eff {np.mean(law):.5f}  direct {inv:.5f} +- {sei:.5f}  z {(inv-np.mean(law))/sei:+.1f}")
