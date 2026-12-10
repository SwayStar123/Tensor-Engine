"""T1 item 3: exact overshoot crossing at B*T = 1, plain CE, sign descent (= Adam = Lion at k = 2).

h = U xi (U n x 1, iid N(0,1), sign-trained, lr t), x = sin(h), y = RMSNorm(x), z = W y / n, W (V x n) iid N(0,1)
frozen, label 0. Limit: z_1 = -c(t) chi_ring/||chi_ring||, c(t) = sqrt(2/pi) E|cos Z| sin t / rms(x_1),
rms(x_1)^2 = cos^2 t E sin^2 Z + sin^2 t E cos^2 Z. S_2(t) = <chi(z_1), z_1> = -(1 - p_l) * margin, zero iff sin t = 0.
At t = pi: x_1 = -x_0 exactly at every n.
"""
import numpy as np
from scipy import integrate

V, lab = 5, 0
chir = np.full(V, 1 / V)
chir[lab] -= 1
nrm = np.linalg.norm(chir)
phi = lambda z: np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
Ecos = integrate.quad(lambda z: abs(np.cos(z)) * phi(z), -12, 12, limit=400)[0]
Es2 = (1 - np.exp(-2)) / 2
Ec2 = (1 + np.exp(-2)) / 2
print(f"E|cos Z| = {Ecos:.6f}")


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def S_limit(t):
    c = np.sqrt(2 / np.pi) * Ecos * np.sin(t) / np.sqrt(np.cos(t) ** 2 * Es2 + np.sin(t) ** 2 * Ec2)
    z = -c * chir / nrm
    p = softmax(z)
    return float((p - np.eye(V)[lab]) @ z)


def S_finite(n, t, seed):
    rng = np.random.default_rng(seed)
    h = rng.standard_normal(n)
    W = rng.standard_normal((V, n))
    x = np.sin(h)
    r = np.sqrt((x ** 2).mean())
    y = x / r
    z = W @ y / n
    chi = softmax(z) - np.eye(V)[lab]
    dy = W.T @ chi / n
    dx = (dy - y * (y @ dy) / n) / r
    dh = np.cos(h) * dx
    h1 = h - t * np.sign(dh)
    x1 = np.sin(h1)
    y1 = x1 / np.sqrt((x1 ** 2).mean())
    z1 = W @ y1 / n
    return float((softmax(z1) - np.eye(V)[lab]) @ z1)


print(" t       S_limit(t)   S_finite n=1e6 (2 seeds)")
for t in [0.5, 1.0, 2.0, 3.0, np.pi - 0.01, np.pi, np.pi + 0.01, 4.0, 6.0, 2 * np.pi]:
    fs = [S_finite(10 ** 6, t, s) for s in (1, 2)]
    print(f"{t:7.4f} {S_limit(t): .6f}   {fs[0]: .6f} {fs[1]: .6f}")
