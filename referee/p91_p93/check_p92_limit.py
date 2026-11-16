"""P92 §3-4: the low-rank limit (3.1) with its rate, and the rank-one logarithm (4.2) and its generic indefiniteness (4.8).
J_delta = E D Phi_0(G_delta) (Gaussian-integration-free: pathwise Monte Carlo of the exact derivative)."""
import numpy as np
from jac import dphi, ray_average, lmin
from ns import phi

rng = np.random.default_rng(92)


def j_delta(F, shape, delta, N):
    d = F.shape[0]
    g = rng.standard_normal((N, F.shape[1])) @ F.T + np.sqrt(delta) * rng.standard_normal((N, d))
    D = dphi(g.reshape(N, *shape))
    return D.mean(0), D.std(0) / np.sqrt(N)


print("(3.1) k >= 2: J_delta -> e_k1 E_w D Phi_0(F w); operator-norm distance, MC se in brackets")
for shape, k in (((4, 4), 2), ((4, 4), 3), ((3, 5), 3)):
    d = shape[0] * shape[1]
    F = rng.standard_normal((d, k)) / np.sqrt(d)
    J0 = ray_average(F, shape, 40000, rng)
    for delta in (1e-2, 1e-3, 1e-4):
        Jd, se = j_delta(F, shape, delta * np.trace(F.T @ F) / d, 200000)
        dist = np.linalg.norm(Jd - J0, 2)
        print(f"  {shape} k={k} delta/(trFF/d)={delta:g}: |J_d - J_0| = {dist:.4f} (max se {se.max():.4f}); "
              f"lmin sym J_d {lmin(Jd):+.3f}, J_0 {lmin(J0):+.3f}")

print("(4.2) rank one: J_delta / log(1/delta) -> D Phi_0(A)/(s sqrt(2 pi)); compare log-slope on the transverse block")
shape = (3, 3)
A_ = rng.standard_normal(shape)
A_ /= np.linalg.norm(A_)
Dhat = dphi(A_[None])[0]
P = np.eye(9) - np.outer(A_.ravel(), A_.ravel())
pred = P @ Dhat @ P / np.sqrt(2 * np.pi)            # per unit log(1/delta), s = 1
Js = {}
for delta in (1e-4, 1e-8):
    Js[delta] = j_delta(A_.ravel()[:, None], shape, delta, 400000)[0]
slope = P @ (Js[1e-8] - Js[1e-4]) @ P / np.log(1e4)
rel = np.linalg.norm(slope - pred, 2) / np.linalg.norm(pred, 2)
print(f"  3x3 random A: |slope - predicted| / |predicted| = {rel:.3f}")
# (4.8): generic rank-one indefinite, lambda_min <= -c^2/(5A)
Aq = 3.4445 ** 5
for shape in ((2, 2), (3, 3), (4, 6)):
    for _ in range(5):
        A_ = rng.standard_normal(shape)
        A_ /= np.linalg.norm(A_)
        Dh = dphi(A_[None])[0]
        a = A_.ravel()
        Bv = Dh.T @ a            # D Phi_0(A)^T A = DQ(A) A projected? (4.7): D Phi_0 = DQ (I - A A^T), DQ self-adjoint
        DQa = dphi(A_[None] * 1.0)[0]
        Pp = np.eye(len(a)) - np.outer(a, a)
        # B_A = DQ(A) A; recover DQ(A) A from the derivative of the unnormalised Q along A: d/ds Q(sA) = DQ(A)A
        s = 1e-6
        def Qu(x):
            for _ in range(5):
                S_ = x @ x.T
                x = 3.4445 * x + (-4.775 * S_ + 2.0315 * S_ @ S_) @ x
            return x
        BA = ((Qu(A_ * (1 + s)) - Qu(A_ * (1 - s))) / (2 * s)).ravel()
        c = np.linalg.norm(Pp @ BA)
        ev = np.linalg.eigvalsh((Dh + Dh.T) / 2)
        assert ev[0] <= -c ** 2 / (5 * Aq) + 1e-9 and ev[-1] >= c ** 2 / (5 * Aq) - 1e-9
    print(f"  (4.8) {shape}: 5 random A, lmin sym D Phi_0(A) <= -c^2/(5A) holds (last: lmin {ev[0]:+.3f}, c^2/5A {c**2/(5*Aq):.2e})")
