"""Finite-difference check of the hand-written jets and gradient (could fail: any sign/scale bug shows)."""
import numpy as np
from resmlp import Setup

for act in ("tanh", "silu"):
    st = Setup(act=act, L=3, ell=1)
    rng = np.random.default_rng(0)
    W = st.draw(24, 2, rng)
    W0, U, D, R = W
    B = st.B
    Delta = rng.standard_normal(U[1].shape)
    f, T, Wn = st.forward(W, st.X, Delta)
    def at(c):
        U2 = list(U); U2[1] = U[1] + c * Delta
        return st.forward((W0, U2, D, R), st.X)[0]
    h = 1e-4
    T_fd = (at(h) - at(-h)) / (2 * h)
    W_fd = (at(h) - 2 * at(0) + at(-h)) / h ** 2
    print(act, "jet1 rel err", np.abs(T - T_fd).max() / np.abs(T).max(), "jet2 rel err", np.abs(Wn - W_fd).max() / np.abs(Wn).max())
    # gradient of training loss
    f0, cache = st.forward(W, st.X)
    def loss(fv):
        ft = fv[:, :, :B]
        lse = np.log(np.exp(ft).sum(1))
        return (lse - ft[:, st.y[:B], np.arange(B)]).sum(1) / B  # per seed (S,)
    p = np.exp(f0[:, :, :B]); p /= p.sum(1, keepdims=True)
    r = p.copy(); r[:, st.y[:B], np.arange(B)] -= 1
    tcache = [(s[:, :, :B], y[:, :, :B], hh[:, :, :B]) for s, y, hh in cache]
    g = st.grad(W, tcache, r)
    dl = (loss(at(h)) - loss(at(-h))) / (2 * h)
    print(act, "grad rel err", np.abs((g * Delta).sum((1, 2)) - dl).max() / np.abs(dl).max())
