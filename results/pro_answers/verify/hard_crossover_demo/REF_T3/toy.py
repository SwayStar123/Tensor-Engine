"""Referee toy (own code, numpy). Fixed Gaussian embedding e_x (n), hidden W (n x n, std n^-1/2, trained by sign steps
with lr eta0/n), relu*sqrt2, readout U (V x n, std 1/n, fixed or trained with lr eta_u/n). Teacher q(y|x) =
softmax(log pi_y + beta g_xy), pi Zipf(1) or uniform; inputs x ~ p_in over Vin tokens. Exact population loss.
A check of a premise (does the 1-step curvature/RMS set the multi-step lr optimum?), never an input."""
import math, sys, json, time
import numpy as np
C = 2/math.pi

class Toy:
    def __init__(self, n, V, Vin=64, P=64, zipf=True, beta=2.0, seed=0, train_u=False, dtype=np.float64):
        r = np.random.default_rng(1000 + seed)
        k = np.arange(1, V+1)
        self.pi = (1/k)/np.sum(1/k) if zipf else np.full(V, 1/V)
        tr = np.random.default_rng(7)                       # teacher shared across widths and seeds
        g = tr.standard_normal((Vin, V))
        lq = np.log(self.pi)[None, :] + beta*g
        self.q = np.exp(lq - lq.max(1, keepdims=True)); self.q /= self.q.sum(1, keepdims=True)
        self.pin = np.full(Vin, 1/Vin)
        self.n, self.V, self.Vin, self.P, self.train_u = n, V, Vin, P, train_u
        self.E = r.standard_normal((Vin, n)).astype(dtype)
        self.W = (r.standard_normal((n, n))/math.sqrt(n)).astype(dtype)
        self.U = (r.standard_normal((V, n))/n).astype(dtype)
        self.cq = np.cumsum(self.q, 1)
        self.brng = np.random.default_rng(2000 + seed)       # batch stream (common random numbers across lr)

    def batch(self):
        x = self.brng.integers(0, self.Vin, self.P)
        u = self.brng.random(self.P)
        y = np.minimum((self.cq[x] < u[:, None]).sum(1), self.V - 1)
        return x, y

    def fwd(self, X, W=None, U=None):
        W = self.W if W is None else W
        U = self.U if U is None else U
        A = X @ W.T
        Hh = math.sqrt(2)*np.maximum(A, 0)
        return A, Hh, Hh @ U.T

    def pop_loss(self, W=None, U=None):
        _, _, Z = self.fwd(self.E, W, U)
        Z = Z - Z.max(1, keepdims=True)
        lsm = Z - np.log(np.exp(Z).sum(1, keepdims=True))
        return float(-(self.pin[:, None]*self.q*lsm).sum())

    def grads(self, x, y):
        X = self.E[x]
        A, Hh, Z = self.fwd(X)
        Z = Z - Z.max(1, keepdims=True)
        sm = np.exp(Z); sm /= sm.sum(1, keepdims=True)
        dZ = sm.copy(); dZ[np.arange(len(y)), y] -= 1; dZ /= len(y)
        dA = (dZ @ self.U)*math.sqrt(2)*(A > 0)
        return dA.T @ X, dZ.T @ Hh, X, A, Hh, dZ

    def step(self, x, y, eta0, etau=0.0):
        GW, GU, *_ = self.grads(x, y)
        self.W = self.W - (eta0/self.n)*np.sign(GW)
        if self.train_u:
            self.U = self.U - (etau/self.n)*np.sign(GU)
