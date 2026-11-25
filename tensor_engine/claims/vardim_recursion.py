"""Executable reading of `cdc_master_real_ratios`: the real-ratio Z_VarDim recursion of `VardimReal.Spec.stage` /
`Stage.step` / `Spec.realLimit` (RealRecursion.lean) for a small program, Gaussian expectations by Gauss–Hermite
quadrature (correlated hats through an eigen-factor of their covariance)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..gaussian_quadrature import normal_nodes


@dataclass(frozen=True)
class Instruction:
    """sigma_k phi_k(0, .) of the history (earlier rows of the input class) of a MatMul of `mat` (transposed iff `tr`)."""
    mat: int
    tr: bool
    sigma: float
    phi: Callable[[np.ndarray], np.ndarray]  # boundary: float — numeric quadrature evaluator


@dataclass(frozen=True)
class Program:
    source: dict      # matrix -> class of its columns (inputs of the forward use)
    target: dict      # matrix -> class of its rows
    instructions: tuple

    def input_class(self, k):
        i = self.instructions[k]
        return (self.target if i.tr else self.source)[i.mat]

    def output_class(self, k):
        i = self.instructions[k]
        return (self.source if i.tr else self.target)[i.mat]


class Recursion:
    """The Z_VarDim recursion at class sizes rho (`VardimReal.Spec.stage`), expectations by quadrature."""

    def __init__(self, program: Program, rho: dict, nodes: int):  # boundary: float — numeric quadrature evaluator
        self.p, self.rho = program, rho
        self.T = len(program.instructions)
        self.cov, self.coef = np.zeros((self.T, self.T)), np.zeros((self.T, self.T))
        self.z, self.w = normal_nodes(nodes)
        for k in range(self.T):
            self._step(k)

    def _aspect(self, k):
        return self.rho[self.p.output_class(k)] / self.rho[self.p.input_class(k)]

    def _hat_scale(self, k):
        i = self.p.instructions[k]
        return self.rho[self.p.input_class(k)] / self.rho[self.p.source[i.mat]]

    def _same_class(self, k, l):
        a, b = self.p.instructions[k], self.p.instructions[l]
        return a.mat == b.mat and a.tr == b.tr

    def _reverse(self, k, i):
        a, b = self.p.instructions[k], self.p.instructions[i]
        return i < k and a.mat == b.mat and a.tr != b.tr

    def _hats(self, k):  # boundary: float — numeric quadrature evaluator
        """Quadrature points of the first k hats and their weights."""
        if k == 0:
            return np.zeros((1, 0)), np.ones(1)
        grid = np.stack(np.meshgrid(*([self.z] * k), indexing="ij"), -1).reshape(-1, k)
        weight = np.prod(np.stack(np.meshgrid(*([self.w] * k), indexing="ij"), -1).reshape(-1, k), axis=1)
        values, vectors = np.linalg.eigh(self.cov[:k, :k])
        return grid @ (vectors * np.sqrt(np.clip(values, 0, None))).T, weight

    def _input(self, z: np.ndarray, i: int) -> np.ndarray:  # boundary: float — numeric quadrature evaluator
        """X_i from the rows Z_0.. (columns of z): the history of i's input class, zero elsewhere."""
        ins = self.p.instructions[i]
        history = np.stack([z[:, t] if self.p.output_class(t) == self.p.input_class(i) else np.zeros(len(z))
                            for t in range(i)], -1) if i else np.zeros((len(z), 0))
        return ins.sigma * ins.phi(history)

    def _row(self, h: np.ndarray, length: int) -> np.ndarray:  # boundary: float — numeric quadrature evaluator
        z = np.zeros((len(h), length))
        for j in range(length):
            z[:, j] = h[:, j] + sum(self.coef[j, i] * self._input(z, i) for i in range(j))
        return z

    def _step(self, k):  # boundary: float — numeric quadrature evaluator
        h, w = self._hats(k)
        z = self._row(h, k)
        x = [self._input(z, i) for i in range(k)]
        x_k = self._input(z, k)
        rev = [i for i in range(k) if self._reverse(k, i)]
        gram = np.array([[w @ (x[i] * x[j]) for j in rev] for i in rev]).reshape(len(rev), len(rev))
        b = np.array([w @ (h[:, i] * x_k) for i in rev])
        a = np.linalg.pinv(gram, rcond=1e-12) @ b / self._aspect(k) if rev else b
        self.coef[k, rev] = a
        for j in range(k + 1):
            if self._same_class(k, j):
                xj = x_k if j == k else x[j]
                self.cov[k, j] = self.cov[j, k] = self._hat_scale(k) * (w @ (x_k * xj))

    def limit(self, c, psi) -> float:  # boundary: float — numeric quadrature evaluator
        """E psi(class-c row of the T instructions) over the hats."""
        h, w = self._hats(self.T)
        row = self._row(h, self.T)
        row[:, [k for k in range(self.T) if self.p.output_class(k) != c]] = 0
        return float(w @ psi(row))


def real_ratio_limit(constants, *, program: Program, rho: dict, c, psi, nodes: int) -> float:
    """E psi(Z_rho) on class c (the claim's limit `S.realLimit rho c psi`)."""
    return Recursion(program, rho, nodes).limit(c, psi)
