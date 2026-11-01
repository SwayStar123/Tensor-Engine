"""The real-ratio VarDim limit certified by `cdc_master_real_ratios` against the TP calculator's GaussianMatrix.

One irrational shape (rho_false = sqrt 2, rho_true = 1), the Lean witness `VardimReal.tanhSpec`: instruction 0 is
A tanh(1) and instruction 1 is A^T tanh(1 + Z_0), A from class false to class true. The test class is false with
psi = sum, so the certified value is E Z_1.

`Recursion` transcribes `VardimReal.Spec.stage` / `Stage.step` / `Spec.realLimit` (RealRecursion.lean) for any small
program, with Gaussian expectations by Gauss-Hermite quadrature. The engine value is the mean of the Z_1 particles of
`GaussianMatrix(rho = n_out / n_in)`, a Monte Carlo estimate.

Tolerances, fixed from theory before the comparison:
  * claim vs the hand-derived E[H_0 tanh(1 + H_0)] / (gamma_1 tanh 1): both are Gauss-Hermite sums of the same smooth
    (entire) integrand with 80 nodes, whose error is far below 1e-12; the bound is 1e-10.
  * engine vs claim: the engine's mean is Z-hat's mean (N(0, rho_1 mean(X_1^2) / N) over N output particles) plus the
    Z-dot term rho_1 * mean(u X_1) / mean(u^2), u the N(0, 1) leaves of A x_0 (the regression of X_1 on them, scaled
    by gamma_1^-1 = rho_1). The two are independent; by the delta method the ratio has standard deviation
    rho_1 sd(u X_1 - R u^2) / sqrt(N) with R = E[u X_1]. Averaging S seeds divides the total by sqrt(S); the bound is the
    two-sided normal quantile for a 1e-6 false-failure rate times that (the ratio's O(1/N) bias is below it by orders).
"""
import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Callable

import numpy as np
import pytest
import torch

from tensor_engine.claims import vardim
from tensor_engine.gaussian_quadrature import normal_nodes
from tensor_engine.tp.gaussian import GaussianMatrix

D = torch.float64
FALSE_FAILURE_RATE = 1e-6
NODES = 80


@dataclass(frozen=True)
class Instruction:
    """sigma_k phi_k(0, .) of the history (columns of earlier rows of the input class) of a MatMul of `mat` (transposed iff `tr`)."""
    mat: int
    tr: bool
    sigma: float
    phi: Callable[[np.ndarray], np.ndarray]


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

    def __init__(self, program: Program, rho: dict, nodes: int = NODES):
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

    def _hats(self, k):
        """Quadrature points of the first k hats and their weights."""
        if k == 0:
            return np.zeros((1, 0)), np.ones(1)
        grid = np.stack(np.meshgrid(*([self.z] * k), indexing="ij"), -1).reshape(-1, k)
        weight = np.prod(np.stack(np.meshgrid(*([self.w] * k), indexing="ij"), -1).reshape(-1, k), axis=1)
        values, vectors = np.linalg.eigh(self.cov[:k, :k])
        return grid @ (vectors * np.sqrt(np.clip(values, 0, None))).T, weight

    def _input(self, z: np.ndarray, i: int) -> np.ndarray:
        """X_i from the rows Z_0.. (columns of z): the history of i's input class, zero elsewhere."""
        ins = self.p.instructions[i]
        history = np.stack([z[:, t] if self.p.output_class(t) == self.p.input_class(i) else np.zeros(len(z))
                            for t in range(i)], -1) if i else np.zeros((len(z), 0))
        return ins.sigma * ins.phi(history)

    def _row(self, h: np.ndarray, length: int) -> np.ndarray:
        z = np.zeros((len(h), length))
        for j in range(length):
            z[:, j] = h[:, j] + sum(self.coef[j, i] * self._input(z, i) for i in range(j))
        return z

    def _step(self, k):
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

    def limit(self, c, psi) -> float:
        """E psi(class-c row of the T instructions) over the hats."""
        h, w = self._hats(self.T)
        row = self._row(h, self.T)
        row[:, [k for k in range(self.T) if self.p.output_class(k) != c]] = 0
        return float(w @ psi(row))


RHO = {False: math.sqrt(2), True: 1.0}
TANH_PROGRAM = Program(
    source={0: False}, target={0: True},
    instructions=(Instruction(0, False, 1.0, lambda u: np.tanh(1 + u.sum(-1))),
                  Instruction(0, True, 1.0, lambda u: np.tanh(1 + u.sum(-1)))))


def _certified():
    return Recursion(TANH_PROGRAM, RHO).limit(False, lambda u: u.sum(-1))


def test_claim_names_the_limit_it_certifies():
    assert "E psi(Z_rho)" in vardim.CDC_MASTER_REAL_RATIOS.statement
    assert "S.realLimit ρ c ψ" in vardim.CDC_MASTER_REAL_RATIOS.lean_identity
    assert "GaussianMatrix" in vardim.CDC_MASTER_REAL_RATIOS.used_by


def test_recursion_matches_the_hand_derived_value():
    """E Z_1 = E[H_0 tanh(1 + H_0)] / (gamma_1 tanh 1), H_0 ~ N(0, tanh^2 1), gamma_1 = rho_false / rho_true."""
    t, gamma = math.tanh(1), RHO[False] / RHO[True]
    nodes, weights = normal_nodes(NODES)
    h = t * nodes
    hand = float(weights @ (h * np.tanh(1 + h))) / (gamma * t)
    assert _certified() == pytest.approx(hand, abs=1e-10)


def _engine_means(rho_out_over_in, particles, seeds):
    means = []
    for seed in range(seeds):
        gen = torch.Generator().manual_seed(seed)
        a = GaussianMatrix("A", particles, particles, rho_out_over_in, gen)
        y, parity = a.apply(math.tanh(1) * torch.ones(particles, 1, dtype=D), {})
        z, _ = a.apply_t(torch.tanh(1 + y), parity)
        means.append(z.mean().item())
    return np.array(means)


def test_engine_gaussian_matrix_reproduces_the_certified_value():
    particles, seeds = 40000, 8
    rho_1 = RHO[True] / RHO[False]                        # GaussianMatrix rho = n_out / n_in of A
    nodes, weights = normal_nodes(NODES)
    x1 = np.tanh(1 + math.tanh(1) * nodes)
    r = float(weights @ (nodes * x1))
    var = rho_1 * float(weights @ x1 ** 2) / particles    # Z-hat: independent N(0, rho_1 E X_1^2) particles' mean
    var += rho_1 ** 2 * float(weights @ (nodes * x1 - r * nodes ** 2) ** 2) / particles   # Z-dot: ratio estimator
    tolerance = NormalDist().inv_cdf(1 - FALSE_FAILURE_RATE / 2) * math.sqrt(var / seeds)
    assert _engine_means(rho_1, particles, seeds).mean() == pytest.approx(_certified(), abs=tolerance)
