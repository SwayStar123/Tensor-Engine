"""Blind check, normalisation and depth: the first-step constants derived independently of the engine.

Limit: width n -> infinity inside the network (Gaussian coordinates, gradient independence), exact in the batch B,
the vocabulary M (token collisions), the classes V and the logit scale tau^2 = n sigma_v^2 ms(z) at the given n.

Forward, for two uses of the same token (kernel 1) or of distinct tokens (stream covariance c_l, mean square q_l):
  pre   h' = h + s f(N(h)):   q' = q + s^2 E phi^2,  c' = c + s^2 Phi(rho),  rho = c / q
  post  h' = N(h + s f(h)):   rho' = (rho + s^2 Phi(rho)) / (1 + s^2 E phi^2)
Backward, given the logit cotangents l_u = (softmax(y_u) - e_target) / B and their Gram Lam = <l_u, l_u'>: the loss
gradient at the stream has per-coordinate covariance sigma_v^2 Lam_uu' b_l(u, u') over the uses, with
  pre   b_L = 1 / q_L (final norm),  b_l = b_{l+1} (1 + s^2 chi_l / q_l),  chi = E phi'(a) phi'(a')
  post  b_L = 1,  bt_l = b_{l+1} / (1 + s^2 E phi^2) (at the pre-norm sum),  b_l = bt_l (1 + s^2 chi_l)
(the identity and branch paths are uncorrelated: the branch passes a fresh W^T).
Every parameter's gradient is then G_ij = k Sum_u e_ui psi_ui x_uj with e Gaussian of that covariance, so given the
boundary and the forward coordinates G_ij is Gaussian with variance k^2 sigma_v^2 Sum_uu' Lam b psi psi' x x':
  SGD   gain = lr E||G||_F^2,   step = lr E||G||_F (the row and column sums concentrate; the boundary does not)
  Adam  gain = lr sqrt(2/pi) E sqrt(variance) per entry,   step = lr sqrt(#entries with variance > 0)
The expectations over the boundary (tokens, targets, logits) and one row and one column coordinate are a seeded
quadrature by sampling (`DRAWS`), never a network run.
SGD function space: the group's tangent kernel concentrates to Theta_uu' (x) I_V, so df = -lr Theta l."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from cases import Case
from replica import BASE_WIDTH, rules

DRAWS = 400_000
_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(80)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()


def _fn(act: str, derivative: bool):
    if act == "tanh":
        return (lambda x: 1 - np.tanh(x) ** 2) if derivative else np.tanh
    return (lambda x: (x > 0).astype(float)) if derivative else (lambda x: np.maximum(x, 0.0))


def pair_mean(f, q: float, rho: float) -> float:
    """E f(a) f(a') for Gaussians of variance q and correlation rho."""
    if f.__name__ == "<lambda>" and rho < 1 and f(np.array([-1.0, 1.0])).tolist() == [0.0, 1.0]:
        return 0.25 + math.asin(rho) / (2 * math.pi)                # a step function's: the orthant probability
    x = math.sqrt(q) * _NODES[:, None]
    y = math.sqrt(q) * (rho * _NODES[:, None] + math.sqrt(max(1 - rho * rho, 0.0)) * _NODES[None, :])
    value = float((_WEIGHTS[:, None] * _WEIGHTS[None, :] * f(x) * f(y)).sum())
    return 0.0 if rho == 0 and abs(value) < 1e-12 else value            # an odd function's: exactly zero


class Kernels:
    """The forward and backward recursions of one case at one depth: per layer rho (distinct tokens' correlation at
    the branch input), the input mean square q, and the backward factors b[layer] = (same, distinct)."""

    def __init__(self, case: Case, depth: int):
        self.case, self.depth = case, depth
        phi, dphi = _fn(case.act, False), _fn(case.act, True)
        s2 = float(depth) ** (-2 * float(Fraction(case.alpha or 1))) if case.order != "plain" else 1.0
        blocks = depth if case.order != "plain" else 1
        normed = case.norm is not None
        inner = normed and case.order in ("pre", "plain")       # the branch reads a normed input
        q, c = 1.0, 0.0
        self.q, self.rho, self.sum_ms = [], [], []
        for _ in range(blocks):
            self.q.append(q)
            self.rho.append(c / q)
            arg = 1.0 if inner else q      # the branch input's variance
            write, cross = s2 * pair_mean(phi, arg, 1.0), s2 * pair_mean(phi, arg, c / q)
            if case.order == "plain":
                q, c = write, cross
            else:
                q, c = q + write, c + cross
            self.sum_ms.append(q)
            if case.order == "post" and normed:
                q, c = 1.0, c / q
        final_norm = normed and case.order != "post"
        self.rho_z, self.ms_z = c / q, 1.0 if final_norm else q
        b = np.array([1.0 / q, 1.0 / q]) if final_norm else np.array([1.0, 1.0])
        self.b_out = [None] * blocks       # at each block's output stream (pre, plain) or pre-norm sum (post)
        self.chi = [None] * blocks
        for layer in reversed(range(blocks)):
            arg = 1.0 if inner else self.q[layer]
            chi = np.array([pair_mean(dphi, arg, 1.0), pair_mean(dphi, arg, self.rho[layer])])
            self.chi[layer] = chi
            if case.order == "post":
                b = b / self.sum_ms[layer] if normed else b
                self.b_out[layer] = b
                b = b * (1 + s2 * chi)
            else:
                self.b_out[layer] = b
                through = s2 * chi / (self.q[layer] if inner else 1.0)
                b = b * through if case.order == "plain" else b * (1 + through)
        self.b_in, self.s = b, math.sqrt(s2)


def _coordinate(rng, same, rho: float, q: float = 1.0):
    """One coordinate's value per use (draws, B): equal for equal tokens, correlation rho across distinct ones."""
    draws, batch = same.shape[:2]
    first = same.argmax(2)                                    # the first use of each use's token
    own = np.take_along_axis(rng.standard_normal((draws, batch)), first, 1)
    return math.sqrt(q) * (math.sqrt(rho) * rng.standard_normal((draws, 1)) + math.sqrt(1 - rho) * own)


def constants(case: Case, n: int, depth: int, *, batch: int = 4, vocab: int = 16, classes: int = 4,
              seed: int = 0, independent_uses: bool = False) -> dict:
    """("gain" | "fro", optimizer, name, layer) and ("rms" | "aligned", "sgd", name) in the limit above.
    ``independent_uses`` (a diagnostic, not the law): two uses' cotangents read as uncorrelated given the targets."""
    rng = np.random.default_rng(seed)
    k = Kernels(case, depth)
    phi, dphi = _fn(case.act, False), _fn(case.act, True)
    table = rules(case, n, depth)
    sigma_v = table["v"][0]
    tokens = rng.integers(0, vocab, (DRAWS, batch))
    targets = rng.integers(0, classes, (DRAWS, batch))
    same = tokens[:, :, None] == tokens[:, None, :]
    tau = math.sqrt(n * sigma_v ** 2 * k.ms_z)
    first = same.argmax(2)
    own = np.take_along_axis(rng.standard_normal((DRAWS, batch, classes)), first[:, :, None], 1)
    y = tau * (math.sqrt(k.rho_z) * rng.standard_normal((DRAWS, 1, classes)) + math.sqrt(1 - k.rho_z) * own)
    p = np.exp(y - y.max(2, keepdims=True))
    ell = p / p.sum(2, keepdims=True)
    np.put_along_axis(ell, targets[:, :, None], np.take_along_axis(ell, targets[:, :, None], 2) - 1, 2)
    ell /= batch
    lam = ell @ ell.transpose(0, 2, 1)
    if independent_uses:
        lam = lam * np.eye(batch)
    dl_norm = np.sqrt(np.einsum("duu->d", lam))

    def kernel(pair):                                   # (same, distinct) -> (draws, B, B)
        return np.where(same, pair[0], pair[1])

    out, theta = {}, {}

    def record(name, layer, rows, cols, mult, back, mean_kernel, sample, nonzero=None):
        """G_ij = mult Sum_u e_ui psi_ui x_uj: ``back`` the cotangent's b, ``mean_kernel`` E psi psi' x x' as (same,
        distinct), ``sample`` one entry's psi_u x_u per use (draws, B)."""
        lr = table[name][1]
        weights = lam * kernel(back)
        concentrated = np.einsum("duv,duv->d", weights, kernel(mean_kernel)).clip(min=0)
        f2 = mult ** 2 * sigma_v ** 2 * rows * cols * concentrated
        out["gain", "sgd", name, layer] = lr["sgd"] * f2.mean()
        out["fro", "sgd", name, layer] = lr["sgd"] * np.sqrt(f2).mean()
        variance = np.einsum("du,duv,dv->d", sample, weights, sample).clip(min=0)
        out["gain", "adam", name, layer] = (lr["adam"] * math.sqrt(2 / math.pi) * mult * sigma_v * rows * cols
                                            * np.sqrt(variance).mean())
        live = (variance > 1e-300).mean() if nonzero is None else nonzero
        out["fro", "adam", name, layer] = lr["adam"] * math.sqrt(rows * cols * live)
        theta[name] = theta.get(name, 0) + (lr["sgd"] * mult ** 2 * sigma_v ** 2 * rows * cols
                                            * kernel(back) * kernel(mean_kernel))

    normed, post = case.norm is not None, case.order == "post"
    inner = normed and case.order in ("pre", "plain")
    one = np.ones((DRAWS, batch))
    # U: column T holds Sum_{u in T} g_h0: only equal tokens share an entry
    is_first = np.arange(batch)[None, :] == first
    block = np.einsum("duv,dv->du", same, (lam * same).sum(2))       # Sum over both uses of the use's token
    column = np.where(is_first, block, 0.0).clip(min=0)              # one per distinct token
    lr = table["U"][1]
    f2 = n * sigma_v ** 2 * k.b_in[0] * column.sum(1)
    out["gain", "sgd", "U", 0] = lr["sgd"] * f2.mean()
    out["fro", "sgd", "U", 0] = lr["sgd"] * np.sqrt(f2).mean()
    out["gain", "adam", "U", 0] = lr["adam"] * math.sqrt(2 / math.pi) * n * sigma_v * math.sqrt(k.b_in[0]) * np.sqrt(
        column).sum(1).mean()
    out["fro", "adam", "U", 0] = lr["adam"] * math.sqrt(n * is_first.sum(1).mean())
    theta["U"] = lr["sgd"] * n * sigma_v ** 2 * k.b_in[0] * same
    for layer in range(len(k.q)):
        rho, q = k.rho[layer], k.q[layer]
        arg = 1.0 if inner else q
        back = k.b_out[layer]
        mult = k.s
        a_col, a_row = _coordinate(rng, same, rho, arg), _coordinate(rng, same, rho, arg)
        ident = (arg, arg * rho)
        phi2 = (pair_mean(phi, arg, 1.0), pair_mean(phi, arg, rho))
        if case.branch == "one":
            record("W", layer, n, n, mult, back, phi2, phi(a_col))
        else:
            # the hidden pre-activation W_a a: variance and correlation of a
            record("W_b", layer, n, n, mult, back, phi2, phi(a_col))
            record("W_a", layer, n, n, mult, back, (k.chi[layer][0] * ident[0], k.chi[layer][1] * ident[1]),
                   dphi(a_row) * a_col)
        if inner:
            # the in-block norm's gain and bias see the branch's backward signal at a = N(h)
            if case.branch == "one":
                gain_kernel = (float((_WEIGHTS * (dphi(_NODES) * _NODES) ** 2).sum()),
                               _pair2(dphi, rho))
                gain_sample, bias_sample, vec_back = dphi(a_col) * a_col, dphi(a_col), back
                bias_kernel = tuple(k.chi[layer])
            else:
                vec_back = back * k.chi[layer]
                gain_kernel, bias_kernel, gain_sample, bias_sample = (1.0, rho), (1.0, 1.0), a_col, one
            if case.gain:
                record("ln", layer, n, 1, mult, vec_back, gain_kernel, gain_sample)
            if case.bias:
                record("ln_b", layer, n, 1, mult, vec_back, bias_kernel, bias_sample)
        if normed and post:
            after = k.b_out[layer] * k.sum_ms[layer]            # at the normed output
            rho_out = k.rho[layer + 1] if layer + 1 < len(k.q) else k.rho_z
            if case.gain:
                record("ln", layer, n, 1, 1.0, after, (1.0, rho_out), _coordinate(rng, same, rho_out))
            if case.bias:
                record("ln_b", layer, n, 1, 1.0, after, (1.0, 1.0), one)
    if normed and not post:
        if case.gain:
            record("ln_f", 0, n, 1, 1.0, np.array([1.0, 1.0]), (1.0, k.rho_z), _coordinate(rng, same, k.rho_z))
        if case.bias:
            record("ln_f_b", 0, n, 1, 1.0, np.array([1.0, 1.0]), (1.0, 1.0), one)
    # v: G_cj = Sum_u l_uc z_uj, Gaussian in z given the cotangents
    lr = table["v"][1]
    kz = kernel((k.ms_z, k.ms_z * k.rho_z))
    f2 = n * np.einsum("duv,duv->d", lam, kz).clip(min=0)
    out["gain", "sgd", "v", 0] = lr["sgd"] * f2.mean()
    out["fro", "sgd", "v", 0] = lr["sgd"] * np.sqrt(f2).mean()
    per_class = np.einsum("duc,duv,dvc->dc", ell, kz, ell).clip(min=0)
    out["gain", "adam", "v", 0] = lr["adam"] * math.sqrt(2 / math.pi) * n * np.sqrt(per_class).sum(1).mean()
    out["fro", "adam", "v", 0] = lr["adam"] * math.sqrt(n * classes)
    theta["v"] = lr["sgd"] * n * kz
    for name, kern in theta.items():
        df = np.einsum("duv,dvc->duc", kern, ell)
        out["rms", "sgd", name] = math.sqrt((df ** 2).mean())
        out["aligned", "sgd", name] = (np.einsum("duc,duc->d", df, ell) / dl_norm).mean()
    return out


def _pair2(dphi, rho: float) -> float:
    """E [phi'(a) a phi'(a') a'] for unit Gaussians of correlation rho."""
    x = _NODES[:, None]
    y = rho * _NODES[:, None] + math.sqrt(1 - rho * rho) * _NODES[None, :]
    return float((_WEIGHTS[:, None] * _WEIGHTS[None, :] * dphi(x) * x * dphi(y) * y).sum())
