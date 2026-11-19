"""`tp.kernel`'s exact first-order gain a against the executed first step (`kappa.executed`: `GraphModel` +
`EngineOptimizer`, float64) at finite width, for the cases of `test_tp_kernel`, an attention head
(`test_tp_kernel_attention`) and a split / merge meeting its source (`test_tp_kernel_maps`).

The check is fit-free and has the finite-width term's rate from theory. At init the first-order gain of one draw
fluctuates at O(1/sqrt n) around its limit with mean zero, so its seed average has bias c/n (the first correction to a
limit of a smooth functional of the width-n Gaussian fields is the second order, 1/n). The executed a at widths N and
4N therefore extrapolates by (4 a(4N) - a(N)) / 3, whose bias is O(1/n^2): that value against the exact a is the main
assertion. The rate is asserted too, jointly with the exact a: d(4N) = a(4N) - exact against d(N) / 4 (an error delta
in the exact a shifts d(4N) - d(N) / 4 by -3 delta / 4).

Both use the executed a over blocks of `BLOCK` seeds, each paired with the exact a's mean over the same seeds (the same
step and held-out batches: `kernel.first_order_gains` replicas and `kappa.executed` seeds draw them alike), because the
batch scatter of a, which dominates an unpaired standard error, is then common to both. The standard error of the
paired quantity is over the blocks, z the Student-t quantile at `kappa.TAIL` for its degrees of freedom, and the exact
a's own error bound is added to the band."""
import math
from functools import lru_cache

import numpy as np
import pytest
import torch
from scipy import stats

from tensor_engine import SGD, Graph
from tensor_engine.torch_model import GraphModel, param_groups
from tensor_engine.tp import kappa
from tensor_engine.tp.kernel import ExactGain, first_order_gains

from .test_tp_kappa import MLP_BASE, PROBE, _model
from .test_tp_kernel import CASES as KERNEL_CASES
from .test_tp_kernel_attention import BASE as HEAD_BASE, head
from .test_tp_kernel_maps import _base, _split_merge_residual

WIDTH = 256         # the smaller executed width; 4 WIDTH the larger
SEEDS, BLOCK = 64, 4
BLOCKS = SEEDS // BLOCK
Z = float(stats.t.ppf(1 - kappa.TAIL, BLOCKS - 1))
# the exact a's error, the allowance of every band, at most this share of |a|: its integrals' are at `law.TOL`, Adam's
# sign gain adds eps's part, relative O(sqrt(eps / |g|)) (`limits._sign`): <= 1e-3 at DEFAULT_EPS (1e-12) for |g| >= 1e-6
ERROR_SHARE = 1e-3

# name -> (build, optimizer, base shape, the groups the kernel derives (None: all))
CASES = {**{name: (build, optimizer, MLP_BASE, None) for name, (build, optimizer) in KERNEL_CASES.items()},
         "attention-sgd": (head, SGD, HEAD_BASE, {"embed", "W_v", "W_o", "ln_f", "unembed"}),
         "split-tanh-merge-residual-sgd": (lambda: _split_merge_residual(False), SGD,
                                           _base(_split_merge_residual(False)), None)}


def _executed_blocks(build, optimizer, group: str, width: int, base: dict = MLP_BASE) -> np.ndarray:
    """`kappa.executed`'s a per block of BLOCK consecutive seeds, at ``width`` for the growing dimensions."""
    model = _model(build(), optimizer, base, width / base["hidden"])
    return np.array([kappa.executed(model, optimizer, group, **PROBE, seeds=range(i, i + BLOCK)).a
                     for i in range(0, SEEDS, BLOCK)])


@lru_cache(maxsize=None)
def _case(name: str) -> tuple:
    build, optimizer, base, groups = CASES[name]
    exact = first_order_gains(_model(build(), optimizer, base), optimizer, **PROBE, replicas=SEEDS)
    assert {h for h, v in exact.items() if isinstance(v, ExactGain)} == (groups or set(exact)), exact
    out = {}
    for h, found in exact.items():
        if not isinstance(found, ExactGain):
            continue
        assert math.isfinite(found.error) and found.error <= ERROR_SHARE * abs(found.a), (h, found.a, found.error)
        blocks = np.array(found.per_replica).reshape(BLOCKS, BLOCK).mean(axis=1)
        out[h] = (found, _executed_blocks(build, optimizer, h, WIDTH, base) - blocks,
                  _executed_blocks(build, optimizer, h, 4 * WIDTH, base) - blocks)
    return out


def _miss(d: np.ndarray, allowance: float = 0.0) -> float:
    """How far the mean of the per-block differences ``d`` lies beyond Z standard errors plus ``allowance`` (> 0:
    outside)."""
    return abs(d.mean()) - Z * d.std(ddof=1) / math.sqrt(len(d)) - allowance


def _extrapolated(small: np.ndarray, large: np.ndarray) -> np.ndarray:
    """The 1/n extrapolation of per-block differences at N and 4N."""
    return (4 * large - small) / 3


CASE_PARAMS = [pytest.param(n, marks=pytest.mark.slow) if n in ("normed-sgd", "split-tanh-merge-residual-sgd") else n
               for n in CASES]


@pytest.mark.parametrize("name", CASE_PARAMS)
def test_the_exact_gain_is_the_width_limit_of_the_executed_first_step(name):
    """The 1/n-extrapolated executed a of every group is within Z standard errors (paired over blocks) plus the exact
    a's error bound of the exact a."""
    for h, (found, small, large) in _case(name).items():
        assert _miss(_extrapolated(small, large), found.error) <= 0, (h, found.a, _extrapolated(small, large).mean())


@pytest.mark.parametrize("name", CASE_PARAMS)
def test_the_finite_width_term_decays_as_one_over_n(name):
    """d(4N) = d(N) / 4 within Z standard errors plus 3/4 of the exact a's error bound: the rate the extrapolation
    assumes (a 1/sqrt n term would leave d(4N) = d(N) / 2), not independent of the exact a (its error delta shifts
    d(4N) - d(N) / 4 by -3 delta / 4)."""
    for h, (found, small, large) in _case(name).items():
        assert _miss(large - small / 4, 0.75 * found.error) <= 0, (h, small.mean(), large.mean())


@pytest.mark.parametrize("name", CASE_PARAMS)
def test_the_extrapolated_check_fires_on_a_wrong_exact_gain(name):
    """A twenty percent lr error (a is linear in the lr: SGD's step and Adam's first step are) or another group's exact
    a falls outside the extrapolated band, and the real value is inside it."""
    cases = _case(name)
    for h, (found, small, large) in cases.items():
        real = _extrapolated(small, large)
        assert _miss(real, found.error) <= 0, h
        assert _miss(real - 0.2 * found.a, found.error) > 0, (h, "20% lr error")
        for other, (wrong, *_) in cases.items():
            if abs(wrong.a - found.a) > 0.2 * found.a:
                assert _miss(real + found.a - wrong.a, wrong.error) > 0, (h, other)


# ----- P83's residual RMSNorm MLP: the final norm's factor in the exact a and b (pro answer p83, referee R1) ----------

NORM_EPS = 0.1      # every RMSNorm's: s_D^2 = Q^D(x, x) + eps is far from 1 here, so the final norm's factor shows
BLOCKS_P83 = 2
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(100)
WEIGHTS = WEIGHTS / WEIGHTS.sum()
ACTS = {"tanh": (np.tanh, lambda u: 1 - np.tanh(u) ** 2),
        "silu": (lambda u: u / (1 + np.exp(-u)), lambda u: (1 + np.exp(-u) + u * np.exp(-u)) / (1 + np.exp(-u)) ** 2)}


def _residual_rms_mlp(act: str) -> Graph:
    """x^0 = W0 x, blocks x + W_down phi(W_up N(x)), f = R N(x^D); N an RMSNorm without gain at `NORM_EPS`."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    x = g.linear(g.input("x", d_in, encoding="dense"), n, "W0")
    for j in range(1, BLOCKS_P83 + 1):
        up = g.linear(g.norm(x, f"n{j}", gain=False, eps=NORM_EPS), n, f"W_up{j}")
        x = g.add(x, g.linear(g.act(up, act, name=f"h{j}"), n, f"W_down{j}"), name=f"x{j}")
    g.loss(g.linear(g.norm(x, "nf", gain=False, eps=NORM_EPS), d_out, "R"))
    return g


def _pair(f, cov: np.ndarray) -> np.ndarray:
    """E f(G) f(G') for every row pair, (G, G') ~ N(0, cov) (2-D Gauss-Hermite)."""
    v = np.sqrt(np.diag(cov))
    rho = np.clip(cov / np.outer(v, v), -1, 1)[:, :, None, None]
    out = np.empty_like(cov)
    for i in range(len(cov)):
        left = f(v[i] * NODES)[None, :, None]
        right = f(v[:, None, None] * (rho[i] * NODES[None, :, None] + np.sqrt(1 - rho[i] ** 2) * NODES[None, None, :]))
        out[i] = (WEIGHTS[:, None] * WEIGHTS[None, :] * left * right).sum((1, 2))
    return out


def _logit_kernels(xs: np.ndarray, var: dict, lr: dict, n: int, act: str) -> tuple[dict, np.ndarray]:
    """Per group, the limit logit kernel of one SGD step on it over the rows ``xs`` before the final norm, by P83's
    recursion, and the final norm's s_D s_D^T, which divides it (referee R1's correction of P83's (9.5)):
    Q^0 = v_0 x.z, s_j = sqrt(Q^j(x, x) + eps), N_j = Q^j / (s_j s_j^T), Q^(j+1) = Q^j + n v_down A_j with A_j, Adot_j
    the phi, phi' pair means at covariance n v_up N_j; the backward factor from the stepped block on,
    V^(j+1) = V^j (1 + n v_up n v_down Adot_j / (s_j s_j^T)); k = lr n^2 v_R V^D times the step's input overlap.
    ``var``: each matrix's effective entry variance (init std times multiplier, squared); ``lr``: its effective lr (lr
    times multiplier squared; SGD's first step from a zero momentum buffer)."""
    phi, dphi = ACTS[act]
    q = var["W0"] * xs @ xs.T
    blocks = []
    for j in range(1, BLOCKS_P83 + 1):
        s = np.sqrt(np.diag(q) + NORM_EPS)
        overlap = q / np.outer(s, s)
        cov = n * var[f"W_up{j}"] * overlap
        blocks.append((s, overlap, _pair(phi, cov), _pair(dphi, cov)))
        q = q + n * var[f"W_down{j}"] * blocks[-1][2]

    def back(v: np.ndarray, start: int) -> np.ndarray:
        for j in range(start, BLOCKS_P83 + 1):
            s, _, _, adot = blocks[j - 1]
            v = v * (1 + n * var[f"W_up{j}"] * n * var[f"W_down{j}"] * adot / np.outer(s, s))
        return v
    readout = n * n * var["R"]
    k = {"R": lr["R"] * n * q, "W0": lr["W0"] * readout / n * back(xs @ xs.T, 1)}
    for j, (_, overlap, a, adot) in enumerate(blocks, start=1):
        k[f"W_up{j}"] = lr[f"W_up{j}"] * readout * back(n * var[f"W_down{j}"] * adot, j + 1) * overlap
        k[f"W_down{j}"] = lr[f"W_down{j}"] * readout * back(a, j + 1)
    final = np.sqrt(np.diag(q) + NORM_EPS)
    return k, np.outer(final, final)


def _closed_gains(model, act: str, replica: int) -> dict:
    """Per group, (a, b) at the r^0 logits of replica ``replica``'s batches with the final norm's factor, and b
    without it: fdot(x) = -w sum_i k(x, x_i) r_i over the step rows, a = -w sum_x r_x . fdot(x),
    b = w sum_x fdot^T H fdot (w = 1 / rows, r = 1/K - e_y on the step rows and 1/K - pi on the held-out ones, their
    target integrated over its law pi as `tp.kernel` does, H = I/K - 1 1^T / K^2)."""
    net = GraphModel(model.graph, model.derivation, model.rules, model.shape)
    var = {op.param.name: (net.weight_std(op) * net.use_multiplier(op)) ** 2 for op in model.graph.ops if op.param}
    lr = {g["name"].rsplit("__", 1)[0]: g["lr"] * net.multiplier(g["name"].rsplit("__", 1)[0]) ** 2
          for g in param_groups(net, 1.0, None, optimizer=SGD, base_betas=PROBE["betas"])}
    gen = torch.Generator().manual_seed(replica)
    batches = [kappa.probe(model.graph, model.shape.base, PROBE["batch"], PROBE["seq_len"], PROBE["data"], gen)
               for _ in range(2)]
    xs = torch.cat([dense["x"] for _, _, dense in batches]).reshape(-1, MLP_BASE["in"]).numpy()
    ys = torch.cat([targets for _, targets, _ in batches]).reshape(-1).numpy()
    classes, rows = MLP_BASE["out"], len(ys) // 2
    r = 1 / classes - np.eye(classes)[ys]
    r[rows:] = 1 / classes - kappa._laws(model.graph, model.shape.base, PROBE["data"])[1].numpy()   # integrated target

    def gains(k: np.ndarray) -> tuple[float, float]:
        fdot = -k[rows:, :rows] @ r[:rows] / rows
        curvature = (fdot ** 2).sum(-1) / classes - fdot.sum(-1) ** 2 / classes ** 2
        return -(r[rows:] * fdot).sum() / rows, curvature.sum() / rows
    kernels, scale = _logit_kernels(xs, var, lr, MLP_BASE["hidden"], act)
    return {h: (*gains(k / scale), gains(k)[1]) for h, k in kernels.items()}


@pytest.mark.parametrize("act", list(ACTS))
def test_the_exact_gain_of_a_residual_rms_norm_mlp_carries_its_final_norm(act):
    """Every group's exact a and b per replica equal the closed form from an independent quadrature of P83's corrected
    kernel k = lr sigma_R^2 V^D / (s_D s_D) within their error bounds plus the quadrature's (relative 1e-8); the
    uncorrected kernel without the final norm's 1 / (s_D s_D) (P83's (9.5)) misses every group's b by over 25%."""
    model = _model(_residual_rms_mlp(act), SGD, MLP_BASE)
    exact = first_order_gains(model, SGD, **PROBE, replicas=2, curvature=True)
    assert all(isinstance(v, ExactGain) and isinstance(v.b, float) for v in exact.values()), exact
    for replica in range(2):
        for h, (a, b, wrong) in _closed_gains(model, act, replica).items():
            found = exact[h]
            assert abs(found.per_replica[replica] - a) <= found.error + 1e-8 * abs(a), (h, replica, a)
            assert abs(found.b_per_replica[replica] - b) <= found.b_error + 1e-8 * b, (h, replica, b)
            assert abs(found.b_per_replica[replica] - wrong) > 0.25 * b, (h, replica, wrong)
