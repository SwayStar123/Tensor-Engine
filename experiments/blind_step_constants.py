"""Blind check of the first-step function-space constants on y = W2 relu(W1 x) (squared error, batch 1).

Compares, per width, three numbers: an exact closed form, a torch Monte Carlo of the step on the engine-rendered init
and lrs, and the engine's own constants (`StepConstants.function_space`, the public path). Quantities, per unit base lr:
the RMS over the V logits of the first-order logit change, sqrt(E |dy|^2 / V), for (a) SGD stepping both layers
and (b) Adam's first (sign) step of the output layer alone; the other per-layer readings are printed alongside.

Closed forms (x ~ N(0, I_d), effective W1 ~ N(0, s1^2), W2 ~ N(0, s2^2), t ~ N(0, tau^2 I_V), L = c |y - t|^2,
l = 2 c (y - t), D = diag(1[h > 0]), m = tr D, p = |a|^2, r^2 = |x|^2):
  SGD: dy = -(A I + B M) l with A = eta2 p, B = eta1 r^2, M = W2 D W2^T. The two layers' changes are both driven by l and
  M is PSD, so E <dy_2, dy_1> = 2 A B E l^T M l > 0 (coherent): E|dy|^2 = E l^T (A + B M)^2 l, evaluated exactly with
  Wick moments of W2 (`sgd_closed_form`).
  Adam output layer: dW2_ij = -eta2 sign(l_i) 1[a_j > 0], so dy_i = -eta2 sign(l_i) Sum_j a_j: only the active columns
  move, E dy_i^2 = eta2^2 E (Sum_j a_j)^2 = eta2^2 s1^2 d (n / 2 + n (n - 1) / (2 pi)).

Run: ``python experiments/blind_step_constants.py [--seeds N]`` (needs the compiled verified core)."""
from __future__ import annotations

import argparse
import math

import sympy as sp
import torch

from tensor_engine import ADAM, SGD, Graph, derive_for, parameterize
from tensor_engine import core
from tensor_engine.assumptions import DataLaw
from tensor_engine.objectives import MSE, at_shape
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape, _measuring_param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS
from tensor_engine.validate import _ratios_of, measure_first_step

BASE = {"width": 256, "in": 64, "classes": 10}
TAU = 1.0                                   # the targets' RMS
DATA = DataLaw(gaussian_target_rms=TAU)


def graph() -> Graph:
    g = Graph()
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("width", width=1), "W1"), "relu", name="act")
    g.loss(g.linear(h, g.dim("classes"), "W2"), MSE)
    return g


def rendered(g, optimizer, ratio):
    """The engine's model at width ratio ``ratio`` and its effective constants: entry stds s1, s2 of multiplier x stored,
    and effective lrs (SGD: lr mult^2 on the effective weight; Adam: lr mult per sign)."""
    d = derive_for(g, optimizer, init_independent_of=("depth",))
    model = GraphModel(g, d, parameterize(d, optimizer), Shape(BASE, _ratios_of({"width": ratio}), {})).double()
    groups = {gr["name"]: gr["lr"] for gr in _measuring_param_groups(model, 1.0, DEFAULT_EPS, optimizer=optimizer,
                                                                     base_betas=DEFAULT_BETAS)}
    eff = {}
    for name in ("W1", "W2"):
        op = model.first_use[name]
        mult = model.multiplier(name)
        eff[name] = (model.weight_std(op), groups[f"{name}__0"] * mult ** (2 if optimizer is SGD else 1))
    return d, model, eff


def chi2_moment(d: int, k: int) -> int:
    """E (r^2)^k for r^2 ~ chi^2_d."""
    return math.prod(d + 2 * i for i in range(k))


def _pm_moments(n: int):
    """E[p^i m^j] / sigma^(2i) for p = Sum_j a_j^2, m = #active, a_j = relu(N(0, sigma^2)): from the joint mgf
    (1/2 + e^u / (2 sqrt(1 - 2 s)))^n."""
    s, u = sp.symbols("s u")
    mgf = (sp.Rational(1, 2) + sp.exp(u) / (2 * sp.sqrt(1 - 2 * s))) ** n
    cache = {}

    def moment(i, j):
        if (i, j) not in cache:
            cache[(i, j)] = sp.diff(mgf, s, i, u, j).subs({s: 0, u: 0})
        return cache[(i, j)]
    return moment


def sgd_closed_form(n, d, v, s1, s2, eta1, eta2, tau, c):
    """E |dy|^2 / V for the SGD step of both layers, and its parts (W2 alone, W1 alone, cross 2 E<dy2, dy1>), exactly.
    E over t: E l^T Q l = 4 c^2 (y^T Q y + tau^2 tr Q); over W2 (Wick, rows z_i ~ N(0, s2^2 I_n), D a = a):
      tr M = s2^2 V m, tr M^2 = s2^4 V (m^2 + (V + 1) m),
      a^T Z^T Z a = V p, a^T Z^T Z D Z^T Z a = V p (m + V + 1),
      a^T Z^T (Z D Z^T)^2 Z a = p [V(V-1)(V-2) + 3 V (V-1)(m+2) + V (m+2)(m+4)]   (Z standard);
    then over h given r (p, m moments) and r^2 ~ chi^2_d."""
    mom = _pm_moments(n)
    # each term: coefficient x E[p^i m^j] (in sigma^(2i) = s1^(2i) r^(2i)) x r^(2k) from B = eta1 r^2
    e = lambda i, j, kb: float(mom(i, j)) * s1 ** (2 * i) * chi2_moment(d, i + kb)   # noqa: E731
    k4 = 4 * c * c
    # target part: tau^2 [A^2 V + 2 A B tr M + B^2 tr M^2]
    t22 = tau ** 2 * eta2 ** 2 * v * e(2, 0, 0)
    t12 = tau ** 2 * 2 * eta1 * eta2 * s2 ** 2 * v * e(1, 1, 1)
    t11 = tau ** 2 * eta1 ** 2 * s2 ** 4 * v * (e(0, 2, 2) + (v + 1) * e(0, 1, 2))
    # prediction part: y = W2 a
    y22 = eta2 ** 2 * s2 ** 2 * v * e(3, 0, 0)
    y12 = 2 * eta1 * eta2 * s2 ** 4 * v * (e(2, 1, 1) + (v + 1) * e(2, 0, 1))
    y11 = eta1 ** 2 * s2 ** 6 * (v * (v - 1) * (v - 2) * e(1, 0, 2) + 3 * v * (v - 1) * (e(1, 1, 2) + 2 * e(1, 0, 2))
                                 + v * (e(1, 2, 2) + 6 * e(1, 1, 2) + 8 * e(1, 0, 2)))
    parts = {"W2": k4 * (t22 + y22) / v, "W1": k4 * (t11 + y11) / v, "cross": k4 * (t12 + y12) / v}
    parts["both"] = parts["W2"] + parts["W1"] + parts["cross"]
    return parts


def adam_output_closed_form(n, d, s1, eta2):
    """E |dy|^2 / V of Adam's first step of W2 alone: eta2^2 E (Sum_j relu(h_j))^2 (eps negligible, sign(0) = 0)."""
    return eta2 ** 2 * s1 ** 2 * d * (n / 2 + n * (n - 1) / (2 * math.pi))


def sign_nnz(name, n, d, v):
    """E nnz(sign G): W1's rows with an active unit (G_jk = delta_j x_k, delta_j = 0 where h_j <= 0), W2's active columns."""
    return n / 2 * d if name == "W1" else v * n / 2


def monte_carlo(optimizer, n, d, v, eff, c, seeds, chunk, gen):
    """Per-seed |dy|^2 / V for steps of both layers, W2 alone and W1 alone (and each step's squared Frobenius norm), by
    autograd and a central difference of the
    re-run forward (exact for the first order away from ReLU kinks)."""
    (s1, eta1), (s2, eta2) = eff["W1"], eff["W2"]
    out = {"both": [], "W2": [], "W1": [], "fro W1": [], "fro W2": []}
    h = 1e-7
    done = 0
    while done < seeds:
        b = min(chunk, seeds - done)
        x = torch.randn(b, d, 1, generator=gen, dtype=torch.float64)
        w1 = (torch.randn(b, n, d, generator=gen, dtype=torch.float64) * s1).requires_grad_()
        w2 = (torch.randn(b, v, n, generator=gen, dtype=torch.float64) * s2).requires_grad_()
        t = torch.randn(b, v, 1, generator=gen, dtype=torch.float64) * TAU
        fwd = lambda a, b_: b_ @ torch.relu(a @ x)   # noqa: E731
        (c * (fwd(w1, w2) - t).square().sum()).backward()
        step = (lambda g: -g) if optimizer is SGD else (lambda g: -torch.sign(g))
        d1, d2 = eta1 * step(w1.grad), eta2 * step(w2.grad)
        out["fro W1"].append(d1.square().sum(dim=(1, 2)))
        out["fro W2"].append(d2.square().sum(dim=(1, 2)))
        with torch.no_grad():
            for key, (u1, u2) in {"both": (d1, d2), "W2": (0 * d1, d2), "W1": (d1, 0 * d2)}.items():
                dy = (fwd(w1 + h * u1, w2 + h * u2) - fwd(w1 - h * u1, w2 - h * u2)) / (2 * h)
                out[key].append(dy.square().mean(dim=(1, 2)))
        done += b
    return {k: torch.cat(vs) for k, vs in out.items()}


def rms_with_se(ms: torch.Tensor) -> tuple[float, float]:
    """sqrt(mean of the per-seed mean squares) and its delta-method standard error."""
    mean = float(ms.mean())
    se = float(ms.std()) / math.sqrt(len(ms))
    return math.sqrt(mean), se / (2 * math.sqrt(mean))


def shipped_check(g, optimizer, ratio, derivation, seeds):
    """The shipped measurement (`validate.measure_first_step`) of the same readings, to tie the probe's normalisation to
    the engine's executed model."""
    rows = [measure_first_step(g, optimizer, BASE, {"width": ratio}, batch=1, seq=1, seed=s, data=DATA,
                               derivation=derivation, groups={"both": ["W1", "W2"], "W2": ["W2"], "W1": ["W1"]})
            for s in range(seeds)]
    return {k: rms_with_se(torch.tensor([r.rms[k] ** 2 for r in rows])) for k in ("both", "W2", "W1")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20000)
    parser.add_argument("--shipped-seeds", type=int, default=300)
    args = parser.parse_args()
    if not core.available():
        raise SystemExit("the verified core is not built (python tools/build_core.py)")
    g = graph()
    d, v = BASE["in"], BASE["classes"]
    c = at_shape(g, g.loss_inputs[0], v, 1, 1)
    gen = torch.Generator().manual_seed(20261224)
    for optimizer, label in ((SGD, "sgd"), (ADAM, "adam")):
        for ratio in (1, 4, 16):
            n = BASE["width"] * ratio
            derivation, model, eff = rendered(g, optimizer, ratio)
            sc = step_constants(model, optimizer, betas=DEFAULT_BETAS, batch=1, seq_len=1, data=DATA)
            engine = {k: sc.function_space(names)["rms"]
                      for k, names in (("both", None), ("W2", {"W2"}), ("W1", {"W1"}))}
            mc = monte_carlo(optimizer, n, d, v, eff, c, args.seeds, max(1, 2 ** 22 // (n * d)), gen)
            if optimizer is SGD:
                closed = {k: math.sqrt(x) for k, x in
                          sgd_closed_form(n, d, v, eff["W1"][0], eff["W2"][0], eff["W1"][1], eff["W2"][1], TAU, c).items()}
            else:
                closed = {"W2": math.sqrt(adam_output_closed_form(n, d, eff["W1"][0], eff["W2"][1]))}
            shipped = shipped_check(g, optimizer, ratio, derivation, args.shipped_seeds) if args.shipped_seeds else {}
            print(f"\n{label} n={n} s1={eff['W1'][0]:.5g} s2={eff['W2'][0]:.5g} eta1={eff['W1'][1]:.5g} "
                  f"eta2={eff['W2'][1]:.5g}")
            for k in ("both", "W2", "W1"):
                m, se = rms_with_se(mc[k])
                cf = closed.get(k)
                sh = shipped.get(k)
                print(f"  {k:5s} closed={'-' if cf is None else f'{cf:.5g}':>9s}  torch={m:.5g}+-{se:.2g}  "
                      f"engine={engine[k]:.5g}  engine/torch={engine[k] / m:.4f}"
                      + ("" if sh is None else f"  shipped-measure={sh[0]:.5g}+-{sh[1]:.2g}"))
            for name in ("W1", "W2"):
                m, se = rms_with_se(mc[f"fro {name}"])
                cf = "-" if optimizer is SGD else f"{eff[name][1] * math.sqrt(sign_nnz(name, n, d, v)):.5g}"
                print(f"  |dW{name[1]}|_F closed={cf:>9s}  torch={m:.5g}+-{se:.2g}  "
                      f"engine={sc.params[(name, 0)].step_fro:.5g}  engine/torch={sc.params[(name, 0)].step_fro / m:.4f}")
            if optimizer is SGD:
                print(f"  cross share of E|dy|^2: closed {closed['cross'] ** 2 / closed['both'] ** 2:.4f}; "
                      f"sqrt(W2^2 + W1^2) = {math.hypot(closed['W2'], closed['W1']):.5g}")


if __name__ == "__main__":
    main()
