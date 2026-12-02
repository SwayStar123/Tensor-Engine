"""Seeded escape of a curved pair on the shipped path: `GraphModel` + `EngineOptimizer` (SGD) with the engine's rules.

The graph (`neuron`): x -> W_0 (frozen) -> expand into copies -> per-copy gain W_1 -> sum over the width (each copy
a neuron's pre-activation h = w . x) -> activation phi -> W_2 (zero init) over the copies, where
`seeded.symmetric_pairs` finds (W_1, W_2, copies) with phi between the factors. The teacher is two neurons of the same
phi, y = sum_k s_k u_k phi(q_k . xi); the run starts at the student's symmetric fixed point (both copies one neuron,
found by L-BFGS on the shipped forward in float64), a saddle whose unstable mode is the copies' zero-sum difference.

The theory (`seeded.blocks`): in the step's scaled coordinates the mode map is I - M, M = [[Y, X^T], [X, 0]], X the
cross block (phi' at the saddle), Y the left's curvature block (phi'', residual weighted; zero for ReLU off its kink on
a finite batch), the right's block exactly zero. x = -lambda_min(M), read here off the Hessian of the shipped loss at
the saddle (autograd over the copies' difference, in the span of the inputs where all of it lives), not fitted;
`Saddle.cross` = sigma_max(X) is the bilinear rule's x, which the curvature moves by its sign.

Seeds as in `seeded_escape_shipped`: stochastic rounding of the stored weights to a p-bit grid after each step (fp32
compute) or shuffled fp32 reduction orders; null: fixed-order fp32 keeps the copies bitwise identical. Escape: the
mode coordinate mu (the copies' half difference on the unstable eigenvector, scaled coordinates) reaches THRESHOLD
times the saddle's scaled norm, inside the linear regime. Calibration: an injected mu in fixed-order float64.

    python -m experiments.seeded_escape_curved [--seeds 10] [--widths 64 256 1024]
"""
from __future__ import annotations

import argparse
import functools
import math
from dataclasses import dataclass
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.exact_arithmetic import stochastic_round
from experiments.seeded_escape_shipped import LOG_ABS_NORMAL, mean, shuffled_reductions
from tensor_engine import SGD, Graph, derive_for
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.errors import DerivationError
from tensor_engine.parameterization import parameterize
from tensor_engine.seeded import (blocks, escape_steps, momentum_log_growth, reduction_seed,
                                  stochastic_rounding_seed)
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer

IN, OUT, COPIES, BATCH, BASE = 4, 2, 2, 32, 64
TEACHER, REACH = (1.0, 0.5), 1.5         # the teacher neurons' output scales and input-weight norm
BASE_LR, THRESHOLD = 0.2, 1e-2


def neuron(fn: str) -> Graph:
    g = Graph()
    d_in, d, copies, d_out = g.dim("in"), g.dim("d", width=1), g.dim("copies"), g.dim("out")
    x = g.linear(g.input("x", d_in, encoding="dense"), d, "W_0")
    g.freeze("W_0")
    h = g.gain(g.expand(x, (copies, d), "h", new=(0,)), "W_1", (copies, d))
    z = g.feature_reduce(h, d, copies, "z", "sum", (-1,), False)
    g.loss(g.linear(g.act(z, fn, "a"), d_out, "W_2", zero_init=True))
    return g


@functools.cache
def derived(fn: str):
    graph = neuron(fn)
    return graph, derive_for(graph, SGD)


@dataclass
class Saddle:
    model: GraphModel
    optimizer: EngineOptimizer
    xi: torch.Tensor
    y: torch.Tensor
    momentum: float             # the executed heavy-ball beta
    decay: float                # the executed lr wd, equal for both factors
    m: torch.Tensor             # the mode map's M (I - M on the half differences), scaled coordinates, (W_1 | W_2)
    mode: tuple[torch.Tensor, torch.Tensor]     # half differences of W_1 and W_2 at mu = 1
    scales: tuple[float, float]                 # sqrt(lr) of W_1 and W_2: mu's coordinates are theta / sqrt(lr)
    threshold: float            # THRESHOLD times the saddle's scaled norm
    mode_seed: float            # RMS of mu after rounding every weight at relative RMS 1, independently

    @property
    def coupling(self) -> float:
        """x = -lambda_min(M)."""
        return -torch.linalg.eigvalsh(self.m)[0].item()

    @property
    def cross(self) -> float:
        """sigma_max of the cross block: x without the curvature block (the bilinear rule's)."""
        return torch.linalg.svdvals(self.m[IN:, :IN])[0].item()

    @property
    def curvature(self) -> list[float]:
        """The spectrum of the left's curvature block."""
        return torch.linalg.eigvalsh(self.m[:IN, :IN]).tolist()

    @property
    def right_block(self) -> float:
        """max |entry| of the right's diagonal block, zero by the theory."""
        return self.m[IN:, IN:].abs().max().item()

    def log_growth(self, coupling: float | None = None) -> float:
        return momentum_log_growth(math.log1p(self.coupling if coupling is None else coupling), self.momentum,
                                   self.decay)


def _loss(model, xi, y, w1, w2):
    (f,), _ = torch.func.functional_call(model, {"params.W_1__0": w1, "params.W_2__0": w2}, (None,),
                                         {"inputs": {"x": xi}})
    return 0.5 * ((f - y) ** 2).sum(-1).mean()


def saddle(fn: str, width: int, seed: int, dtype=torch.float32, decay: float = 0.0, right_lr: float = 1.0,
           momentum: float | None = None) -> Saddle:
    """The student's symmetric fixed point at ``width`` under the engine's rules (W_0 and the teacher from ``seed``),
    for SGD with decoupled decay lr wd = ``decay`` on both factors (the fixed point minimises the loss plus
    (1 - beta) wd |theta|^2 / 2 per factor), W_2's engine lr times ``right_lr`` and heavy-ball beta ``momentum``
    (None: the shipped one)."""
    graph, d = derived(fn)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, parameterize(d, SGD), Shape({"in": IN, "d": BASE, "copies": COPIES, "out": OUT},
                                                             {"width": width / BASE}, {})).double()
    g = torch.Generator().manual_seed(seed)
    xi = (math.sqrt(BATCH) * torch.linalg.qr(torch.randn(BATCH, IN, generator=g, dtype=torch.float64))[0])[:, None]
    q = REACH * torch.linalg.qr(torch.randn(IN, IN, generator=g, dtype=torch.float64))[0][:, :2]
    u = torch.linalg.qr(torch.randn(OUT, OUT, generator=g, dtype=torch.float64))[0]
    activation = torch.tanh if fn == "tanh" else getattr(torch.nn.functional, fn)
    y = ((activation(xi[:, 0] @ q) * torch.tensor(TEACHER, dtype=torch.float64)) @ u.T)[:, None]
    groups = param_groups(model, BASE_LR, optimizer=SGD, base_betas=(0.9, 0.99))
    for group in groups:
        group["lr"] *= right_lr if group["name"].startswith("W_2") else 1.0
        group["weight_decay"] = decay / group["lr"]
        if momentum is not None:
            group["betas"] = (momentum, group["betas"][1])
    lrs = {group["name"].rsplit("__", 1)[0]: group["lr"] for group in groups}
    beta = groups[0]["betas"][0]
    _, recorded = model(None, record=True, inputs={"x": xi})
    basis = torch.linalg.svd(recorded["W_0"][0][:, 0].T, full_matrices=False)[0][:, :IN]  # the inputs' span
    alpha = (0.1 * torch.randn(IN, generator=g, dtype=torch.float64)).requires_grad_(True)
    v = (0.1 * torch.randn(OUT, generator=g, dtype=torch.float64)).requires_grad_(True)
    search = torch.optim.LBFGS([alpha, v], lr=1, max_iter=2000, tolerance_grad=1e-15, tolerance_change=0,
                               history_size=50, line_search_fn="strong_wolfe")

    def closure():
        search.zero_grad()
        w = basis @ alpha
        penalty = (1 - beta) * decay * COPIES * ((w ** 2).sum() / lrs["W_1"] + (v ** 2).sum() / lrs["W_2"]) / 2
        loss = _loss(model, xi, y, w.expand(COPIES, -1), v[:, None].expand(-1, COPIES)) + penalty
        loss.backward()
        return loss

    balanced = ACTIVATIONS[fn].scale == "homogeneous" and not decay
    for _ in range(20):
        search.step(closure)
        if balanced:
            # (c w, v / c) is the same network: balance |w|^2 / lr_1 = |v|^2 / lr_2 (gradient flow conserves the
            # gap), else L-BFGS drifts along the flat direction
            with torch.no_grad():
                c = ((v.norm() ** 2 / lrs["W_2"]) / ((basis @ alpha).norm() ** 2 / lrs["W_1"])) ** 0.25
                alpha.mul_(c)
                v.div_(c)
            search = torch.optim.LBFGS([alpha, v], lr=1, max_iter=2000, tolerance_grad=1e-15, tolerance_change=0,
                                       history_size=50, line_search_fn="strong_wolfe")
        closure()
        gradient = max(p.grad.norm() / p.norm() for p in (alpha, v)).item()
        if gradient < 1e-6:     # the line search's float64 floor is ~1e-8
            break
    else:
        raise ValueError(f"no symmetric fixed point found ({fn}, n = {width}, seed {seed}): relative gradient "
                         f"{gradient:.1e}")
    w, v = basis @ alpha.detach(), v.detach()

    def split(a, b):           # loss at the copies' half difference (a in the inputs' span, b)
        return _loss(model, xi, y, torch.stack([w + basis @ a, w - basis @ a]), torch.stack([v + b, v - b], 1))

    hessian = torch.autograd.functional.hessian(split, (torch.zeros(IN, dtype=torch.float64),
                                                        torch.zeros(OUT, dtype=torch.float64)))
    h = torch.cat([torch.cat([hessian[0][0], hessian[0][1]], 1), torch.cat([hessian[1][0], hessian[1][1]], 1)])
    scale = torch.tensor([math.sqrt(lrs["W_1"])] * IN + [math.sqrt(lrs["W_2"])] * OUT, dtype=torch.float64)
    m = 0.5 * scale[:, None] * h * scale[None, :]          # the GD map on the half differences is I - M
    mode = torch.linalg.eigh(m)[1][:, 0]
    with torch.no_grad():
        model.params["W_1__0"].copy_(w.expand(COPIES, -1))
        model.params["W_2__0"].copy_(v[:, None].expand(-1, COPIES))
    w_mode, v_mode = basis @ mode[:IN] * math.sqrt(lrs["W_1"]), mode[IN:] * math.sqrt(lrs["W_2"])
    # rounding each entry at relative RMS 1 moves the half difference by theta / sqrt(2) per entry
    seed_var = (((w_mode * w) ** 2).sum() / lrs["W_1"] ** 2 + ((v_mode * v) ** 2).sum() / lrs["W_2"] ** 2) / 2
    model = model.to(dtype)
    params = dict(model.params.items())
    for group in groups:
        group["params"] = [params[group["name"]]]
    state = torch.cat([w / math.sqrt(lrs["W_1"]), v / math.sqrt(lrs["W_2"])])
    return Saddle(model, EngineOptimizer(groups), xi.to(dtype), y.to(dtype), beta, decay, m,
                  (w_mode.to(dtype), v_mode.to(dtype)), (math.sqrt(lrs["W_1"]), math.sqrt(lrs["W_2"])),
                  THRESHOLD * state.norm().item(), math.sqrt(seed_var.item()))


def mode_coordinate(s: Saddle) -> float:
    """mu: the copies' half difference on the unstable eigenvector, in the scaled coordinates theta / sqrt(lr)."""
    w1, w2 = s.model.params["W_1__0"].detach().double(), s.model.params["W_2__0"].detach().double()
    a, b = (w1[0] - w1[1]) / 2, (w2[:, 0] - w2[:, 1]) / 2
    return ((a @ s.mode[0].double()) / s.scales[0] ** 2 + (b @ s.mode[1].double()) / s.scales[1] ** 2).item()


def step(s: Saddle, stochastic: int | None = None, g: torch.Generator | None = None) -> None:
    """One SGD step of the shipped optimizer; ``stochastic``: then round the weights stochastically to that many
    bits."""
    (f,), _ = s.model(None, inputs={"x": s.xi})
    (0.5 * ((f - s.y) ** 2).sum(-1).mean()).backward()
    s.optimizer.step()
    s.optimizer.zero_grad()
    if stochastic:
        with torch.no_grad():
            for w in (s.model.params["W_1__0"], s.model.params["W_2__0"]):
                w.copy_(stochastic_round(w, stochastic, g))


def run(s: Saddle, horizon: int, stochastic: int | None = None, g: torch.Generator | None = None):
    """(escape step or None, whether the copies stayed bitwise identical) for SGD from the saddle."""
    w1, w2 = s.model.params["W_1__0"], s.model.params["W_2__0"]
    identical = True
    for t in range(horizon + 1):
        identical = identical and bool(torch.equal(w1[0], w1[1]) and torch.equal(w2[:, 0], w2[:, 1]))
        if abs(mode_coordinate(s)) >= s.threshold:
            return t, identical
        step(s, stochastic, g)
    return None, identical


def inject(s: Saddle, mu: float) -> None:
    """Split the copies by mode coordinate ``mu``."""
    with torch.no_grad():
        for w, half in zip((s.model.params["W_1__0"], s.model.params["W_2__0"].T), s.mode):
            w[0] += mu * half
            w[1] -= mu * half


def measured_growth(s: Saddle, mu: float, steps: int) -> float:
    """Per-step log growth of an injected mode coordinate ``mu`` over the second half of ``steps`` steps (past the
    empty momentum buffer's transient)."""
    inject(s, mu)
    path = []
    for _ in range(steps):
        step(s)
        path.append(abs(mode_coordinate(s)))
    return math.log(path[-1] / path[steps // 2 - 1]) / (steps - steps // 2)


def mode_steps(s: Saddle, mu: float, coupling: float | None = None) -> float:
    """Steps for the mode from coordinate ``mu`` with an empty momentum buffer to the threshold (no decay): the
    growing root's amplitude mu (1 + x - r2) / (r1 - r2), then `escape_steps`. ``coupling``: x in place of the
    saddle's (e.g. the cross block's alone)."""
    if s.decay:
        raise ValueError("mode_steps covers the undecayed map")
    x = s.coupling if coupling is None else coupling
    r1 = math.exp(s.log_growth(x))
    r2 = s.momentum / r1
    return escape_steps(math.log(r1), mu * (1 + x - r2) / (r1 - r2), s.threshold)


def predicted_steps(s: Saddle, u: float, coupling: float | None = None) -> float:
    """Mean escape step of a stochastic-rounding seed entering at step 1 (as `seeded_escape_shipped.predicted_steps`);
    ``coupling`` as in `mode_steps`."""
    return 1.5 + mode_steps(s, stochastic_rounding_seed(u) * s.mode_seed * math.exp(LOG_ABS_NORMAL), coupling)


def stochastic_escape(fn: str, width: int, seed: int, bits: int, horizon: int):
    s = saddle(fn, width, seed)
    return s, run(s, horizon, bits, torch.Generator().manual_seed(1000 + seed))


def shuffled_escape(fn: str, width: int, seed: int, horizon: int):
    s = saddle(fn, width, seed)
    with shuffled_reductions(torch.Generator().manual_seed(1000 + seed)):
        return s, run(s, horizon)


def _saddles(fn: str, width: int, seeds) -> list[int]:
    """The seeds whose symmetric fixed point the search finds (`saddle` raises otherwise)."""
    found = []
    for seed in seeds:
        try:
            saddle(fn, width, seed, torch.float64)
            found.append(seed)
        except ValueError:
            pass
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--widths", type=int, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--horizon", type=int, default=300)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for fn in ("relu", "tanh", "gelu"):
        graph, d = derived(fn)
        engine_seed = reduction_seed(graph, "W_1", "W_2")
        try:
            block_orders = ", ".join(str(r.value) if r is not None else "none"
                                     for r in blocks(d, SGD, "W_1", "W_2"))
        except DerivationError as error:
            block_orders = str(error)
        print(f"\n== {fn}: engine blocks (cross, curvature) {block_orders}, reduction seed u {engine_seed}")
        anchor = None
        for width in args.widths:
            seeds = _saddles(fn, width, range(args.seeds))
            runs = [stochastic_escape(fn, width, seed, 8, args.horizon) for seed in seeds]
            steps = [t for _, (t, _) in runs]
            print(f"  n={width} ({len(seeds)}/{args.seeds} seeds with a found saddle): x "
                  f"{mean([s.coupling for s, _ in runs]):.4f} cross {mean([s.cross for s, _ in runs]):.4f} min "
                  f"curvature eigenvalue {mean([s.curvature[0] for s, _ in runs]):+.4f} |H_RR| "
                  f"{max(s.right_block for s, _ in runs):.1e}")
            print(f"    bf16 SR escape {steps}: mean {mean([t for t in steps if t is not None]):.2f}, predicted "
                  f"{mean([predicted_steps(s, 2.0 ** -8) for s, _ in runs]):.2f} (cross block alone "
                  f"{mean([predicted_steps(s, 2.0 ** -8, s.cross) for s, _ in runs]):.2f})")
            null = [run(saddle(fn, width, seed), 100) for seed in seeds[:3]]
            print(f"    null fixed-order fp32 (escape, identical): {null}")
            shuffled = [shuffled_escape(fn, width, seed, args.horizon) for seed in seeds]
            times = [t for _, (t, _) in shuffled]
            lam = mean([s.log_growth() for s, _ in shuffled])
            anchor = mean(times) if anchor is None else anchor
            grown = engine_seed.value({"width": width / args.widths[0], "batch": 1.0})
            print(f"    shuffled fp32 escape {times}: mean {mean(times):.2f}, engine seed shift from n="
                  f"{args.widths[0]}: {anchor - math.log(grown) / lam:.2f}")
        s = saddle(fn, BASE, 0, torch.float64)
        mu = 1e-6 * s.threshold / THRESHOLD
        inject(s, mu)
        print(f"  injected float64: escape {run(s, args.horizon)[0]}, mode_steps {mode_steps(s, mu):.2f} (cross "
              f"block alone: {mode_steps(s, mu, s.cross):.2f})")
    print("\nstable case: tanh, plain GD (beta 0), decoupled lr wd")
    for decay in (0.0, 0.06, 0.12):
        for seed in range(3):
            s = saddle("tanh", BASE, seed, torch.float64, decay=decay, momentum=0.0)
            line = (f"  lr wd {decay} seed {seed}: x {s.coupling:.4f} cross {s.cross:.4f} curvature "
                    f"{[round(e, 4) for e in s.curvature]}; growth predicted {s.log_growth():+.5f}, cross alone "
                    f"{s.log_growth(s.cross):+.5f}, measured {measured_growth(s, 1e-10, 60):+.5f}")
            seeded = saddle("tanh", BASE, seed, decay=decay, momentum=0.0)
            print(line + f"; bf16 SR escape {run(seeded, args.horizon, 8, torch.Generator().manual_seed(seed))}")


if __name__ == "__main__":
    main()
