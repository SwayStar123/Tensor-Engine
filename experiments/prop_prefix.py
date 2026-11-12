"""Depth coherence of the init map (PROP prefix) of T-step gradient histories on the shipped pre-norm MLP stack.

``python -m experiments.prop_prefix run ...`` appends rows to ``results/prop_prefix/<name>.jsonl``;
``python -m experiments.prop_prefix report`` prints mean +- sd over seeds and log-log slopes in L +- SE per arm.

Q_l = c[F_l^0(x_l^T) - F_l^0(x_l^0)] is the init block applied to the trained stream (alpha = 1/2 imposed, or the derived
alpha = 1). kappa = |sum Q_l|^2 / sum |Q_l|^2; C = max_m L |sum_{l<=m} Q_l|^2 / sum_{l<=m} |x_l^T - x_l^0|^2 (prefix);
disp = sup_l rms(x_l^T - x_l^0); own_L = L mean_l rms of the trained block minus the init block on the trained stream;
align_abs = sqrt(L) mean_l |cos(zeta_l, x_l^T - x_l^0)| with zeta_l = c J_l^0T g^0_{l+1} (the init block's VJP of the
init backward signal at block l+1; layers with no stream change are skipped); neg_frac = fraction of those layers with
cos < 0; align_null = sqrt(L) E|cos| of two independent uniform directions in dimension n P, the value align_abs takes
without alignment (rays with n P << L cannot detect O(c) alignment). Norms sum over coordinates and inputs (the Lean
predicate's max over inputs agrees at P = 1).
Nulls (init only): N1 a random embedding perturbation propagated through the init network, N2 one fixed direction added
at every layer; control P1 an input change at layer l aligned with block l's backward sensitivity: kappa grows linearly
with L (a fixed fraction of L), the nulls stay O(1).
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import sys
import time
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.prenorm_depth_alpha import _block_change, _states, slope_with_se
from tensor_engine import ADAM, SGD, Assumptions, Mono, derive_for, parameterize
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.models import prenorm_mlp_stack
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer

OUT = Path("results/prop_prefix")
D = torch.float64
IN = 4
ADAM_EPS = 1e-4                                                            # base Adam eps: an O(1) constant the engine leaves open
OPTIMIZERS = {"sgd": SGD, "adam": ADAM}
STATS = ("kQ", "pref", "disp", "own_L", "align_abs", "align_null", "neg_frac")
CONTROLS = ("N1", "N2", "P1")
ARM = ("alpha", "opt", "ray", "P", "lr", "frozen")


@cache
def derivation(alpha: str, opt: str):
    imposed = Mono.of(depth="-1/2") if alpha == "half" else None          # None: the engine derives alpha = 1
    graph = prenorm_mlp_stack(imposed)
    d = derive_for(graph, OPTIMIZERS[opt], Assumptions(), init_independent_of=("depth",) if imposed else ())
    assert not d.unresolved, d.unresolved
    return graph, d, parameterize(d, OPTIMIZERS[opt])


def build(alpha: str, opt: str, n: int, L: int, seed: int) -> GraphModel:
    graph, d, rules = derivation(alpha, opt)
    torch.manual_seed(seed)
    shape = Shape({"in": IN, "d_model": 1, "d_ff": 1, "out": 1}, {"width": float(n), "depth": float(L)}, {"stream": 1})
    return GraphModel(graph, d, rules, shape).to(D)


def width(ray: str, L: int) -> int:
    """``n=L``, ``n=4L`` or ``n=<int>``."""
    mult = ray.removeprefix("n=")
    return L * int(mult[:-1] or 1) if mult.endswith("L") else int(mult)


def regression_batch(P: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(777)                               # fixed data, shared by all seeds
    x = torch.randn(P, 1, IN, generator=gen, dtype=D)
    return x, torch.tensor([1.0, -1.0, 0.5, -0.5][:P], dtype=D).view(P, 1, 1)


def stream_states(model: GraphModel, x: torch.Tensor) -> list[torch.Tensor]:
    return _states(model(None, inputs={"x": x}, record=True)[1])


def vjp(model: GraphModel, layer: int, h: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """c J_l(h)^T v of the block change."""
    h = h.detach().clone().requires_grad_(True)
    return torch.autograd.grad((_block_change(model, layer, h) * v).sum(), h)[0]


def sq(v: torch.Tensor) -> float:
    return float(v.square().sum())


def kappa(parts: list[torch.Tensor]) -> float:
    return sq(sum(parts)) / sum(sq(p) for p in parts)


def init_changes(init: GraphModel, s0: list[torch.Tensor], moved: list[torch.Tensor]) -> list[torch.Tensor]:
    """Q_l for the L blocks: the init block at the moved input minus at the init stream."""
    with torch.no_grad():
        return [_block_change(init, l, moved[l]) - _block_change(init, l, s0[l]) for l in range(len(s0) - 1)]


def controls(init: GraphModel, s0: list[torch.Tensor], n: int, seed: int, size: float = 0.3) -> dict[str, float]:
    L, P = len(s0) - 1, s0[0].shape[0]
    gen = torch.Generator().manual_seed(10_000 + seed)

    def rnd() -> torch.Tensor:
        return torch.randn(s0[0].shape, generator=gen, dtype=D)

    def scale(u: torch.Tensor) -> torch.Tensor:                            # rms `size` over coordinates and inputs
        return size * u / (sq(u) / (n * P)) ** .5

    with torch.no_grad():
        h = s0[0] + scale(rnd())
        propagated = [h]
        for l in range(L):
            h = h + _block_change(init, l, h)
            propagated.append(h)
        v = scale(rnd())
    w = rnd()
    aligned = [s0[l] + scale(vjp(init, l, s0[l], w)) for l in range(L)]
    return {"N1": kappa(init_changes(init, s0, propagated)), "N2": kappa(init_changes(init, s0, [s + v for s in s0])),
            "P1": kappa(init_changes(init, s0, aligned))}


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a * b).sum() / (a.norm() * b.norm()))


def abs_cosine_null(dim: int) -> float:
    """E|cos| of two independent uniform directions in R^dim: Gamma(dim/2) / (sqrt(pi) Gamma((dim+1)/2))."""
    return math.exp(math.lgamma(dim / 2) - math.lgamma((dim + 1) / 2)) / math.sqrt(math.pi)


def summarize(Q: list[torch.Tensor], own: list[torch.Tensor], dx: list[torch.Tensor], zeta: list[torch.Tensor],
              n: int) -> dict:
    """The statistics of the docstring: ``Q``, ``own``, ``zeta`` per block, ``dx`` per stream state (L + 1); ``n`` the width."""
    L, norm = len(Q), n * Q[0].shape[0]
    pref, csum, dsum = 0.0, 0, 0.0
    for q, d in zip(Q, dx):
        csum, dsum = csum + q, dsum + sq(d)
        if dsum > 0:
            pref = max(pref, L * sq(csum) / dsum)
    moved = np.array([cosine(z, d) for z, d in zip(zeta, dx) if sq(d) > 0])
    return {"kQ": kappa(Q), "pref": pref, "disp": max((sq(d) / norm) ** .5 for d in dx),
            "own_L": L * float(np.mean([(sq(o) / norm) ** .5 for o in own])),
            "align_abs": L ** .5 * float(np.abs(moved).mean()), "align_null": L ** .5 * abs_cosine_null(norm),
            "neg_frac": float((moved < 0).mean())}


def loss_of(out: list[torch.Tensor], y: torch.Tensor) -> torch.Tensor:
    return 0.5 * (out[0][0] - y).square().mean()


def init_backward_vjps(init: GraphModel, s0: list[torch.Tensor], x: torch.Tensor, y: torch.Tensor) -> list[torch.Tensor]:
    """zeta_l = c J_l^0T g^0_{l+1}: block l's VJP of the init loss gradient at its output."""
    out, recorded = init(None, inputs={"x": x}, record=True, retain_grad=True)
    grads = torch.autograd.grad(loss_of(out, y), recorded["res"])
    return [vjp(init, l, s0[l], g) for l, g in enumerate(grads)]


@torch.no_grad()
def statistics(init: GraphModel, model: GraphModel, s0: list[torch.Tensor], st: list[torch.Tensor],
               zeta: list[torch.Tensor], n: int) -> dict:
    L = len(s0) - 1
    own = [_block_change(model, l, st[l]) - _block_change(init, l, st[l]) for l in range(L)]
    return summarize(init_changes(init, s0, st[:L]), own, [a - b for a, b in zip(st, s0)], zeta, n)


def input_readers(graph: Graph) -> set[str]:
    """Parameters whose op reads a graph input (a tensor no op produces): the input embedding, from structure."""
    return {op.param.name for op in graph.ops if op.param is not None and any(t.producer is None for t in op.inputs)}


def optimizer_for(model: GraphModel, opt: str, lr: float, frozen: bool = False) -> EngineOptimizer:
    """The shipped groups and optimizer; ``frozen`` sets the input embedding's lr to 0."""
    embedding = input_readers(model.graph)
    groups = param_groups(model, lr, ADAM_EPS if opt == "adam" else None, optimizer=OPTIMIZERS[opt],
                          base_betas=(0.9, 0.99))
    for group in groups:
        if frozen and group["name"].rsplit("__", 1)[0] in embedding:
            group["lr"] = 0.0
    return EngineOptimizer(groups)


def train_step(model: GraphModel, optimizer: EngineOptimizer, x: torch.Tensor, y: torch.Tensor) -> None:
    optimizer.zero_grad()
    loss_of(model(None, inputs={"x": x}), y).backward()
    optimizer.step()


def run_case(alpha: str, opt: str, ray: str, L: int, seed: int, P: int, lr: float, steps: tuple[int, ...],
             frozen: bool = False, ctrl: bool = False) -> list[dict]:
    n = width(ray, L)
    model = build(alpha, opt, n, L, seed)
    init = copy.deepcopy(model)
    x, y = regression_batch(P)
    optimizer = optimizer_for(model, opt, lr, frozen)
    with torch.no_grad():
        s0 = stream_states(model, x)
    zeta = init_backward_vjps(init, s0, x, y)
    base = dict(alpha=alpha, opt=opt, ray=ray, n=n, L=L, seed=seed, P=P, lr=lr, frozen=frozen)
    rows = [{"type": "ctrl", **base, **controls(init, s0, n, seed)}] if ctrl else []
    done = 0
    for T in steps:
        for _ in range(T - done):
            train_step(model, optimizer, x, y)
        done = T
        with torch.no_grad():
            st = stream_states(model, x)
            loss = float(loss_of(model(None, inputs={"x": x}), y))
        rows.append({"type": "run", **base, "T": T, "loss": loss, **statistics(init, model, s0, st, zeta, n)})
    return rows


def run(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.name}.jsonl"
    for alpha, opt, ray, P in itertools.product(args.alpha, args.opt, args.ray, args.P):
        for L in args.depths:
            start = time.time()
            for seed in range(args.seeds):
                rows = run_case(alpha, opt, ray, L, seed, P, args.lr, tuple(args.steps), args.freeze_emb, args.ctrl)
                with open(path, "a") as f:
                    f.writelines(json.dumps(row) + "\n" for row in rows)
            print(f"{alpha} {opt} {ray} P={P} L={L} n={width(ray, L)}: {time.time() - start:.0f}s", flush=True)


def cells(rows: list[dict], key: str, depths: list[int]) -> str:
    per = [[r[key] for r in rows if r["L"] == L] for L in depths]
    return " ".join(f"L{L}:{np.mean(v):.3g}±{np.std(v, ddof=1) if len(v) > 1 else 0:.2g}" for L, v in zip(depths, per))


def slope_text(rows: list[dict], key: str, depths: list[int]) -> str:
    if len(depths) < 3:
        return "slope n/a (< 3 depths)"
    if min(r[key] for r in rows) <= 0:
        return "slope n/a (non-positive values)"
    s, se = slope_with_se([r["L"] for r in rows], [r[key] for r in rows])
    return f"slope {s:+.3f}±{se:.3f}"


def report(rows: list[dict]) -> None:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["type"], *(r[k] for k in ARM), r.get("T"))].append(r)
    for (kind, *arm, T), rs in sorted(groups.items(), key=str):
        depths = sorted({r["L"] for r in rs})
        print(f"\n{'controls (init only)' if kind == 'ctrl' else 'run'}: " + " ".join(f"{k}={v}" for k, v in zip(ARM, arm))
              + ("" if T is None else f" T={T}") + f"  seeds={len({r['seed'] for r in rs})}")
        for key in CONTROLS if kind == "ctrl" else STATS:
            print(f"  {key:6s} {cells(rs, key, depths)}   {slope_text(rs, key, depths)}")


def main() -> None:
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("run", help="append rows for the product of the arms")
    r.add_argument("--alpha", nargs="+", choices=("half", "one"), default=["half"])
    r.add_argument("--opt", nargs="+", choices=tuple(OPTIMIZERS), default=["adam"])
    r.add_argument("--ray", nargs="+", default=["n=L"], help="n=L, n=4L or n=<int>")
    r.add_argument("--P", nargs="+", type=int, choices=(1, 2, 3, 4), default=[1], help="inputs in the fixed batch")
    r.add_argument("--depths", nargs="+", type=int, default=[8, 16, 32, 64, 128])
    r.add_argument("--steps", nargs="+", type=int, default=[1, 2, 4, 8], help="T: gradient steps measured at")
    r.add_argument("--lr", type=float, default=0.1)
    r.add_argument("--seeds", type=int, default=3)
    r.add_argument("--freeze-emb", action="store_true", help="embedding lr 0")
    r.add_argument("--ctrl", action="store_true", help="also the init-only nulls and the positive control")
    for p in (r, sub.add_parser("report", help="mean ± sd over seeds and slopes per arm")):
        p.add_argument("--name", default="rows", help="results/prop_prefix/<name>.jsonl")
    args = ap.parse_args()
    if args.stage == "run":
        run(args)
    else:
        report([json.loads(line) for line in (OUT / f"{args.name}.jsonl").read_text().splitlines()])


if __name__ == "__main__":
    main()
