"""Measure dropout-rate transfer across residual depth.

The preregistered endpoint is the A2 per-seed optimum's change in dropout odds
from the base depth: A2 predicts equivalence to zero, while the null is a mean
change at or beyond one minimum grid interval in either direction.  A 90% paired
t interval entirely inside that margin rejects the null; A1 is a descriptive
comparison.  Three seeds and the fine odds grid are used; the full GPU sweep is
expected to take about 18 hours on one 24 GB GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, Graph, Mono, parameterize
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer

OUT = Path("results/dropout_transfer")
D_IN, D_OUT, WIDTH, FF, L0 = 32, 10, 128, 256, 2
BASE = {"in": D_IN, "d": WIDTH, "ff": FF, "out": D_OUT, "heads": 1, "head_dim": WIDTH}
FAMILIES = {"half": (Fraction(1, 2), False), "one": (Fraction(1), False), "a2": (Fraction(1), True)}
DEPTHS = (2, 8, 32)
RATES = (0.0, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 0.85)
RATE_ODDS = tuple(rate / (1.0 - rate) for rate in RATES)
MOVEMENT_MARGIN = min(right - left for left, right in zip(RATE_ODDS, RATE_ODDS[1:]))
LRS = tuple(2.0 ** e for e in range(-12, -6))        # 2^-12 .. 2^-7
N_TRAIN, N_VAL, N_TEST, NOISE, BATCH = 1024, 2048, 4096, 0.2, 64
EVAL_EVERY, BASE_EPS, WARMUP = 2, 1e-12, 50


# ----- graph, data ---------------------------------------------------------------------------------------------------

def stack(alpha: Fraction, a2: bool, p0: float) -> Graph:
    g = Graph()
    d, f = g.dim("d", width=1), g.dim("ff", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "embed"), "stream", depth=Mono.of(depth=1))
    a = g.norm(h, "ln_attn")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{name}") for name in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    attended = g.attend(g.softmax(scores, "probs"), v, "attn")
    attention = g.linear(g.reshape(attended, (d,), "merge"), d, "W_o")
    h = g.residual(h, attention, "res_attn", scale=Mono.of(depth=-alpha))
    b = g.linear(g.act(g.linear(g.norm(h, "ln"), f, "W_up"), "relu", name="u"), d, "W_down")
    if a2:
        b = g.dropout(g.scale(b, Mono.of(depth=-alpha), name="scaled"), p0, name="drop",
                      ratio=Mono.of(depth=Fraction(1, 2)))
        h = g.residual(h, b, "res", scale=Mono())
    else:
        b = g.dropout(b, p0, name="drop", ratio=Mono())
        h = g.residual(h, b, "res", scale=Mono.of(depth=-alpha))
    g.loss(g.linear(g.norm(h, "ln_f"), g.dim("out"), "readout"))
    return g


_DATA = None


def data():
    """Fixed task: teacher, noisy train set, clean validation and test sets (cached per process)."""
    global _DATA
    if _DATA is None:
        gen = torch.Generator().manual_seed(2024)
        w1 = torch.randn(D_IN, 64, generator=gen) / math.sqrt(D_IN)
        w2 = torch.randn(64, D_OUT, generator=gen) / 8
        teacher = lambda x: torch.tanh(x @ w1 * 1.5) @ w2          # noqa: E731

        def draw(n):
            x = torch.randn(n, D_IN, generator=gen)
            return x, teacher(x).argmax(1)

        (xt, yt), (xv, yv), (xs, ys) = draw(N_TRAIN), draw(N_VAL), draw(N_TEST)
        flip = torch.rand(N_TRAIN, generator=gen) < NOISE
        yt = torch.where(flip, torch.randint(0, D_OUT, (N_TRAIN,), generator=gen), yt)
        _DATA = {"train": (xt, yt), "val": (xv, yv), "test": (xs, ys)}
    return _DATA


# ----- one run -------------------------------------------------------------------------------------------------------

def build(family: str, depth: int, p0: float, seed: int):
    alpha, a2 = FAMILIES[family]
    graph = stack(alpha, a2, p0)
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    assert not d.unresolved, d.unresolved
    rules = parameterize(d, ADAM)
    torch.manual_seed(seed)
    ratios = {"width": 1.0, "depth": depth / L0}
    model = GraphModel(graph, d, rules, Shape(BASE, ratios, {"stream": L0}))
    return graph, d, model


def executed_rate(model: GraphModel) -> float:
    from tensor_engine.defn.term import Draw, walk
    from tensor_engine.primitives import of
    op, = (o for o in model.graph.ops if o.kind == "dropout")
    mask, = (t for t in walk(of(op).defn(op).out) if isinstance(t, Draw))
    return mask.law.probability(model.ctx)


@torch.no_grad()
def evaluate(model, split):
    x, y = data()[split]
    model.eval()
    logits = model(None, inputs={"x": x[:, None, :]})[0][0][:, 0]
    model.train()
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


def run(family: str, depth: int, p0: float, lr: float, seed: int, epochs: int) -> dict:
    t0 = time.time()
    graph, d, model = build(family, depth, p0, seed)
    groups = param_groups(model, lr, BASE_EPS, optimizer=ADAM, base_betas=(0.9, 0.99))
    base = [g["lr"] for g in groups]
    before = [parameter.detach().clone() for group in groups for parameter in group["params"]]
    opt = EngineOptimizer(groups)
    xt, yt = data()["train"]
    gen = torch.Generator().manual_seed(1000 + seed)
    best = {"val_loss": float("inf")}
    curve, step = [], 0
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(N_TRAIN, generator=gen)
        for i in range(0, N_TRAIN, BATCH):
            idx = perm[i:i + BATCH]
            for g, b in zip(opt.param_groups, base):
                g["lr"] = b * min(1.0, (step + 1) / WARMUP)
            loss = loss_fn(model(None, inputs={"x": xt[idx][:, None, :]})[0], yt[idx][:, None])
            if not torch.isfinite(loss):
                return {"family": family, "depth": depth, "p0": p0, "lr": lr, "seed": seed, "diverged": True,
                        "val_loss": float("inf"), "test_loss": float("inf"), "val_acc": 0.0, "test_acc": 0.0,
                        "p": executed_rate(model), "curve": curve, "seconds": time.time() - t0}
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
        if epoch % EVAL_EVERY == 0 or epoch == epochs:
            vl, va = evaluate(model, "val")
            curve.append((epoch, vl, va))
            if vl < best["val_loss"]:
                tl, ta = evaluate(model, "test")
                best = {"val_loss": vl, "val_acc": va, "test_loss": tl, "test_acc": ta, "epoch": epoch}
    parameters = [parameter for group in opt.param_groups for parameter in group["params"]]
    parameter_update = math.sqrt(sum((parameter.detach() - initial).double().pow(2).sum().item()
                                     for parameter, initial in zip(parameters, before)) /
                                 sum(parameter.numel() for parameter in parameters))
    return {"family": family, "depth": depth, "p0": p0, "lr": lr, "seed": seed, "p": executed_rate(model),
            "parameter_update": parameter_update,
            "optimizer_groups": [{"direction": group["direction"], "lr": rate}
                                 for group, rate in zip(opt.param_groups, base)],
            "final_val_loss": curve[-1][1], "curve": curve, "seconds": time.time() - t0, **best}


def _job(args):
    torch.set_num_threads(1)
    return run(*args)


def execute(jobs, path: Path, workers: int):
    """Run jobs not yet in ``path`` (jsonl; resumable), appending results as they finish."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["family"], r["depth"], r["p0"], r["lr"], r["seed"]))
    todo = [j for j in jobs if (j[0], j[1], j[2], j[3], j[4]) not in done]
    print(f"{len(todo)} runs to do ({len(done)} done) -> {path}", flush=True)
    t0 = time.time()
    with Pool(workers) as pool, path.open("a") as f:
        for n, r in enumerate(pool.imap_unordered(_job, todo), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 10 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)


def load(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines()]


# ----- stages --------------------------------------------------------------------------------------------------------

def stage_lr(args):
    depths = [int(x) for x in args.depths.split(",")]
    jobs = [(fam, depth, 0.1, lr, seed, args.epochs) for fam in FAMILIES for depth in depths for lr in LRS
            for seed in range(args.lr_seeds)]
    execute(jobs, OUT / "lr.jsonl", args.workers)
    chosen = {}
    rs = load(OUT / "lr.jsonl")
    for fam in FAMILIES:
        chosen[fam] = {}
        for depth in depths:
            row = []
            for lr in LRS:
                cell = [r for r in rs if r["family"] == fam and r["depth"] == depth and r["lr"] == lr]
                by_seed = {r["seed"]: r for r in cell}
                expected = set(range(args.lr_seeds))
                if len(by_seed) != len(cell) or set(by_seed) != expected:
                    raise ValueError(f"incomplete LR cell family={fam}, depth={depth}, lr={lr}: "
                                     f"expected seeds {sorted(expected)}, got {sorted(by_seed)}")
                v = [by_seed[seed]["val_loss"] for seed in sorted(expected)]
                if any(not math.isfinite(value) for value in v):
                    raise ValueError(f"non-finite LR cell family={fam}, depth={depth}, lr={lr}")
                row.append((float(np.mean(v)), lr))
            print(f"{fam} depth {depth}: " + "  ".join(f"2^{math.log2(lr):.0f}: {m:.4f}" for m, lr in row))
            chosen[fam][str(depth)] = min(row)[1]
    (OUT / "lr_chosen.json").write_text(json.dumps(chosen))
    print("chosen learning rates:", chosen)


def stage_grid(args):
    chosen = json.loads((OUT / "lr_chosen.json").read_text())
    depths = [int(x) for x in args.depths.split(",")]
    jobs = [(fam, L, p0, chosen[fam][str(L)], seed, args.epochs)
            for L in reversed(depths) for fam in FAMILIES for p0 in RATES
            for seed in range(args.seeds)]
    execute(jobs, OUT / "grid.jsonl", args.workers)


def ms(v):
    return f"{np.mean(v):.4f}+-{np.std(v, ddof=1) if len(v) > 1 else 0:.4f}"


def paired_movement_decisions(rs: list[dict]) -> list[dict]:
    """Test whether interpolated A2 optimum movement is equivalent to zero."""
    depths = sorted({r["depth"] for r in rs})
    if len(depths) < 2:
        raise ValueError("dropout report requires at least two depths")
    seeds = (0, 1, 2)
    optima = {}
    for family in ("one", "a2"):
        for depth in depths:
            for seed in seeds:
                cell = [r for r in rs if r["family"] == family and r["depth"] == depth and r["seed"] == seed]
                by_rate = {r["p0"]: r for r in cell}
                if len(by_rate) != len(cell) or set(by_rate) != set(RATES):
                    raise ValueError(f"incomplete report cell family={family}, depth={depth}, seed={seed}")
                losses = [by_rate[rate]["val_loss"] for rate in RATES]
                if any(not math.isfinite(value) for value in losses):
                    raise ValueError(f"non-finite report cell family={family}, depth={depth}, seed={seed}")
                index = min(range(len(RATES)), key=losses.__getitem__)
                label = f"family={family}, depth={depth}, seed={seed}"
                if index == 0 or index == len(RATES) - 1:
                    raise ValueError(f"unbracketed optimum for {label}")
                x0, x1, x2 = RATE_ODDS[index - 1:index + 2]
                y0, y1, y2 = losses[index - 1:index + 2]
                if not y1 < min(y0, y2):
                    raise ValueError(f"ambiguous optimum for {label}")
                slope_left = (y1 - y0) / (x1 - x0)
                slope_right = (y2 - y1) / (x2 - x1)
                curvature = (slope_right - slope_left) / (x2 - x0)
                linear = slope_left - curvature * (x0 + x1)
                optimum = -linear / (2.0 * curvature) if curvature > 0 else math.nan
                if not math.isfinite(optimum) or not x0 <= optimum <= x2:
                    raise ValueError(f"invalid optimum interpolation for {label}")
                optima[family, depth, seed] = optimum

    base = depths[0]
    decisions = []
    for depth in depths[1:]:
        a1 = np.array([optima["one", depth, seed] - optima["one", base, seed] for seed in seeds], dtype=float)
        a2 = np.array([optima["a2", depth, seed] - optima["a2", base, seed] for seed in seeds], dtype=float)
        # A 90% CI is the standard two-one-sided-tests interval for 5% equivalence tests.
        half_width = 2.920 * float(np.std(a2, ddof=1)) / math.sqrt(len(seeds))
        low, high = float(np.mean(a2) - half_width), float(np.mean(a2) + half_width)
        equivalent = low > -MOVEMENT_MARGIN and high < MOVEMENT_MARGIN
        decisions.append({"depth": depth, "coordinate": "dropout_odds", "null_margin": MOVEMENT_MARGIN,
                          "a1_movement": a1.tolist(), "a2_movement": a2.tolist(),
                          "a2_mean": float(np.mean(a2)), "a2_ci90": [low, high],
                          "verdict": "equivalent" if equivalent else "not_equivalent"})
    return decisions


def stage_report():
    rs = [r for r in load(OUT / "grid.jsonl")]
    depths = sorted({r["depth"] for r in rs})
    print(f"runs: {len(rs)}, diverged: {sum(bool(r.get('diverged')) for r in rs)}, "
          f"total run seconds {sum(r['seconds'] for r in rs):.0f}")
    for fam in FAMILIES:
        print(f"\n=== family {fam} (alpha = {FAMILIES[fam][0]}{', A2' if FAMILIES[fam][1] else ''}) ===")
        for L in depths:
            sub = [r for r in rs if r["family"] == fam and r["depth"] == L]
            if not sub:
                continue
            print(f"L = {L}")
            print("  p0    exec p   val loss          test loss         test acc   best ep   per-seed p* votes")
            table = {}
            for p0 in RATES:
                runs = [r for r in sub if r["p0"] == p0]
                if not runs:
                    continue
                table[p0] = runs
                print(f"  {p0:<5} {runs[0]['p']:.3f}   {ms([r['val_loss'] for r in runs])}  "
                      f"{ms([r['test_loss'] for r in runs])}  {np.mean([r['test_acc'] for r in runs]):.3f}     "
                      f"{np.mean([r.get('epoch', 0) for r in runs]):5.1f}")
            means = {p0: np.mean([r["val_loss"] for r in runs]) for p0, runs in table.items()}
            best = min(means, key=means.get)
            seeds = sorted({r["seed"] for r in sub})
            per_seed = []
            for s in seeds:
                m = {p0: [r["val_loss"] for r in runs if r["seed"] == s][0] for p0, runs in table.items()
                     if any(r["seed"] == s for r in runs)}
                per_seed.append(min(m, key=m.get))
            gain_val = means[0.0] - means[best]
            gain_test = np.mean([r["test_loss"] for r in table[0.0]]) - np.mean([r["test_loss"] for r in table[best]])
            seed_gain = [[r["val_loss"] for r in table[0.0] if r["seed"] == s][0]
                         - [r["val_loss"] for r in table[best] if r["seed"] == s][0] for s in seeds]
            print(f"  -> p* = {best} (executed {table[best][0]['p']:.3f}); per-seed argmin {per_seed}; "
                  f"val gain over p=0 {gain_val:.4f} (per seed {np.round(seed_gain, 4).tolist()}); "
                  f"test gain {gain_test:.4f}")
    print(f"\n=== paired A1/A2 movement (dropout odds; null margin {MOVEMENT_MARGIN:.4g}) ===")
    for decision in paired_movement_decisions(rs):
        print(f"L = {decision['depth']}: A1 {decision['a1_movement']}, A2 {decision['a2_movement']}; "
              f"A2 mean {decision['a2_mean']:.3f}, equivalence 90% CI "
              f"[{decision['a2_ci90'][0]:.3f}, {decision['a2_ci90'][1]:.3f}]; "
              f"{decision['verdict']}")


def validate_configuration(args, parser: argparse.ArgumentParser) -> None:
    if args.seeds != 3:
        parser.error("--seeds must be 3")
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.lr_seeds != 3:
        parser.error("--lr-seeds must be 3")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    try:
        depths = [int(value) for value in args.depths.split(",")]
    except ValueError:
        parser.error("--depths must contain integers")
    if len(depths) < 2:
        parser.error("--depths must contain at least two depths")
    if len(set(depths)) != len(depths):
        parser.error("--depths must not contain duplicate depths")
    if any(depth <= 0 for depth in depths):
        parser.error("--depths must contain only positive depths")


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["lr", "grid", "report", "time"])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--smoke", action="store_true", help="run one tiny CPU training cell")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--lr-seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--depths", default="2,8,32")
    args = ap.parse_args()
    validate_configuration(args, ap)
    OUT = Path(args.out)
    if args.smoke:
        result = run("a2", L0, 0.1, 2.0 ** -10, 0, 1)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "smoke.json").write_text(json.dumps(result))
        print(f"smoke val_loss={result['val_loss']:.4f}")
        return
    if args.stage == "time":
        for L in (2, 8, 32):
            r = run("a2", L, 0.1, 2.0 ** -10, 0, args.epochs)
            print(L, f"{r['seconds']:.1f}s", {k: r[k] for k in ("p", "val_loss", "test_loss", "test_acc", "epoch", "final_val_loss")})
        return
    if args.stage == "report":
        stage_report()
    else:
        {"lr": stage_lr, "grid": stage_grid}[args.stage](args)


if __name__ == "__main__":
    main()
