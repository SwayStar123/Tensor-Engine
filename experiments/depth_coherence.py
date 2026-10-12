"""How residual blocks' contributions add over depth: own updates vs propagated changes (CPU validation, todo P0.7.4).

Each residual write u (the MLP stack's block, or a transformer's attention / MLP sublayer; N of them, L layers) adds s * f_u
to the stream. After k steps of the engine's optimizer on a fixed batch, its change splits EXACTLY into
    own_u  = s (f_u(h_u^old; theta_u^new) - f_u(h_u^old; theta_u^old))   (run with only u's parameters new)
    prop_u = s (change of f_u in the full new run) - own_u                 (the stream's change pushed through u)
and own_u = own_direct_u (s dW_last x_old: the engine's "shared" channel) + own_local_u (dW of earlier matrices of u acting
through u's later random matrices). As a diagnostic, prop is also split into prop0 (the change pushed through u's INIT
weights: run with everything trained but u's weights) and cross (its change times u's update, second order).
Theory: own contributions share a direction (every u receives the same stream gradient), so they add coherently; propagated
changes add incoherently for independent blocks and coherently for depth-tied ones.
Statistics per family v: C = |sum_u v_u| / sqrt(sum_u |v_u|^2), shared fraction c2 = (C^2 - 1) / (N - 1), with nulls at
the operating point: random block signs eps_u (2000 draws; the literal "sign-flip" null, which keeps the blocks' mutual
correlations, contains the observed signs, and so cannot be exceeded at small N), random signs per entry (exact
incoherence with the blocks' norms and entry magnitudes: C^2 has mean 1 and a closed-form variance, Gaussian quantiles),
and shuffled blocks (unit u from seed (u + r) mod 3, r = 0, 1, 2).

PRE-REGISTERED PREDICTIONS (2026-10-12; compared with the outputs, never edited afterwards):
P1 own coherent: c2_own Theta(1) and flat in L (|slope of log c2_own| <= 0.25) and above the sign-flip null's 97.5% quantile at every L >= 4, every optimizer, arch, arm. Equivalently slope of log C_own >= 0.3.
P2 own_local (MLP stack, W_a's update through W_b's random part): coherent like P1 (it is built through W_b^T).
P3 prop incoherent (untied): C_prop flat in L (slope of log C_prop <= 0.15), i.e. L*c2_prop = O(1); tied control: c2_prop Theta(1), above the null.
P4 arm A: stream change flat (slope in [-0.15, 0.15]); RMS of sum own flat; RMS of sum prop slope in [-0.7, -0.3] (sqrt(L) * L^-1). Arm B: stream change flat, sum own flat, sum prop flat (sqrt(L) L^-1/2).
P5 non-laziness r: arm A slope in [-0.15, 0.15]; arm B slope in [-0.65, -0.35].
P6 loss transfer, arm A: argmin lr moves by at most one grid step (factor 2) over L = 2..16, every optimizer and arch.

Arms: A = the engine's derivation (alpha = 1); B = branch multiplier L^-1/2 pinned with Assumptions(desiderata=()). Optimizers:
SGD, Adam, Muon on the hidden matrices with Adam elsewhere (derived with the same descriptor). Trained by `EngineOptimizer`
over `param_groups` (the executed update is the engine's), in float64. Slopes are least squares of log value on log L over
the depths run, per seed (mean and spread over 3 seeds). Data: MLP, Gaussian features with a fixed random teacher's class;
transformer, random tokens with one of two fixed random token maps chosen by the previous token's parity. One thread per process.

    python -m experiments.depth_coherence lr          # base lr per (arch, optimizer): argmin at L = 2, dev seeds 100, 101
    python -m experiments.depth_coherence decompose   # the measurements -> results/depth_coherence/decompose.jsonl
    python -m experiments.depth_coherence transfer    # lr grid x L -> results/depth_coherence/transfer.jsonl
    python -m experiments.depth_coherence report      # tables and verdicts -> results/depth_coherence/report.txt
    (decompose / report --lr-scale 0.25: the same at a quarter of the base lr, decompose_lr0.25.jsonl)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tensor_engine import ADAM, MUON, SGD, Assignment, Assumptions, Mono, derive_for, parameterize
from tensor_engine.param_geometry import both_fans_grow, is_matrix, is_vector
from tensor_engine.primitives import of
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import BASE_EPS, _ratios
from tests.models import deep_transformer, prenorm_mlp_stack

torch.set_num_threads(1)
OUT = Path("results/depth_coherence")
D = torch.float64
OLD = "init|"
BASE_DEPTH = 2
SEEDS = (0, 1, 2)
DEV_SEEDS = (100, 101)
DEPTHS = (2, 4, 8, 16, 32)
TRANSFER_DEPTHS = (2, 4, 8, 16)
STEPS = (1, 5)
TRANSFER_STEPS = 50
SIGN_DRAWS = 2000
Z975 = 1.959964
FAMILIES = ("own", "direct", "local", "prop", "prop0", "cross")
BASES = {"mlp": {"in": 16, "d_model": 64, "d_ff": 256, "out": 8},
         "transformer": {"vocab": 256, "d_model": 64, "heads": 2, "head_dim": 32, "d_ff": 256}}
BATCH = {"mlp": 256, "transformer": 8}                # training batch (positions: 1 and 32 per sample)
EVAL_BATCH = {"mlp": 1024, "transformer": 32}
MUON_HIDDEN = Assignment([(is_vector, ADAM, None), (both_fans_grow, MUON, None), (is_matrix, ADAM, None)], "muon_hidden")
OPTIMIZERS = {"sgd": SGD, "adam": ADAM, "muon": MUON_HIDDEN}
ARMS = {"A": (None, Assumptions()), "B": (Mono.of(depth="-1/2"), Assumptions(desiderata=()))}


# ----- model and data ---------------------------------------------------------------------------------------------------
class Probe(GraphModel):
    """A `GraphModel` that can read the init weights at chosen (parameter, layer) uses: ``reads_new(name, layer)`` says
    whether a use reads the trained weights (None: all do)."""
    reads_new = None

    def _key(self, op, layer):
        key = super()._key(op, layer)
        return key if self.reads_new is None or self.reads_new(op.param.name, layer) else OLD + key


def graph_for(arch: str, branch_scale, tied: bool):
    if arch == "transformer":
        return deep_transformer(branch_scale=branch_scale, tied_depth=tied)
    g = prenorm_mlp_stack(branch_scale)
    if tied:
        g.tie_depth("W_a", "W_b")
    return g


def build(arch: str, arm: str, opt: str, depth: int, seed: int, tied: bool = False):
    branch_scale, assumptions = ARMS[arm]
    graph = graph_for(arch, branch_scale, tied)
    optimizer = OPTIMIZERS[opt]
    d = derive_for(graph, optimizer, assumptions, init_independent_of=("depth",))
    rules = parameterize(d, optimizer)
    torch.manual_seed(seed)
    shape = Shape(BASES[arch], _ratios("depth", depth / BASE_DEPTH), {"stream": BASE_DEPTH})
    model = Probe(graph, d, rules, shape).double()
    for key, p in list(model.params.items()):
        model.params[OLD + key] = torch.nn.Parameter(p.detach().clone(), requires_grad=False)
    return model, optimizer


@dataclass
class Batch:
    tokens: torch.Tensor | None
    inputs: dict | None
    targets: torch.Tensor


_teacher = torch.Generator().manual_seed(12345)
TEACHER = (torch.randn(16, 32, generator=_teacher, dtype=D), torch.randn(32, 8, generator=_teacher, dtype=D))
TOKEN_MAPS = torch.randint(0, 256, (2, 256), generator=_teacher)


def make_batch(arch: str, n: int, seed: int) -> Batch:
    """MLP: Gaussian features, class = argmax of a fixed random teacher MLP. Transformer: uniform tokens, target = one of two
    fixed random maps of the token, chosen by the parity of the previous token (a unigram table reaches only ln 2)."""
    gen = torch.Generator().manual_seed(seed)
    if arch == "mlp":
        x = torch.randn(n, 1, 16, generator=gen, dtype=D)
        return Batch(None, {"x": x}, (torch.relu(x @ TEACHER[0]) @ TEACHER[1]).argmax(-1))
    tokens = torch.randint(0, 256, (n, 32), generator=gen)
    parity = torch.cat([torch.zeros(n, 1, dtype=torch.long), tokens[:, :-1] % 2], dim=1)
    return Batch(tokens, None, TOKEN_MAPS[parity, tokens])


def forward(model, batch: Batch, record: bool = False):
    return model(batch.tokens, record=record, inputs=batch.inputs)


def stepper(model, optimizer, lr: float):
    """A function taking one engine optimizer step on a batch."""
    opt = EngineOptimizer(param_groups(model, lr, BASE_EPS, optimizer=optimizer))

    def step(batch: Batch) -> None:
        opt.zero_grad()
        loss_fn(forward(model, batch)[0], batch.targets).backward()
        opt.step()
    return step


# ----- the decomposition ------------------------------------------------------------------------------------------------
@dataclass
class Unit:
    """One residual write: its layer, residual op, the matrix producing the branch, and the parameters of the branch."""
    layer: int
    residual: object
    linear: object
    params: frozenset


def units(model) -> list[Unit]:
    """The residual writes of the (single) stream, layer by layer; a branch's parameters are those of the ops it is computed
    from inside the block, back to the stream (or the previous write)."""
    (block,) = model.blocks.values()
    members = set(block.ops)

    def branch_params(branch):
        names, todo = set(), [branch]
        while todo:
            op = todo.pop().producer
            if op is None or op not in members or of(op).stream_role is not None:
                continue
            if op.param is not None:
                names.add(op.param.name)
            todo += op.inputs
        return frozenset(names)

    writes = [op for op in block.ops if of(op).stream_role == "update"]
    layers = model.shape.blocks(model.graph, next(iter(model.blocks)))
    return [Unit(layer, op, op.inputs[1].producer, branch_params(op.inputs[1])) for layer in range(layers) for op in writes]


@torch.no_grad()
def decompose(model, batch: Batch, us: list[Unit]):
    """(vectors per family, shape (N, positions x features)), the stream's change and the branches' size at init.
    ``prop`` (the stream's change pushed through u) is split into ``prop0``, pushed through u's init weights, and ``cross``,
    its change times the update of u's weights."""
    def run(reads_new):
        model.reads_new = reads_new
        try:
            return forward(model, batch, record=True)[1]
        finally:
            model.reads_new = None
    old, new = run(lambda name, layer: False), run(None)
    own, direct, prop, prop0, init = [], [], [], [], []
    for u in us:
        name, i = u.residual.inputs[1].name, u.layer
        s = model.factor(u.residual)
        only = run(lambda n, layer: n in u.params and layer == i)         # only u's weights trained
        but = run(lambda n, layer: not (n in u.params and layer == i))    # everything trained but u's weights
        o = s * (only[name][i] - old[name][i])
        key = model._key(u.linear, i)
        dW = (model.params[key] - model.params[OLD + key]) * model.use_multiplier(u.linear)
        direct.append(s * of(u.linear).run(u.linear, [old[u.linear.inputs[0].name][i]], dW, model.ctx))
        own.append(o)
        prop.append(s * (new[name][i] - old[name][i]) - o)
        prop0.append(s * (but[name][i] - old[name][i]))
        init.append(s * old[name][i])
    last = us[-1].residual.output.name
    stream0 = us[0].residual.inputs[0].name
    stream_change = new[last][-1] - old[last][-1]
    # the exact identity the families rest on: h_L = h_0 + sum_u s f_u, for the change too
    torch.testing.assert_close(stream_change, new[stream0][0] - old[stream0][0] + sum(own) + sum(prop), rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(old[last][-1], old[stream0][0] + sum(init), rtol=1e-9, atol=1e-12)
    flat = {f: torch.stack([v.flatten() for v in vs]) for f, vs in
            (("own", own), ("direct", direct), ("prop", prop), ("prop0", prop0))}
    flat["local"] = flat["own"] - flat["direct"]
    flat["cross"] = flat["prop"] - flat["prop0"]
    return flat, stream_change, torch.stack([v.flatten() for v in init])


def c_squared(G: torch.Tensor) -> torch.Tensor:
    return G.sum() / G.trace()


def shared_fraction(c2: float, n: int) -> float:
    return (c2 - 1) / (n - 1)


def quantiles(values: torch.Tensor, n: int) -> list[float]:
    return [shared_fraction(q, n) for q in torch.quantile(values, torch.tensor([0.025, 0.975], dtype=values.dtype)).tolist()]


def nulls(V: torch.Tensor, gen: torch.Generator) -> dict:
    """2.5 / 97.5% quantiles of c2 under random block signs (sampled) and under random entry signs. Entry signs make
    C^2 a sum over independent entries i with mean 1 and variance 2 sum_i ((sum_u v_ui^2)^2 - sum_u v_ui^4) / (sum v^2)^2;
    its quantiles are those of the Gaussian with these two moments."""
    n, G = len(V), V @ V.T
    eps = torch.randint(0, 2, (SIGN_DRAWS, n), generator=gen, dtype=V.dtype) * 2 - 1
    blocks = ((eps @ G) * eps).sum(1) / G.trace()
    sq = V.pow(2)
    sd = (2 * (sq.sum(0).pow(2) - sq.pow(2).sum(0)).sum()).sqrt().item() / sq.sum().item()
    return {"sign": quantiles(blocks, n), "entry": [shared_fraction(1 + z * sd, n) for z in (-Z975, Z975)]}


def summarize(V: torch.Tensor, gen: torch.Generator) -> dict:
    n = len(V)
    c2 = c_squared(V @ V.T).item()
    return {"C": c2 ** 0.5, "c2": shared_fraction(c2, n), "null": nulls(V, gen)}


def rms(x: torch.Tensor) -> float:
    return x.pow(2).mean().sqrt().item()


def measure(arch, arm, opt, depth, tied, lr, seed, gen, vectors):
    """Train on one batch; a row of statistics after each k in STEPS. ``vectors`` collects (k, family) -> per seed
    (N, dim) float32 for the shuffled null."""
    model, optimizer = build(arch, arm, opt, depth, seed, tied)
    batch = make_batch(arch, BATCH[arch], 1000 + seed)
    us = units(model)
    step, rows, done = stepper(model, optimizer, lr), [], 0
    for k in STEPS:
        for _ in range(k - done):
            step(batch)
        done = k
        flat, change, init = decompose(model, batch, us)
        row = {"type": "run", "arch": arch, "arm": arm, "opt": opt, "L": depth, "tied": tied, "seed": seed, "k": k, "lr": lr, "N": len(us),
               "stream_change": rms(change), "sum_own": rms(flat["own"].sum(0)), "sum_prop": rms(flat["prop"].sum(0)),
               "r": (flat["own"].norm(dim=1) / init.norm(dim=1)).mean().item()}
        for f in FAMILIES:
            row[f] = summarize(flat[f], gen)
            vectors[(k, f)].append(flat[f].float())
        rows.append(row)
    return rows


def shuffled(vectors, n: int) -> dict:
    """c2 of blocks taken from different seeds: unit u from seed (u + r) mod 3, mean over r."""
    out = {}
    for (k, f), per_seed in vectors.items():
        vals = []
        for r in range(len(per_seed)):
            V = torch.stack([per_seed[(u + r) % len(per_seed)][u] for u in range(n)])
            vals.append(shared_fraction(c_squared((V @ V.T).double()).item(), n))
        out[f"{k}/{f}"] = float(np.mean(vals))
    return out


def decompose_path(lr_scale: float) -> Path:
    return OUT / ("decompose.jsonl" if lr_scale == 1 else f"decompose_lr{lr_scale:g}.jsonl")


def run_decompose(args):
    OUT.mkdir(parents=True, exist_ok=True)
    lrs = json.loads((OUT / "base_lr.json").read_text())
    path = decompose_path(args.lr_scale)
    done = {(r["arch"], r["arm"], r["opt"], r["L"], r["tied"]) for r in load(path) if r["type"] == "shuffled"}
    configs = [(a, arm, o, False) for a in args.archs for o in OPTIMIZERS for arm in ARMS] + \
              [(a, "A", "adam", True) for a in args.archs]
    for arch, arm, opt, tied in configs:
        for depth in DEPTHS:
            if (arch, arm, opt, depth, tied) in done:
                continue
            start, gen = time.time(), torch.Generator().manual_seed(depth)
            vectors, rows = defaultdict(list), []
            for seed in SEEDS:
                rows += measure(arch, arm, opt, depth, tied, lrs[f"{arch}/{opt}"] * args.lr_scale, seed, gen, vectors)
            rows.append({"type": "shuffled", "arch": arch, "arm": arm, "opt": opt, "L": depth, "tied": tied,
                         "N": rows[0]["N"], "c2": shuffled(vectors, rows[0]["N"])})
            with open(path, "a") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
            print(f"{arch} {arm} {opt} tied={tied} L={depth}: {time.time() - start:.0f}s", flush=True)


# ----- loss transfer ----------------------------------------------------------------------------------------------------
def final_loss(arch, arm, opt, depth, lr, seed) -> float:
    """Eval loss on a fixed held-out batch after TRANSFER_STEPS steps on fresh batches (inf if diverged)."""
    model, optimizer = build(arch, arm, opt, depth, seed)
    step = stepper(model, optimizer, lr)
    for t in range(TRANSFER_STEPS):
        step(make_batch(arch, BATCH[arch], 10_000 * (seed + 1) + t))
    with torch.no_grad():
        batch = make_batch(arch, EVAL_BATCH[arch], 777)
        loss = loss_fn(forward(model, batch)[0], batch.targets).item()
    return loss if np.isfinite(loss) else float("inf")


def run_lr(args):
    """The base lr of each (arch, optimizer): argmin over powers of 2 of the mean eval loss at L = 2 on the dev seeds."""
    OUT.mkdir(parents=True, exist_ok=True)
    out, table = {}, {}
    for arch in args.archs:
        for opt in OPTIMIZERS:
            grid = {k: float(np.mean([final_loss(arch, "A", opt, BASE_DEPTH, 2.0 ** k, s) for s in DEV_SEEDS]))
                    for k in range(-14, 5)}
            best = min(grid, key=grid.get)
            out[f"{arch}/{opt}"], table[f"{arch}/{opt}"] = 2.0 ** best, grid
            print(f"{arch} {opt}: log2 lr {best}  " + " ".join(f"{k}:{v:.3f}" for k, v in grid.items()), flush=True)
    (OUT / "base_lr.json").write_text(json.dumps(out))
    (OUT / "base_lr_grid.json").write_text(json.dumps(table))


def run_transfer(args):
    OUT.mkdir(parents=True, exist_ok=True)
    lrs = json.loads((OUT / "base_lr.json").read_text())
    path = OUT / "transfer.jsonl"
    done = {(r["arch"], r["opt"], r["L"], r["log2_lr"]) for r in load(path)}
    for arch in args.archs:
        for opt in OPTIMIZERS:
            center = int(np.log2(lrs[f"{arch}/{opt}"]))
            for depth in TRANSFER_DEPTHS:
                for k in range(center - 3, center + 3):
                    if (arch, opt, depth, k) in done:
                        continue
                    start = time.time()
                    losses = [final_loss(arch, "A", opt, depth, 2.0 ** k, s) for s in SEEDS]
                    with open(path, "a") as f:
                        f.write(json.dumps({"arch": arch, "opt": opt, "L": depth, "log2_lr": k, "losses": losses}) + "\n")
                    print(f"{arch} {opt} L={depth} log2 lr {k}: {np.mean(losses):.4f} ({time.time() - start:.0f}s)", flush=True)


# ----- report -----------------------------------------------------------------------------------------------------------
def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def slope(depths, values) -> float:
    return float(np.polyfit(np.log(depths), np.log(values), 1)[0])


class Report:
    def __init__(self):
        self.lines = []

    def __call__(self, text=""):
        self.lines.append(text)
        print(text)


def seed_slopes(runs, value, min_L: int = 2) -> list[float]:
    """Per seed, the log-log slope of ``value(row)`` against L >= ``min_L`` over ``runs``."""
    out = []
    for seed in SEEDS:
        rows = sorted((r for r in runs if r["seed"] == seed and r["L"] >= min_L), key=lambda r: r["L"])
        out.append(slope([r["L"] for r in rows], [value(r) for r in rows]))
    return out


def fmt(xs) -> str:
    return f"{np.mean(xs):+.2f} (sd {np.std(xs):.2f}, [{min(xs):+.2f}, {max(xs):+.2f}])"


def above(runs, family, null, min_n: int = 0) -> str:
    """Count of (seed, L >= 4, N >= ``min_n``) cases whose c2 exceeds the 97.5% quantile of the null."""
    rows = [r for r in runs if r["L"] >= 4 and r["N"] >= min_n]
    return f"{sum(r[family]['c2'] > r[family]['null'][null][1] for r in rows)}/{len(rows)}"


def verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def report_decompose(rows, say):
    runs = [r for r in rows if r["type"] == "run"]
    shuf = {(r["arch"], r["arm"], r["opt"], r["L"], r["tied"]): r["c2"] for r in rows if r["type"] == "shuffled"}
    keys = sorted({(r["arch"], r["opt"], r["arm"], r["tied"], r["k"]) for r in runs})
    group = {key: [r for r in runs if (r["arch"], r["opt"], r["arm"], r["tied"], r["k"]) == key] for key in keys}
    depths = lambda rs: sorted({r["L"] for r in rs})
    mean_at = lambda rs, L, f: float(np.mean([f(r) for r in rs if r["L"] == L]))

    def per_depth(rs, f, digits=3):
        return " ".join(f"L{L}:{mean_at(rs, L, f):.{digits}f}" for L in depths(rs))

    say("== per-depth values (seed means) ==")
    for key, rs in group.items():
        arch, opt, arm, tied, k = key
        say(f"-- {arch} {opt} arm {arm}{' TIED' if tied else ''} k={k}  (N units: {', '.join(str(mean_at(rs, L, lambda r: r['N'])) for L in depths(rs))}; "
            f"lr {rs[0]['lr']:g})")
        for f in FAMILIES:
            say(f"   c2_{f:6s} {per_depth(rs, lambda r: r[f]['c2'])}   N*c2 {per_depth(rs, lambda r: r['N'] * r[f]['c2'], 2)}")
            say(f"   C_{f:7s} {per_depth(rs, lambda r: r[f]['C'], 2)}   null q97.5 sign/entry c2 "
                f"{per_depth(rs, lambda r: r[f]['null']['sign'][1])} / {per_depth(rs, lambda r: r[f]['null']['entry'][1])}")
        for name, f in (("stream_change", lambda r: r["stream_change"]), ("sum_own", lambda r: r["sum_own"]),
                        ("sum_prop", lambda r: r["sum_prop"]), ("r", lambda r: r["r"])):
            say(f"   {name:13s} {per_depth(rs, f, 4)}")
        say("   shuffled c2 " + " ".join(f"L{L}:own {shuf[(arch, arm, opt, L, tied)][f'{k}/own']:.3f},prop "
                                        f"{shuf[(arch, arm, opt, L, tied)][f'{k}/prop']:.3f}" for L in depths(rs)))

    def table(title, families, tied=False, arms=("A", "B")):
        """Both verdicts: the literal sign-null one, and the entry-null one (the sign null contains the observed signs, so
        at small N it cannot be exceeded by strongly coherent data: P(observed or its flip) = 2^(1-N))."""
        say(f"\n== {title} ==")
        say("arch opt arm k family | slope log c2 | slope log C | above sign-null q97.5 (all N, N>=8) | above entry-null q97.5 | "
            "verdict sign / entry")
        ok_sign = ok_entry = True
        for (arch, opt, arm, t, k), rs in group.items():
            if t != tied or arm not in arms:
                continue
            for f in families:
                s_c2 = seed_slopes(rs, lambda r: max(r[f]["c2"], 1e-12))
                s_C = seed_slopes(rs, lambda r: r[f]["C"])
                a_sign, a_entry, a_big = above(rs, f, "sign"), above(rs, f, "entry"), above(rs, f, "sign", 8)
                full = lambda a: a.split("/")[0] == a.split("/")[1]
                shape = abs(np.mean(s_c2)) <= 0.25 and np.mean(s_C) >= 0.3
                ok_sign &= shape and full(a_sign)
                ok_entry &= shape and full(a_entry)
                say(f"{arch:11s} {opt:5s} {arm} k={k} {f:6s} | {fmt(s_c2)} | {fmt(s_C)} | {a_sign}, {a_big} | {a_entry} | "
                    f"{verdict(shape and full(a_sign))} / {verdict(shape and full(a_entry))}")
        return ok_sign, ok_entry

    p1 = table("P1: own coherent (untied)", ("own",))
    say(f"P1 overall: {verdict(p1[0])} (sign null, as registered), {verdict(p1[1])} (entry null)")
    p2 = table("P2: own_local coherent (untied)", ("local",))
    say(f"P2 overall: {verdict(p2[0])} (sign null), {verdict(p2[1])} (entry null)")

    say("\n== P3: prop incoherent (untied), slope of log C_prop <= 0.15 ==")
    p3 = p3_sign = True
    for (arch, opt, arm, t, k), rs in group.items():
        if t:
            continue
        s_C = seed_slopes(rs, lambda r: r["prop"]["C"])
        ok = np.mean(s_C) <= 0.15
        p3 &= ok
        p3_sign &= ok
        say(f"{arch:11s} {opt:5s} {arm} k={k} | slope log C_prop {fmt(s_C)} | above sign-null {above(rs, 'prop', 'sign')} "
            f"above entry-null {above(rs, 'prop', 'entry')} | {verdict(ok)}")
        for f in ("prop0", "cross"):
            say(f"      (diagnostic) {f}: slope log C {fmt(seed_slopes(rs, lambda r: r[f]['C']))} | above entry-null "
                f"{above(rs, f, 'entry')} | c2 {per_depth(rs, lambda r: r[f]['c2'])}")
    say("tied control (arm A, Adam): c2_prop Theta(1) (slope of log c2 over L >= 4 within +-0.25) and above the null at "
        "every L >= 4 (sign null as registered; entry null)")
    for (arch, opt, arm, t, k), rs in group.items():
        if not t:
            continue
        s_c2 = seed_slopes(rs, lambda r: max(r["prop"]["c2"], 1e-12), min_L=4)
        a_sign, a_entry = above(rs, "prop", "sign"), above(rs, "prop", "entry")
        full = lambda a: a.split("/")[0] == a.split("/")[1]
        flat = abs(np.mean(s_c2)) <= 0.25
        p3 &= flat and full(a_entry)
        p3_sign &= flat and full(a_sign)
        say(f"{arch:11s} {opt:5s} {arm} k={k} TIED | slope log c2_prop (L>=4) {fmt(s_c2)} | above sign-null {a_sign} "
            f"(N>=8: {above(rs, 'prop', 'sign', 8)}) above entry-null {a_entry} | c2_prop {per_depth(rs, lambda r: r['prop']['c2'])} | "
            f"{verdict(flat and full(a_sign))} / {verdict(flat and full(a_entry))}")
    say(f"P3 overall: {verdict(p3_sign)} (tied control against the sign null, as registered), {verdict(p3)} (entry null)")

    say("\n== P4: stream change / sum own / sum prop slopes (flat: [-0.15, 0.15]) ==")
    p4, tally = True, defaultdict(lambda: [0, 0])
    for (arch, opt, arm, t, k), rs in group.items():
        if t:
            continue
        sc, so, sp = (seed_slopes(rs, lambda r, n=n: r[n]) for n in ("stream_change", "sum_own", "sum_prop"))
        flat = lambda s: abs(np.mean(s)) <= 0.15
        parts = (flat(sc), flat(so), (-0.7 <= np.mean(sp) <= -0.3) if arm == "A" else flat(sp))
        for name, ok in zip(("stream change flat", "sum own flat", f"sum prop arm {arm}"), parts):
            tally[name][0] += ok
            tally[name][1] += 1
        p4 &= all(parts)
        say(f"{arch:11s} {opt:5s} {arm} k={k} | stream {fmt(sc)} | sum own {fmt(so)} | sum prop {fmt(sp)} | {verdict(all(parts))}")
    say(f"P4 overall: {verdict(p4)}; cases passing per claim: " + ", ".join(f"{n} {a}/{b}" for n, (a, b) in sorted(tally.items())))

    say("\n== P5: non-laziness r slope (A: [-0.15, 0.15]; B: [-0.65, -0.35]) ==")
    p5 = True
    for (arch, opt, arm, t, k), rs in group.items():
        if t:
            continue
        sr = seed_slopes(rs, lambda r: r["r"])
        ok = abs(np.mean(sr)) <= 0.15 if arm == "A" else -0.65 <= np.mean(sr) <= -0.35
        p5 &= ok
        say(f"{arch:11s} {opt:5s} {arm} k={k} | slope r {fmt(sr)} | r {per_depth(rs, lambda r: r['r'], 4)} | {verdict(ok)}")
    say(f"P5 overall: {verdict(p5)}")

    say("\n== effect size at L = 32 (untied; median [min, max] over arch, opt, arm, k, seed): C and N*c2 ==")
    for f in FAMILIES:
        cases = [r for (a, o, arm, t, k), rs in group.items() if not t for r in rs if r["L"] == 32]
        C, nc2 = (np.array([g(r) for r in cases]) for g in (lambda r: r[f]["C"], lambda r: r["N"] * r[f]["c2"]))
        say(f"{f:7s}: C {np.median(C):.2f} [{C.min():.2f}, {C.max():.2f}]   N*c2 {np.median(nc2):.2f} [{nc2.min():.2f}, {nc2.max():.2f}]")
    say("\n== detector check at the same operating point (untied, L >= 4, c2 above the 97.5% quantile of each null) ==")
    say("family: sign-null / entry-null counts over all (arch, opt, arm, k, seed, L) cases")
    for f in FAMILIES:
        cases = [r for (a, o, arm, t, k), rs in group.items() if not t for r in rs if r["L"] >= 4]
        say(f"{f:7s}: {sum(r[f]['c2'] > r[f]['null']['sign'][1] for r in cases)}/{len(cases)}  "
            f"{sum(r[f]['c2'] > r[f]['null']['entry'][1] for r in cases)}/{len(cases)}")


def report_transfer(rows, say):
    say("\n== P6: loss transfer, arm A (eval loss after 50 steps, mean over 3 seeds [min, max]) ==")
    p6 = True
    for arch in sorted({r["arch"] for r in rows}):
        for opt in OPTIMIZERS:
            rs = [r for r in rows if r["arch"] == arch and r["opt"] == opt]
            if not rs:
                continue
            lrs = sorted({r["log2_lr"] for r in rs})
            argmins = {}
            say(f"-- {arch} {opt}: log2 lr {lrs}")
            for L in TRANSFER_DEPTHS:
                cell = {r["log2_lr"]: r["losses"] for r in rs if r["L"] == L}
                mean = {k: float(np.mean(v)) for k, v in cell.items()}
                argmins[L] = min(mean, key=mean.get)
                say(f"   L={L:2d} " + " ".join(f"{k}:{mean[k]:.4f}[{min(cell[k]):.3f},{max(cell[k]):.3f}]" for k in lrs)
                    + f"  argmin {argmins[L]}")
            spread = max(argmins.values()) - min(argmins.values())
            edge = [L for L, k in argmins.items() if k in (lrs[0], lrs[-1])]
            ok = spread <= 1
            p6 &= ok
            say(f"   argmin log2 lr over L: {argmins}; spread {spread} grid steps"
                f"{'; argmin on the grid edge at L=' + str(edge) if edge else ''} | {verdict(ok)}")
    say(f"P6 overall: {verdict(p6)}")


def run_report(args):
    say = Report()
    say("base lr:  " + json.dumps(json.loads((OUT / "base_lr.json").read_text())))
    report_decompose(load(decompose_path(args.lr_scale)), say)
    if args.lr_scale == 1:
        report_transfer(load(OUT / "transfer.jsonl"), say)
    (OUT / ("report.txt" if args.lr_scale == 1 else f"report_lr{args.lr_scale:g}.txt")).write_text("\n".join(say.lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("lr", "decompose", "transfer", "report"))
    ap.add_argument("--archs", nargs="+", default=["mlp", "transformer"])
    ap.add_argument("--lr-scale", type=float, default=1.0, help="decompose / report: multiply the base lr (sensitivity run)")
    args = ap.parse_args()
    {"lr": run_lr, "decompose": run_decompose, "transfer": run_transfer, "report": run_report}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
