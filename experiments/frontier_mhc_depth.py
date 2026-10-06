"""Coordinate check of the mHC mixing along depth on the DeepSeek-V4 replicas (validation).

The engine moves L^-1 into the branch out-projections and L^-1/2 into the Sinkhorn mixing's gate alpha_res and its static
bias (init and lr), because the mixing's change acts only on the streams' deviation from their mean over streams, which
is summed over depth (claim `hyper_stream_deviation`: the deviation of the streams, started as copies, is the blocks'
writes summed incoherently, L^1/2 times the write). DeepSeek uses one alpha = 0.01 and one lr at every depth, so the
engine predicts that, under the published parameterization, the mixing updates' effect on the stream grows like L^1/2
per block and step, and under the engine's rules it does not (the per-block change then goes like L^-1, the engine's
`hyper_residual` per-block share: its branch out-projection lr is L^-1).

Arms (both with the published optimizer assignment `geometry.MOONLIGHT` through `EngineOptimizer`, built as
`experiments.frontier_transfer.build` does, with the depth and expert counts given here):
* ``engine``: the engine's inits and per-parameter lr / eps (`Traced.init_`, `Traced.param_groups`), base lr ``--lr``;
* ``published``: the replica's own PyTorch init (alpha = 0.01 everywhere) and one lr / eps for every parameter at
  every depth.

Constant lr, no warmup. On one fixed probe batch, after each of ``--steps`` optimizer steps, for every sublayer l (one
mHC sublayer: X' = B X + C (x) F, with the sublayers of a block averaged into the block):
* mixing: RMS(B_0 - 1/n), RMS(dB) with dB = B_t - B_0, and RMS(dB applied to the sublayer's input streams at init X_0):
  the stream change the mixing causes alone. ``mixdev`` is the same applied to X_0 - mean over streams (asserted
  equal by the claim's part 1; ``mixdevt`` is the own dB applied to the deviation at step t, which is larger than at init:
  at init the streams' writes are nearly equal, C = 2 sigmoid(~0) = 1 in every stream). The streams' deviation from their mean over streams, RMS(X - mean) at init (``dev0``) and
  at step t (``devt``): the quantity the engine says grows with depth;
* the sublayer's output stream X' change (``d_out``) and its branch part C (x) F's (``d_br``), RMS change against init;
* the gates alpha_{res,pre,post} at init (``a_*0``) and their absolute change (``d_a_*``), and the RMS change of the
  static bias base_res.
Each change is measured twice: ``_tot`` in the full network forward (includes what propagates from the earlier
sublayers' changes), ``_own`` with step-t weights of this sublayer only, run on its input at init (the change caused by
this sublayer's own parameter updates, the quantity the engine's per-layer delta rules describe).
``mix_over_br`` = RMS(dB_own X_0) / RMS(d_br_own): how large the mixing's own stream change is next to the branch's.

For every (arm, step, quantity) the table gives the mean over blocks, the first block and the last block, and the
log-log slope of each against the depth L, mean +- sd over seeds, with the engine's prediction.

    python -m experiments.frontier_mhc_depth --depths 2,4,8,16,32 --out results/mhc_depth.jsonl
    python -m experiments.frontier_mhc_depth --summary-only --out results/mhc_depth.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.frontier_check import DEVICE, text
from experiments.frontier_transfer import build, engine
from experiments.models.deepseek import Sublayer
from tensor_engine.claims.streammix import ATTAINS_ENTRIES, HYPER_STREAM_DEVIATION

ARMS = ("engine", "published")

def rendered_predictions(rules):
    """Predictions composed from the traced replica's rendered depth exponents."""
    exponent = lambda mono: float(mono.get("depth"))
    alpha_rule = next(rule for name, rule in rules.items() if name.endswith("hc.alpha_res"))
    alpha = exponent(alpha_rule.lr)
    base_res = exponent(next(rule.lr for name, rule in rules.items() if name.endswith("hc.base_res")))
    depth_sum = float(HYPER_STREAM_DEVIATION.coef(1, "depth"))
    sinkhorn = ATTAINS_ENTRIES[("sinkhorn", "delta", "sinkhorn_step_derivative", 0, "dx0")].split(":")[0]
    mixing_attainment = ATTAINS_ENTRIES[("hyper_residual", "delta", "mul_delta", 0, "dx1+factor+gain+gain+x2+x3")].split(":")[0]
    branch = exponent(next(rule.lr for name, rule in rules.items() if name.endswith("body.out.wo_b.weight")))
    deviation = branch + depth_sum
    mixing = alpha + deviation
    return {
        "dev0": (deviation, depth_sum, mixing_attainment), "devt": (deviation, depth_sum, mixing_attainment),
        "dB_own": (alpha, 0.0, sinkhorn), "dB_tot": (alpha, 0.0, sinkhorn),
        "mixX_own": (mixing, depth_sum, mixing_attainment), "mixX_tot": (mixing, depth_sum, mixing_attainment),
        "mixdev_own": (mixing, depth_sum, mixing_attainment), "mixdevt_own": (mixing, depth_sum, mixing_attainment),
        "d_br_own": (branch, 0.0, "exact"), "mix_over_br": (mixing - branch, depth_sum, mixing_attainment),
        "a_res0": (exponent(alpha_rule.init_std), 0.0, "exact"), "d_a_res": (alpha, 0.0, "exact"),
        "d_base_res": (base_res, 0.0, "exact"),
    }

QUANTITIES = ("x_rms0", "dev0", "devt", "B0dev", "dB_tot", "dB_own", "mixX_tot", "mixX_own", "mixdev_own",
              "mixdevt_own", "out_rms0", "d_out_tot", "d_out_own", "br_rms0", "d_br_tot", "d_br_own", "mix_over_br",
              "a_res0", "a_pre0", "a_post0", "d_a_res", "d_a_pre", "d_a_post", "d_base_res")
AGGREGATES = ("mean", "first", "last")


def rms(t: torch.Tensor) -> float:
    return t.double().pow(2).mean().sqrt().item()


def stream_apply(M: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """sum_j M[..., j, k] X[..., j, :]: the mixing applied to the streams, indexed [source, target] as hyper_residual."""
    # the primitive's own elementwise form (`hyper_update`), not a cuBLAS einsum, so the check compares like with like
    return (M.unsqueeze(-1) * X.unsqueeze(-2)).sum(-3)


def deviation(X: torch.Tensor) -> torch.Tensor:
    """The streams' deviation from their mean over the stream axis (axis -2)."""
    return X - X.mean(dim=-2, keepdim=True)


def branch_part(post: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
    """C (x) F: the write vector (..., n) times the branch (..., d) -> (..., n, d)."""
    return post[..., :, None] * branch[..., None, :]


class Recorder:
    """Forward hooks on every mHC sublayer, its HyperConnection and its body: per sublayer the input args, the mixing /
    write / read coefficients, the branch output and the sublayer output of the latest forward."""

    def __init__(self, net: nn.Module):
        self.subs = [(name, m) for name, m in net.named_modules() if isinstance(m, Sublayer)]
        self.cur: list[dict] = [{} for _ in self.subs]
        self.handles = []
        for i, (_, sub) in enumerate(self.subs):
            self.handles += [
                sub.register_forward_hook(lambda m, inp, out, i=i: self.cur[i].update(inp=inp, out=out.detach())),
                sub.hc.register_forward_hook(
                    lambda m, inp, out, i=i: self.cur[i].update(pre=out[0].detach(), post=out[1].detach(),
                                                                comb=out[2].detach())),
                sub.body.register_forward_hook(lambda m, inp, out, i=i: self.cur[i].update(branch=out.detach())),
            ]
        self.blocks = [name.rsplit(".", 1)[0] for name, _ in self.subs]

    def fresh(self) -> list[dict]:
        self.cur = [{} for _ in self.subs]
        return self.cur

    def full(self, net, probe) -> list[dict]:
        """One no-grad forward of the whole network."""
        cur = self.fresh()
        with torch.no_grad():
            net(probe)
        return cur

    def own(self, inputs: list[dict]) -> list[dict]:
        """Every sublayer with its current weights run on its input at init (``inputs``: a `full` record at init)."""
        cur = self.fresh()
        with torch.no_grad():
            for i, (_, sub) in enumerate(self.subs):
                sub(*inputs[i]["inp"])
        return cur

    def remove(self):
        for h in self.handles:
            h.remove()


def check_decomposition(rec: list[dict]) -> None:
    """The sublayer's output is B X + C (x) F, with the hooks' tensors (guards the index conventions used below)."""
    for r in rec:
        X = r["inp"][0]
        err = (r["out"] - stream_apply(r["comb"], X) - branch_part(r["post"], r["branch"])).abs().max().item()
        scale = r["out"].abs().max().item()
        # an index-convention error is of the output's size; GPU kernels leave ~1e-3 relative (seen: 1.3e-3 at max 4.2)
        assert err < 1e-2 * max(1.0, scale), f"decomposition B X + C (x) F off by {err} (output max {scale})"
        if err > 1e-4 * max(1.0, scale):
            print(f"note: decomposition residual {err:.2e} at output max {scale:.2f} (kernel rounding)", flush=True)


def sublayer_metrics(init: dict, tot: dict, own: dict, sub0: dict, sub: Sublayer) -> dict:
    X0 = init["inp"][0]
    n = X0.shape[-2]
    dB_tot, dB_own = tot["comb"] - init["comb"], own["comb"] - init["comb"]
    br0 = branch_part(init["post"], init["branch"])
    m = {
        "x_rms0": rms(X0), "dev0": rms(deviation(X0)), "devt": rms(deviation(tot["inp"][0])),
        "B0dev": rms(init["comb"] - 1.0 / n),
        "dB_tot": rms(dB_tot), "dB_own": rms(dB_own),
        "mixX_tot": rms(stream_apply(dB_tot, X0)), "mixX_own": rms(stream_apply(dB_own, X0)),
        "mixdev_own": rms(stream_apply(dB_own, deviation(X0))),
        "mixdevt_own": rms(stream_apply(dB_own, deviation(tot["inp"][0]))),
        "out_rms0": rms(init["out"]), "d_out_tot": rms(tot["out"] - init["out"]),
        "d_out_own": rms(own["out"] - init["out"]),
        "br_rms0": rms(br0), "d_br_tot": rms(branch_part(tot["post"], tot["branch"]) - br0),
        "d_br_own": rms(branch_part(own["post"], own["branch"]) - br0),
    }
    hc = sub.hc
    for g in ("res", "pre", "post"):
        a0 = sub0[f"alpha_{g}"]
        m[f"a_{g}0"] = abs(a0)
        m[f"d_a_{g}"] = abs(getattr(hc, f"alpha_{g}").item() - a0)
    m["d_base_res"] = rms(hc.base_res.detach().cpu() - sub0["base_res"])
    m["mix_over_br"] = m["mixX_own"] / max(m["d_br_own"], 1e-30)
    return m


def block_table(rec_blocks: list[str], per_sub: list[dict]) -> dict:
    """Average the sublayers of a block; {quantity: {per_block, mean, first, last}}."""
    order = list(dict.fromkeys(rec_blocks))
    out = {}
    for q in QUANTITIES:
        vals = [float(np.mean([m[q] for m, b in zip(per_sub, rec_blocks) if b == blk])) for blk in order]
        out[q] = {"per_block": vals, "mean": float(np.mean(vals)), "first": vals[0], "last": vals[-1]}
    return out


def build_at(model: str, arm: str, sizes: dict, seed: int, lr: float, traced, rules, base_res_diag=0.0):
    """Use the transfer experiment's shipped build path, then apply the diagnostic-only base-res hook."""
    net, opt, _ = build(model, arm, sizes, seed, lr, traced, rules)
    if base_res_diag:
        with torch.no_grad():
            for module in net.modules():
                if hasattr(module, "base_res"):
                    module.base_res.copy_(base_res_diag * torch.eye(module.base_res.shape[-1],
                                                                      device=module.base_res.device))
    return net, opt


def hyper_info(net, opt) -> dict:
    """Init values and the optimizer's lr / eps of the first block's mixing parameters (what the arm really set)."""
    sub = next(m for m in net.modules() if isinstance(m, Sublayer))
    where = {id(p): (g["lr"], g.get("eps")) for g in opt.param_groups for p in g["params"]}
    info = {}
    for name in ("alpha_pre", "alpha_post", "alpha_res", "base_res"):
        p = getattr(sub.hc, name)
        lr, eps = where.get(id(p), (None, None))
        info[name] = {"init": p.detach().flatten()[0].item(), "lr": lr, "eps": eps}
    lr, eps = where.get(id(sub.hc.fn.weight), (None, None))
    info["fn"] = {"lr": lr, "eps": eps}
    return info


def run_one(model, arm, sizes, seed, lr, steps, batch, data, traced, rules, done: set, emit, base_res_diag=0.0):
    t0 = time.time()
    net, opt = build_at(model, arm, sizes, seed, lr, traced, rules, base_res_diag)
    info = hyper_info(net, opt)
    (probe,), _ = data.batch(torch.Generator().manual_seed(7), batch)
    probe = probe.to(DEVICE)
    rec = Recorder(net)
    init = rec.full(net, probe)
    check_decomposition(init)
    sub0 = [{**{f"alpha_{g}": getattr(s.hc, f"alpha_{g}").item() for g in ("res", "pre", "post")},
             "base_res": s.hc.base_res.detach().cpu().clone()} for _, s in rec.subs]
    gen = torch.Generator().manual_seed(seed)
    wanted = set(steps)
    loss = float("nan")
    for t in range(1, max(steps) + 1):
        (x,), y = data.batch(gen, batch)
        loss = F.cross_entropy(net(x.to(DEVICE)).flatten(0, 1), y.to(DEVICE).flatten())
        if not torch.isfinite(loss):
            for s in sorted(wanted):
                if s >= t and (arm, sizes["depth"], seed, s) not in done:
                    emit({"step": s, "loss": float("nan"), "diverged": True, "hyper": info})
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        if t in wanted:
            tot = rec.full(net, probe)
            own = rec.own(init)
            per_sub = [sublayer_metrics(init[i], tot[i], own[i], sub0[i], rec.subs[i][1]) for i in range(len(init))]
            if (arm, sizes["depth"], seed, t) not in done:
                emit({"step": t, "loss": loss.item(), "diverged": False, "hyper": info,
                      "q": block_table(rec.blocks, per_sub)})
    rec.remove()
    return time.time() - t0


def key_of(r: dict) -> tuple:
    return (r["arm"], r["depth"], r["seed"], r["step"])


def context(args) -> dict:
    ctx = {"model": args.model, "lr": args.lr, "width": args.width, "experts": args.experts, "batch": args.batch}
    if args.base_res_diag:
        ctx["base_res_diag"] = args.base_res_diag
    return ctx


def load(path: str, ctx: dict) -> list[dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if all(r.get(k) == v for k, v in ctx.items()):
                    rows.append(r)
    return rows


def slopes(rows: list[dict], arm: str, step: int, q: str, agg: str, depths: list[int]) -> tuple[float, float, int] | None:
    """Log-log slope of ``agg`` of quantity ``q`` against L, mean +- sd over the seeds that have every depth."""
    by_seed: dict[int, dict[int, float]] = {}
    for r in rows:
        if r["arm"] == arm and r["step"] == step and not r.get("diverged") and r["depth"] in depths:
            by_seed.setdefault(r["seed"], {})[r["depth"]] = r["q"][q][agg]
    fits = []
    for per in by_seed.values():
        ds = sorted(d for d in per if per[d] > 0 and np.isfinite(per[d]))
        if len(ds) >= 2 and len(ds) == len([d for d in depths if d in per]):
            fits.append(np.polyfit(np.log(ds), np.log([per[d] for d in ds]), 1)[0])
    if not fits:
        return None
    return float(np.mean(fits)), float(np.std(fits)), len(fits)


def summarize(rows: list[dict], depths: list[int], steps: list[int], predicted) -> None:
    print("\nlog-log slope vs depth L (mean +- sd over seeds); engine prediction in brackets (engine / published)")
    for arm in ARMS:
        ai = ARMS.index(arm)
        for step in steps:
            sel = [r for r in rows if r["arm"] == arm and r["step"] == step and not r.get("diverged")]
            if not sel:
                continue
            print(f"\n== arm {arm}, after step {step} (depths {sorted({r['depth'] for r in sel})}, "
                  f"seeds {len({r['seed'] for r in sel})}) ==")
            print(f"{'quantity':12s}" + "".join(f"{a:>17s}" for a in AGGREGATES) + "   predicted")
            for q in QUANTITIES:
                cells = []
                measured = [slopes(rows, arm, step, q, agg, depths) for agg in AGGREGATES]
                for s in measured:
                    cells.append((f"{s[0]:+7.2f}" if s[2] == 1 else f"{s[0]:+7.2f}+-{s[1]:4.2f}") if s else "      n/a     ")
                p = predicted.get(q)
                pred = "" if p is None else f"   [{p[ai]:+.1f}] {p[2]}"
                if p and p[2] == "upper_only" and any(value and value[0] < p[ai] - 0.15 for value in measured):
                    pred += " bound not attained"
                if p and p[2] == "upper_only" and any(value and value[0] > p[ai] + 0.15 for value in measured):
                    pred += " bound exceeded"
                print(f"{q:12s}" + "".join(f"{c:>17s}" for c in cells) + pred)
    print("\nvalues (mean over blocks / last block) per depth, seed-averaged")
    for arm in ARMS:
        for step in steps:
            for q in ("dev0", "dB_own", "mixX_own", "d_br_own", "mix_over_br", "d_out_own"):
                parts = []
                for d in depths:
                    sel = [r["q"][q] for r in rows if r["arm"] == arm and r["step"] == step and r["depth"] == d
                           and not r.get("diverged")]
                    if sel:
                        parts.append(f"L={d}: {np.mean([s['mean'] for s in sel]):.3g}/{np.mean([s['last'] for s in sel]):.3g}")
                if parts:
                    print(f"{arm:9s} step {step:2d} {q:12s} " + "  ".join(parts))
    print("\nalpha / lr the arms set (first block, first seed, depth by depth)")
    for arm in ARMS:
        for d in depths:
            sel = [r for r in rows if r["arm"] == arm and r["depth"] == d and r.get("hyper")]
            if sel:
                h = sel[0]["hyper"]
                print(f"{arm:9s} L={d:2d} alpha_res init {h['alpha_res']['init']:.5f} lr {h['alpha_res']['lr']:.5f}; "
                      f"base_res lr {h['base_res']['lr']:.5f}; alpha_pre init {h['alpha_pre']['init']:.5f} "
                      f"lr {h['alpha_pre']['lr']:.5f}; fn lr {h['fn']['lr']:.5f}")


def main():
    # changes of order 1e-5 are measured as differences of forwards: full float32 matmuls, not TF32 (which an imported
    # experiment module may switch on globally; TF32's ~1e-3 relative rounding would swamp them)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek_v4", choices=("deepseek_v4", "deepseek_v41"))
    ap.add_argument("--arms", default="engine,published")
    ap.add_argument("--depths", default="2,4,8,16,32")
    ap.add_argument("--steps", default="1,2,3,5,10")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2.0 ** -6)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--base-res-diag", type=float, default=0.0,
                    help="static Sinkhorn bias c I (identity-like mixing) instead of 0 (uniform mixing at init)")
    args = ap.parse_args()
    depths = [int(v) for v in args.depths.split(",")]
    steps = [int(v) for v in args.steps.split(",")]
    arms = args.arms.split(",")
    ctx = context(args)
    if not args.summary_only:
        from experiments.models.frontier import REPLICAS
        data = text(REPLICAS[args.model].seq)
        traced, rules = engine(args.model)
        done = {key_of(r) for r in load(args.out, ctx)}
        for seed in range(args.seeds):
            for depth in depths:
                for arm in arms:
                    todo = [s for s in steps if (arm, depth, seed, s) not in done]
                    if not todo:
                        continue
                    sizes = {"width": args.width, "depth": depth, "experts": args.experts}

                    def emit(r, arm=arm, depth=depth, seed=seed):
                        r = {**ctx, "arm": arm, "depth": depth, "seed": seed, **r}
                        with open(args.out, "a", encoding="utf-8") as f:
                            f.write(json.dumps(r) + "\n")
                        done.add(key_of(r))

                    secs = run_one(args.model, arm, sizes, seed, args.lr, steps, args.batch, data, traced, rules,
                                   done, emit, args.base_res_diag)
                    print(f"{args.model} {arm} L={depth} seed {seed}: {secs:.1f}s "
                          f"({secs / max(steps):.2f}s/step incl. probes)", flush=True)
    if args.summary_only:
        _, rules = engine(args.model)
    summarize(load(args.out, ctx), depths, steps, rendered_predictions(rules))


if __name__ == "__main__":
    main()
