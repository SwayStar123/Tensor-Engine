"""F200-V30: HyperP lr drift vs the sphere step's rank deficit (CPU, tiny ViT on 16x16 images).

probe: stable rank of the hidden (both-fans-grow, MuonH sphere) matrix steps per width at the reference lr.
sweep: lr per width, 3 seeds; drift = slope of the fitted optimum (log2 lr) against log2 width.
Prediction (frozen before the sweep): a relative-Frobenius sphere step of stable rank r has operator norm
||D||_F / sqrt(r); the rules assume r ~ min fan (full rank), so if r ~ n^g the per-lr output change grows as
n^((1-g)/2) and the optimum drifts by (g - 1) / 2 octaves per width doubling.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments import xarch_common as xc
from experiments.models.vit import ViT
from experiments.xarch_transfer import fit_optimum
from tensor_engine.objectives import CROSS_ENTROPY

IMG = 16
for name in ("vit16", "ctrl16"):
    xc.TASKS[name] = xc.Task(name, lambda w, d: ViT(w, n_layer=d, head_dim=32, image=IMG, patch=4), (64, 128),
                             lambda m: (torch.randn(2, 3, IMG, IMG),), {"x": "BCHW"}, {"blocks": "depth"}, "cifar",
                             CROSS_ENTROPY, batch_size=64)
torch.set_num_threads(1)


class Cifar16:
    """CIFAR-10 average-pooled to 16x16 (no augmentation); val / test limited to 2000."""

    def __init__(self, root):
        data = xc.Images(root)
        pool = lambda x: F.avg_pool2d(xc.Images.normalise(x), 2)   # noqa: E731
        self.splits = {k: (pool(x[:45000 if k == "train" else 2000]), y[:45000 if k == "train" else 2000])
                       for k, (x, y) in data.splits.items()}

    def batch(self, gen, n):
        x, y = self.splits["train"]
        idx = torch.randint(0, len(x), (n,), generator=gen)
        return (x[idx],), y[idx]

    def eval_batches(self, split, size=1000):
        x, y = self.splits[split]
        for i in range(0, len(x), size):
            yield (x[i:i + size],), y[i:i + size]


class Teacher(Cifar16):
    """Control: i.i.d. Gaussian 16x16 images labelled by a fixed random linear teacher over all pixels (10 classes),
    fresh samples every batch: an isotropic input law with no low-dimensional image structure."""

    def __init__(self, seed=12345):
        g = torch.Generator().manual_seed(seed)
        self.w = torch.randn(3 * IMG * IMG, 10, generator=g) / math.sqrt(3 * IMG * IMG)
        self.splits = {k: self._draw(torch.Generator().manual_seed(seed + i), 2000) for i, k in enumerate(("val", "test"), 1)}

    def _draw(self, gen, n):
        x = torch.randn(n, 3, IMG, IMG, generator=gen)
        return x, (x.reshape(n, -1) @ self.w).argmax(-1)

    def batch(self, gen, n):
        x, y = self._draw(gen, n)
        return (x,), y


def hidden(model, width):
    return {n: p for n, p in model.named_parameters()
            if n.startswith("blocks") and p.dim() == 2 and p.shape[0] % width == 0 and p.shape[1] % width == 0}


class RankProbe:
    def __init__(self, log_steps):
        self.log_steps, self.rows, self.before = set(log_steps), [], {}

    @torch.no_grad()
    def __call__(self, phase, step, arm, inputs):
        if step not in self.log_steps or phase == "start":
            return
        mats = hidden(arm.model, arm.model.ln_f.normalized_shape[0])
        if phase == "before_step":
            self.before = {n: p.detach().clone() for n, p in mats.items()}
            return
        for n, p in mats.items():
            s = torch.linalg.svdvals((p - self.before[n]).double())
            self.rows.append(dict(step=step, param=n, r_eff=float(s.square().sum() / s[0].square()),
                                  min_fan=min(p.shape)))


def data_for(task, root):
    return Cifar16(root) if task == "vit16" else Teacher()


def probe(args):
    data = data_for(args.task, args.data)
    log_steps = [s for s in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512) if s <= args.steps] + [args.steps]
    out = []
    for width in args.widths:
        for seed in range(args.seeds):
            p = RankProbe(log_steps)
            rec = xc.run(args.task, args.method, width, args.depth, seed, args.steps, 2.0 ** args.lr, (args.widths[0], args.depth),
                         data=data, step_callback=p)
            r = [row["r_eff"] for row in p.rows if row["step"] >= args.steps // 8]
            out.append(dict(width=width, seed=seed, median_r_eff=float(np.median(r)), val_loss=rec["val_loss"],
                            rows=p.rows))
            print(width, seed, out[-1]["median_r_eff"], rec["val_loss"], flush=True)
    Path(args.out).write_text(json.dumps(out))


def sweep(args):
    """The reference lr (rank-probed, the prediction's input) runs first at every width, then the rest of the grid."""
    data = data_for(args.task, args.data)
    path = Path(args.out)
    done = {(r["width"], r["seed"], r["lr"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    log_steps = [s for s in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512) if s <= args.steps] + [args.steps]
    order = [args.lr] + [lr for lr in args.lrs if lr != args.lr]
    for lr in order:
        for width in args.widths:
            for seed in args.seed_list:
                if (width, seed, 2.0 ** lr) in done:
                    continue
                p = RankProbe(log_steps) if lr == args.lr else None
                rec = xc.run(args.task, args.method, width, args.depth, seed, args.steps, 2.0 ** lr, (args.widths[0], args.depth),
                             data=data, batch_size=args.batch, step_callback=p)
                if p is not None:
                    rec["median_r_eff"] = float(np.median([row["r_eff"] for row in p.rows if row["step"] >= args.steps // 8]))
                    rec["rank_rows"] = p.rows
                with path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(width, lr, seed, rec["val_loss"], round(rec["seconds"], 1), flush=True)


def report(args):
    """Drift from the sweeps, against the frozen prediction from the probes."""
    out = {}
    for task, method, sweep_file in (a.split(":") for a in args.pairs):
        recs = [json.loads(line) for line in Path(sweep_file).read_text().splitlines()]
        widths = sorted({r["width"] for r in recs})
        seeds = sorted({r["seed"] for r in recs})
        fits = {}
        for w in widths:
            per = {}
            for r in recs:
                if r["width"] == w:
                    per.setdefault(math.log2(r["lr"]), []).append(r["val_loss"])
            xs = sorted(per)
            mean = [float(np.mean(per[x])) if np.all(np.isfinite(per[x])) else float("inf") for x in xs]
            seed_fits = []
            for s in seeds:
                ys = [next((r["val_loss"] for r in recs if r["width"] == w and r["seed"] == s and math.log2(r["lr"]) == x),
                           float("inf")) for x in xs]
                seed_fits.append(fit_optimum(xs, ys))
            fits[w] = dict(grid_best=xs[int(np.argmin(mean))], mean_fit=fit_optimum(xs, mean), seed_fits=seed_fits,
                           mean_val=dict(zip(map(str, xs), mean)))
        lw = np.log2(widths)
        mean_fits = [fits[w]["mean_fit"] for w in widths]
        drift = float(np.polyfit(lw, mean_fits, 1)[0]) if None not in mean_fits else None
        seed_drifts = [float(np.polyfit(lw, [fits[w]["seed_fits"][i] for w in widths], 1)[0]) for i in range(len(seeds))
                       if None not in [fits[w]["seed_fits"][i] for w in widths]]
        pr = [r for r in recs if "median_r_eff" in r]
        pw = sorted({r["width"] for r in pr})
        med = [float(np.median([r["median_r_eff"] for r in pr if r["width"] == w])) for w in pw]
        gamma = float(np.polyfit(np.log2(pw), np.log2(med), 1)[0])
        out[f"{task}/{method}"] = dict(fits=fits, drift=drift, seed_drifts=seed_drifts,
                                       r_eff=dict(zip(map(str, pw), med)), gamma=gamma,
                                       predicted=(gamma - 1) / 2 if method == "hyperp" else 0.0)
    print(json.dumps(out, indent=1))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=("probe", "sweep", "report"))
    a.add_argument("--task", default="vit16")
    a.add_argument("--method", default="hyperp")
    a.add_argument("--widths", type=lambda s: [int(x) for x in s.split(",")], default=[64, 128, 256, 512])
    a.add_argument("--depth", type=int, default=2)
    a.add_argument("--steps", type=int, default=150)
    a.add_argument("--seeds", type=int, default=3)
    a.add_argument("--seed-list", type=lambda s: [int(x) for x in s.split(",")], default=[0, 1, 2])
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--lr", type=float, default=-5.0)
    a.add_argument("--lrs", type=lambda s: [float(x) for x in s.split(",")], default=[-7, -6, -5, -4, -3])
    a.add_argument("--data", default=str(Path(xc.data_root())))
    a.add_argument("--out")
    a.add_argument("--pairs", nargs="*", default=[])
    args = a.parse_args()
    {"probe": probe, "sweep": sweep, "report": report}[args.mode](args)


if __name__ == "__main__":
    main()
