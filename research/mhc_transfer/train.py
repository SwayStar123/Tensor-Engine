"""One run of the mHC transfer study (PREREGISTRATION.md); appends a JSON line to OUT.

    python research/mhc_transfer/train.py OUT ARM WIDTH DEPTH LOG2_LR SEED --steps N
        [--branch K] [--branch-delta D] [--gate K] [--gate-delta D]

ARM engine | analogy | mup. Every arm starts from the engine's init, groups and coefficients at (WIDTH, DEPTH) and
rescales init, lr and eps by (DEPTH / 4)^(e_arm - e_engine) per parameter (depth exponents only: along width every arm
is the engine's, which coincides with muP by role on lr and init, PREREGISTRATION.md). Over that, the branch outputs'
(wo, w2) init and lr are multiplied by 2^(K + D log2(DEPTH / 4)) (--branch), and the block gates' (alpha_*, base_*) lr
by the same form (--gate). Probes on a fixed batch at fixed fractions of training: gate and Sinkhorn statistics per
sublayer, stream disagreement, the branch outputs' pairwise correlation and the coherence of their changes.
"""
import argparse
import json
import math
import re
import sys
import time
from fractions import Fraction
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE.parent / "attnres_depth"), str(HERE)]

from experiments.models.deepseek import HyperConnection, Sublayer  # noqa: E402
from experiments.xarch_common import python_source  # noqa: E402
from mhc_models import Net  # noqa: E402
from run import BATCH, BETAS, EPS, SEQ, evaluate, schedule, second_moment  # noqa: E402
from tensor_engine import ADAM, EngineOptimizer, MultiplierFree, derive_for, parameterize, trace  # noqa: E402

L0, W0 = 4, 64
FIELDS = ("init_std", "lr", "eps")
BRANCH_OUTPUTS = ("body.wo.weight", "body.w2.weight")
GATES = ("hc.alpha_pre", "hc.alpha_post", "hc.alpha_res", "hc.base_pre", "hc.base_post", "hc.base_res")
CHECKPOINTS = (0.0, 0.1, 0.25, 0.5, 1.0)
PROBE = 8


def engine():
    torch.manual_seed(0)
    traced = trace(lambda width, depth: Net(width, depth), lambda m: (torch.randint(0, 256, (2, SEQ)),), None,
                   {"idx": "BT"}, axes={"width": (W0, 2 * W0), "depth": (1, 2)})
    derivation = derive_for(traced.graph, ADAM)
    assert not derivation.unresolved, derivation.unresolved
    return traced, parameterize(derivation, ADAM, MultiplierFree())


def depth_exponent(mono) -> Fraction:
    return Fraction(0) if mono is None else Fraction(mono.get("depth"))


def arm_exponents(arm: str, name: str, rule) -> dict:
    """Depth exponent per coefficient. engine: derived; mup: none; analogy: CompleteP alpha = 1 by role
    (`docs/papers/completep.md` 4.1: branch multiplier L^-1 folded into the branch outputs' init and lr, eps
    eps_base m_L^-1 on every other residual-block parameter) with the mHC gates as DeepSeek (`docs/papers/mhc.md` 3,
    4.5: alpha init 0.01 at every size, one AdamW lr and eps for all parameters): no depth factor."""
    if arm == "engine":
        return {f: depth_exponent(getattr(rule, f)) for f in FIELDS}
    if arm == "mup" or not name.startswith("blocks.") or name.endswith(GATES):
        return dict.fromkeys(FIELDS, Fraction(0))
    if name.endswith(BRANCH_OUTPUTS):
        return {"init_std": Fraction(-1), "lr": Fraction(-1), "eps": Fraction(0)}
    return {"init_std": Fraction(0), "lr": Fraction(0), "eps": Fraction(-1)}


def build(traced, rules, arm, width, depth, log2_lr, seed, branch=0.0, gate=0.0):
    torch.manual_seed(seed)
    net = Net(width, depth)
    scale = {"width": width, "depth": depth}
    traced.init_(net, rules, scale)
    groups = [g for g in traced.param_groups(net, rules, scale, 2.0 ** log2_lr, EPS, optimizer=ADAM, base_betas=BETAS)
              if g["params"][0].requires_grad]
    with torch.no_grad():
        for g in groups:
            rule = rules[traced.engine_name(g["name"])]
            own, ref = arm_exponents(arm, g["name"], rule), arm_exponents("engine", g["name"], rule)
            f = {k: (depth / L0) ** float(own[k] - ref[k]) for k in FIELDS}
            if g["name"].endswith(BRANCH_OUTPUTS):
                f["init_std"] *= 2.0 ** branch
                f["lr"] *= 2.0 ** branch
            if g["name"].startswith("blocks.") and g["name"].endswith(GATES):
                f["lr"] *= 2.0 ** gate
            g["params"][0].mul_(f["init_std"])
            g["lr"] *= f["lr"]
            g["eps"] *= f["eps"]
    return net, EngineOptimizer(groups)


class Probe:
    """Records each sublayer's input stream, gates (read A, write C, Sinkhorn mixing M) and branch output."""

    def __init__(self, net):
        self.on, self.rows = False, []
        for sub in (m for m in net.modules() if isinstance(m, Sublayer)):
            sub.register_forward_pre_hook(self.enter)
            sub.hc.register_forward_hook(self.gates)
            sub.body.register_forward_hook(self.branch)

    def enter(self, module, args):
        if self.on:
            self.rows.append({"X": args[0].detach()})

    def gates(self, module, args, out):
        if self.on:
            self.rows[-1].update(zip(("A", "C", "M"), (t.detach() for t in out)))

    def branch(self, module, args, out):
        if self.on:
            self.rows[-1]["F"] = out.detach()


def rms(t) -> float:
    return t.double().pow(2).mean().sqrt().item()


def sublayer_stats(row, hc: HyperConnection) -> dict:
    """Gate and Sinkhorn statistics, in the engine's orientation out_k = sum_j M_jk x_j (forward gain = column sums,
    exact after the last step; backward gain = row sums, the defect)."""
    X, A, C, M = row["X"], row["A"], row["C"], row["M"]
    n = M.shape[-1]
    eye = torch.eye(n)
    return {"alpha": [hc.alpha_pre.item(), hc.alpha_post.item(), hc.alpha_res.item()],
            "A_mean": A.mean().item(), "A_spread": A.std(-1).mean().item(),
            "C_mean": C.mean().item(), "C_spread": C.std(-1).mean().item(),
            "M_from_uniform": rms(M - 1 / n), "M_diag": M.diagonal(dim1=-2, dim2=-1).mean().item(),
            "M_from_identity": rms(M - eye), "M_min": M.amin().item(),
            "row_defect": (M.sum(-1) - 1).abs().mean().item(), "col_defect": (M.sum(-2) - 1).abs().mean().item(),
            "stream_disagreement": rms(X - X.mean(2, keepdim=True)) / rms(X)}


def coherence(changes) -> dict:
    """|sum of changes| / sum |changes| (1 coherent, L^-1/2 independent) and the mean pairwise cosine."""
    flat = torch.stack([c.flatten().double() for c in changes])
    norms = flat.norm(dim=1)
    unit = flat / norms.clamp_min(1e-30)[:, None]
    gram = unit @ unit.T
    k = len(changes)
    return {"sum_ratio": (flat.sum(0).norm() / norms.sum()).item(),
            "pair_cos": ((gram.sum() - gram.diagonal().sum()) / max(1, k * (k - 1))).item()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("arm", choices=("engine", "analogy", "mup"))
    p.add_argument("width", type=int)
    p.add_argument("depth", type=int)
    p.add_argument("log2_lr", type=float)
    p.add_argument("seed", type=int)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--branch", type=float, default=0.0)
    p.add_argument("--branch-delta", type=float, default=0.0)
    p.add_argument("--gate", type=float, default=0.0)
    p.add_argument("--gate-delta", type=float, default=0.0)
    p.add_argument("--no-probes", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    traced, rules = engine()
    data = python_source()
    data.seq, data.eval_windows = SEQ, 256
    octaves = math.log2(a.depth / L0)
    net, opt = build(traced, rules, a.arm, a.width, a.depth, a.log2_lr, a.seed,
                     a.branch + a.branch_delta * octaves, a.gate + a.gate_delta * octaves)
    hcs = [m.hc for m in net.modules() if isinstance(m, Sublayer)]
    probe = Probe(net)
    (probe_x,), _ = data.batch(torch.Generator().manual_seed(999), PROBE)
    marks = set() if a.no_probes else {round(f * a.steps) for f in CHECKPOINTS}
    base = [g["lr"] for g in opt.param_groups]
    gen = torch.Generator().manual_seed(1000 + a.seed)
    start, train, status, probes, init = time.time(), [], "complete", [], None

    def take(t):
        nonlocal init
        probe.on, probe.rows = True, []
        with torch.no_grad():
            net(probe_x)
        probe.on = False
        rows = probe.rows
        if init is None:
            init = rows
        branches = [r["F"] for r in rows]
        probes.append({"step": t, "sublayers": [sublayer_stats(r, hc) for r, hc in zip(rows, hcs)],
                       "branch_corr": coherence(branches)["pair_cos"],
                       "change_coherence": coherence([r["F"] - r0["F"] for r, r0 in zip(rows, init)]) if t else None})

    for t in range(a.steps + 1):
        if t in marks:
            take(t)
        if t == a.steps:
            break
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * schedule(t, a.steps)
        (x,), y = data.batch(gen, BATCH)
        loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            status = "diverged"
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        train.append(loss.item())
    done = status == "complete"
    eps_ratio = {}      # per parameter class (block index dropped): max over its groups of eps / RMS sqrt(v)
    for g in opt.param_groups if done else ():
        cls = re.sub(r"^blocks\.\d+\.", "blocks.*.", g["name"])
        r = g["eps"] / (second_moment(opt.state[g["params"][0]]).mean().sqrt().item() + 1e-30)
        eps_ratio[cls] = max(r, eps_ratio.get(cls, 0.0))
    row = {"arm": a.arm, "width": a.width, "depth": a.depth, "log2_lr": a.log2_lr, "seed": a.seed, "steps": a.steps,
           "branch": a.branch, "branch_delta": a.branch_delta, "gate": a.gate, "gate_delta": a.gate_delta,
           "status": status, "secs": round(time.time() - start, 1),
           "train_last50": sum(train[-50:]) / max(1, len(train[-50:])) if done else None,
           "val": evaluate(net, data, "val") if done else None,
           "test": evaluate(net, data, "test") if done else None,
           "eps_ratio": eps_ratio,
           "probes": probes}
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: v for k, v in row.items() if k != "probes"}))


if __name__ == "__main__":
    main()
