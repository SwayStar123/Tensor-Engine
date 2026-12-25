"""F200-V02: measured P_eff of the release replicas' nn.Linear sign reads against `finite_width.counted` (PREREG.md).

    PYTHONPATH=. python fleet/V02/peff.py control
    PYTHONPATH=. python fleet/V02/peff.py deepseek_v41 --seeds 8 --out fleet/V02/deepseek_v41.json
"""
import argparse
import json
import math
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine.effective_positions import from_kernels

STEPS = (0, 8, 32)
BATCH, VOCAB, LR, EPS, BETAS = 2, 256, 2.0 ** -8, 1e-8, (0.9, 0.99)


def sign_inverse(x, d, tested) -> float | None:
    """1/P_eff from the sign step of G = d'x read on the uses ``tested`` (P300 (8) inverted); None: no row moves."""
    g = d.T @ x
    moving = g.abs().sum(1) > 0
    if not moving.any():
        return None
    n = x.shape[1]
    a2 = (tested @ torch.sign(g[moving]).T).pow(2).mean().item()
    s = tested.pow(2).sum(1).mean().item() / n
    return (a2 / (n * s) - 1) * math.pi / (2 * (n - 1))


def kernel_inverse(x, d) -> float | None:
    """The shipped init-kernel estimate; None where it refuses (1/n floor, or no moving row)."""
    try:
        return from_kernels((x @ x.T / x.shape[1]).numpy(), d.numpy(), coordinates=x.shape[1]).inverse
    except ValueError:
        return None


def estimates(x, d, fresh) -> dict:
    return {"in_batch": sign_inverse(x, d, x), "fresh": sign_inverse(x, d, fresh), "kernel": kernel_inverse(x, d)}


class Hooks:
    """Each hooked Linear's inputs and output cotangents over all its uses of a pass, flattened to (uses, features)."""

    def __init__(self, modules: dict):
        self.x, self.d = {}, {}
        self.handles = [m.register_forward_hook(lambda m, i, o, k=k: self._keep(k, i[0], o)) for k, m in modules.items()]

    def _keep(self, k, x, out):
        self.x.setdefault(k, []).append(x.detach().flatten(0, -2).double())
        if out.requires_grad:
            out.register_hook(lambda g: self.d.setdefault(k, []).append(g.detach().flatten(0, -2).double()))

    def taken(self):
        """(inputs, cotangents) per key; the backward visits a module's uses in reverse."""
        x = {k: torch.cat(v) for k, v in self.x.items()}
        d = {k: torch.cat(v[::-1]) for k, v in self.d.items()}
        self.x, self.d = {}, {}
        return x, d

    def remove(self):
        for h in self.handles:
            h.remove()


def control(n: int, m: int, uses: int, draws: int) -> dict:
    out = {"in_batch": [], "fresh": [], "kernel": []}
    for seed in range(draws):
        torch.manual_seed(seed)
        layer = nn.Linear(n, m, bias=False)
        hooks = Hooks({"w": layer})
        (layer(torch.randn(uses, n)) * torch.randn(uses, m)).sum().backward()
        x, d = hooks.taken()
        with torch.no_grad():
            layer(torch.randn(uses, n))
        fresh, _ = hooks.taken()
        hooks.remove()
        for k, v in estimates(x["w"], d["w"], fresh["w"]).items():
            out[k].append(v)
    return out


def summary(values) -> dict:
    """Mean and SE of 1/P_eff over the draws that gave a value, and how many did not."""
    kept = np.array([v for v in values if v is not None], dtype=float)
    out = {"n": len(kept), "missing": len(values) - len(kept)}
    if len(kept):
        out["mean"] = float(kept.mean())
        out["se"] = float(kept.std(ddof=1) / math.sqrt(len(kept))) if len(kept) > 1 else None
    return out


DEPTH = 2    # the stacks' blocks: `tests.coverage_replica.DEPTH`'s smallest unless --depth


def replica(model: str, seed: int):
    """The reduced replica at the counted build with its derived rules applied by the shipped path, and its AdamW."""
    from experiments.models.frontier import REDUCED
    from tests.coverage_replica import derived
    traced, _, rules = derived(model)
    rep = REDUCED[model]
    sizes = {**rep.defaults, "depth": DEPTH}
    torch.manual_seed(seed)
    net = rep.build(**sizes)
    at = {a: sizes[a] for a in (*traced.bases, *(a for a in rep.trace_axes if a not in traced.bases))}
    traced.apply_multipliers(net, rules, at)
    traced.init_(net, rules, at)
    groups = traced.param_groups(net, rules, at, LR, EPS, base_betas=BETAS, reference=traced.bases, stock=True)
    opt = torch.optim.AdamW([g for g in groups if g["params"][0].requires_grad], betas=BETAS, weight_decay=0.0)
    return net, opt, rep.seq


def reads(model: str, net) -> tuple[dict, dict, dict]:
    """counted read -> its Linear modules, the counted P_eff, and the
    reads no Linear carries."""
    from tensor_engine import finite_width
    from tests.coverage_replica import derived
    traced, derivation, _ = derived(model)
    modules = dict(net.named_modules())
    found, declared, skipped = {}, {}, {}
    for read, positions in finite_width.counted(derivation, {"depth": DEPTH}).items():
        declared[read] = positions
        name = traced.use_names.get(read)
        path = None if name is None else name.removesuffix(".weight")
        # the traced block's module and its stack siblings': the path's first block index over the built depth
        paths = [] if path is None else list(dict.fromkeys(
            p for k in range(DEPTH) if isinstance(modules.get(p := re.sub(r"\.0\.", f".{k}.", path, count=1)), nn.Linear)))
        if not paths:
            skipped[read] = name
        else:
            found[read] = paths
    return found, declared, skipped


def batch(gen, seq):
    return torch.randint(0, VOCAB, (BATCH, seq), generator=gen)


def run(model: str, seed: int, found: dict) -> dict:
    """{step: {module path: estimates}} for one seed."""
    net, opt, seq = replica(model, seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    perm = torch.randperm(VOCAB, generator=torch.Generator().manual_seed(7))
    modules = dict(net.named_modules())
    paths = sorted({p for ps in found.values() for p in ps})
    out = {}
    for step in range(max(STEPS) + 1):
        idx = batch(gen, seq)
        if step in STEPS:
            hooks = Hooks({p: modules[p] for p in paths})
            net.zero_grad()
            F.cross_entropy(net(idx).flatten(0, 1), perm[idx].flatten()).backward()
            x, d = hooks.taken()
            with torch.no_grad():
                net(batch(gen, seq))
            fresh, _ = hooks.taken()
            hooks.remove()
            out[step] = {p: {**estimates(x[p], d[p], fresh[p]), "uses": x[p].shape[0], "fan_in": x[p].shape[1]}
                         for p in paths if p in d}
            idx = batch(gen, seq)
        opt.zero_grad()
        loss = F.cross_entropy(net(idx).flatten(0, 1), perm[idx].flatten())
        loss.backward()
        opt.step()
    out["loss"] = loss.item()
    return out


def span(positions):
    """The counted 1/P_eff: (value, its certified interval or None)."""
    return positions.inverse, positions.span


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--out")
    parser.add_argument("--depth", type=int, default=DEPTH)
    args = parser.parse_args()
    globals()["DEPTH"] = args.depth
    if args.model == "control":
        result = {f"n{n}_m{m}_T{t}": {k: summary(v) for k, v in control(n, m, t, 64).items()} | {"expected": 1 / t}
                  for n, m, t in ((64, 64, 128), (256, 64, 128))}
    else:
        net, _, _ = replica(args.model, 0)
        found, declared, skipped = reads(args.model, net)
        runs = [run(args.model, seed, found) for seed in range(args.seeds)]
        result = {"skipped": skipped, "final_loss": [r["loss"] for r in runs], "reads": {}}
        for read, paths in found.items():
            inverse, interval = span(declared[read])
            entry = {"counted_inverse": inverse, "counted_span": interval, "certified": declared[read].certified,
                     "own_row": declared[read].own_row, "law": declared[read].stated[0].name, "modules": {}}
            for p in paths:
                entry["modules"][p] = {}
                for step in STEPS:
                    cells = [r[step][p] for r in runs if p in r[step]]
                    if cells:
                        entry["modules"][p][step] = {"uses": cells[0]["uses"], "fan_in": cells[0]["fan_in"]} | {
                            k: summary([c[k] for c in cells]) for k in ("in_batch", "fresh", "kernel")}
            result["reads"][read] = entry
    text = json.dumps(result, indent=1)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
