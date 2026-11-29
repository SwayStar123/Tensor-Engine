"""Why does the last block's MLP output (c_out) change ~n^-1 slower than the engine predicts? (CPU validation)

docs/findings.md (2026-10-02, Unrolled maximality order, item 3): in the traced LoRA GPT the last block's c_out adapter
changes ~n^-1 slower than predicted in every arm, the fully trained muP null included (-0.75 .. -1.07 against the engine's
0). This script runs the *null*: the plain GPT (`tests/torch_models.GPT`, traced through the frontend), engine muP rules,
AdamW with the rules' lr / eps, Python-source batches, and records for every block's c_out (module output, weight,
bias): the RMS change of the output per step, the RMS gradient of its parameters, and the ratio of that gradient to the
rule's eps (Adam's step is sign-like only while |g| >> eps). Slopes against width per block, steps 1, 2, 5, 10.

    python -m experiments.last_block_c_out --widths 64,128,256,512 --seeds 0,1 --steps 10
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.lora_coord_check import CodeBytes, SEQ
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.torch_models import GPT

HEAD, DEPTH = 32, 4
LR, EPS = 2.0 ** -8, 1e-8
BASES = Path(__file__).resolve().parents[1] / "results" / "t5" / "bases"


class ProseBytes:
    """Byte windows of this repository's own documentation (docs/**/*.md): a pretraining domain unlike the Python source
    the adapters' coordinate check trains on (the GPU bases were TinyStories)."""

    def __init__(self):
        root = Path(__file__).resolve().parents[1] / "docs"
        parts = [p.read_bytes() + b"\n\n" for p in sorted(root.rglob("*.md"))]
        self.data = torch.from_numpy(np.frombuffer(b"".join(parts), dtype=np.uint8).copy())

    def batch(self, gen: torch.Generator, n: int):
        starts = torch.randint(0, len(self.data) - SEQ - 1, (n,), generator=gen)
        s = self.data[starts[:, None] + torch.arange(SEQ + 1)].long()
        return (s[:, :-1],), s[:, 1:]


def pretrain(setup, width: int, steps: int, seed: int, data, batch: int, log2_lr: float = -7.0) -> dict:
    """Train a fresh GPT with the engine's muP rules (AdamW, 5% warmup, cosine to 0), as `xarch_pretrain`."""
    path = BASES / f"gpt_w{width}_s{steps}.pt"
    if path.exists():
        return torch.load(path, map_location="cpu")
    traced, d, rules = setup
    torch.manual_seed(seed)
    model = build(width)
    depths = {"depth": DEPTH}
    traced.init_(model, rules, {"width": width, **depths})
    opt = torch.optim.AdamW(traced.param_groups(model, rules, {"width": width, **depths}, 2.0 ** log2_lr, EPS,
                                                base_betas=(0.9, 0.99), reference=traced.bases, stock=True),
                                                betas=(0.9, 0.99),
                            weight_decay=0.0)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / (steps - warm))))
    gen = torch.Generator().manual_seed(seed + 100)
    loss = float("nan")
    for _ in range(steps):
        (idx,), target = data.batch(gen, batch)
        loss = torch.nn.functional.cross_entropy(model(idx).flatten(0, 1), target.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    print(f"pretrained width {width}: {steps} steps, last loss {loss.item():.3f}", flush=True)
    BASES.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state, path)
    return state


def build(width: int, depth: int = DEPTH):
    return GPT(width, n_layer=depth, vocab=256, block_size=SEQ, head_dim=HEAD)


def engine():
    t = trace(lambda w: build(w, 1), lambda m: (torch.randint(0, 256, (2, SEQ)),), (64, 128), {"idx": "BT"},
              stacks={"h": "depth"})
    d = derive_for(t.graph, ADAM)
    return t, d, parameterize(d, ADAM)


def run(setup, width: int, seed: int, steps: int, data, batch: int, base: dict | None = None) -> list[dict]:
    traced, d, rules = setup
    torch.manual_seed(seed)
    model = build(width)
    depths = {"depth": DEPTH}
    traced.init_(model, rules, {"width": width, **depths})
    if base is not None:
        model.load_state_dict(base)          # a pretrained base: everything is then trained, as the LoRA 'full' arm
    groups = traced.param_groups(model, rules, {"width": width, **depths}, LR, EPS, base_betas=(0.9, 0.99),
                                 reference=traced.bases, stock=True)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.99), weight_decay=0.0)
    eps_of = {id(p): g["eps"] for g in groups for p in g["params"]}
    outputs = {}
    hooks = [m.register_forward_hook(lambda mod, inp, out, name=name: outputs.__setitem__(name, out.detach()))
             for name, m in model.named_modules() if name and not list(m.children())]
    probe = data.batch(torch.Generator().manual_seed(7), batch)[0]
    gen = torch.Generator().manual_seed(seed)

    def snapshot():
        with torch.no_grad():
            model(*probe)
        return dict(outputs)

    prev, records = snapshot(), []
    for _ in range(steps):
        (idx,), target = data.batch(gen, batch)
        loss = torch.nn.functional.cross_entropy(model(idx).flatten(0, 1), target.flatten())
        opt.zero_grad()
        loss.backward()
        stats = {}
        for name, p in model.named_parameters():
            if p.grad is not None and ("c_out" in name or "c_proj" in name):
                rms = p.grad.double().pow(2).mean().sqrt().item()
                stats["grad " + name] = rms
                stats["g/eps " + name] = rms / eps_of[id(p)] if eps_of[id(p)] else math.inf
        before = {n: p.detach().clone() for n, p in model.named_parameters() if "c_out" in n or "c_proj" in n}
        opt.step()
        for n, b in before.items():
            stats["dW " + n] = (dict(model.named_parameters())[n].detach() - b).double().pow(2).mean().sqrt().item()
        cur = snapshot()
        rec = {k: (cur[k] - prev[k]).double().pow(2).mean().sqrt().item() for k in cur if cur[k].is_floating_point()}
        rec.update(stats)
        records.append(rec)
        prev = cur
    for h in hooks:
        h.remove()
    return records


def slope(res, key: str, widths, seeds, t: int) -> tuple[float, float]:
    lw = np.log2(widths)
    out = []
    for s in seeds:
        ys = [res[s][w][t - 1][key] for w in widths]
        out.append(np.polyfit(lw, np.log2(ys), 1)[0] if min(ys) > 0 else math.nan)
    return float(np.mean(out)), float(np.std(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="64,128,256,512")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--report", default="1,2,5,10")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--pretrain-steps", type=int, default=0, help="0: fresh models; N: start from bases pretrained N steps")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    widths = [int(w) for w in args.widths.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    report = [int(t) for t in args.report.split(",") if int(t) <= args.steps]
    data = CodeBytes()
    setup = engine()
    _, d, rules = setup
    print("engine issues:", d.issues or "none")
    bases = {}
    if args.pretrain_steps:
        prose = ProseBytes()
        bases = {w: pretrain(setup, w, args.pretrain_steps, 0, prose, args.batch) for w in widths}
    res = {s: {w: run(setup, w, s, args.steps, data, args.batch, bases.get(w)) for w in widths} for s in seeds}
    keys = [k for k in res[seeds[0]][widths[0]][0] if k.startswith(("h.", "ln_f", "lm_head", "grad ", "g/eps ", "dW "))]
    keys = [k for k in keys if (k.startswith("h.") and (k.endswith("c_out") or k.endswith("c_proj")))
            or k in ("ln_f", "lm_head") or ("c_out.weight" in k or "c_proj.weight" in k)]
    print(f"  {'quantity':28s} " + "  ".join(f"slope s{t:<4d}" for t in report) + "   value at the last width, step "
          f"{report[-1]}")
    for k in keys:
        cells = [f"{slope(res, k, widths, seeds, t)[0]:+.2f}±{slope(res, k, widths, seeds, t)[1]:.2f}" for t in report]
        last = np.mean([res[s][widths[-1]][report[-1] - 1][k] for s in seeds])
        print(f"  {k:28s} " + "  ".join(cells) + f"   {last:.3e}", flush=True)


if __name__ == "__main__":
    main()
