"""F200-V01: executed own-output steps of the dense Llama replica's matrices against the engine's sign-action law
(`finite_width.SignAction`) at each step's measured P_eff (PREREG.md).

    python fleet/V01/step_check.py run OUT.json [--plant]
    python fleet/V01/step_check.py control OUT.json
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tensor_engine import finite_width as fw
from tensor_engine.effective_positions import declared, from_kernels

WIDTHS, SEEDS, STEPS = (64, 128, 256, 512), (0, 1, 2), (1, 8, 32)
LOG2_LR, BATCH = -10.0, 8
PLANT_CLASS, PLANT_EXPONENT = "w1", 0.25


def chain(vocab: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(1234)
    return torch.softmax(3 * torch.randn(vocab, vocab, generator=g), -1)


def batch(transition, seq, g):
    ids = [torch.randint(0, transition.shape[0], (BATCH,), generator=g)]
    for _ in range(seq):
        ids.append(torch.multinomial(transition[ids[-1]], 1, generator=g).squeeze(1))
    ids = torch.stack(ids, 1)
    return ids[:, :-1], ids[:, 1:]


def law_step(gram, cotangents, n, s, u):
    """(A_pred, P_eff, meeting, plug-in 1/P) from the shipped law, or None where `from_kernels` refuses the floor."""
    plug = from_kernels(gram, cotangents).inverse
    try:
        positions = from_kernels(gram, cotangents, coordinates=n)
    except ValueError:
        return None, None, None, plug
    law = fw.SignAction(positions, u)
    return math.sqrt(law.action_sq(n, s)), positions.value, law.meeting, plug


def run(width: int, seed: int, plant: bool) -> list[dict]:
    from experiments.release import arms
    from experiments.release_models import config
    cfg = replace(config("llama dense", cpu=True), width=width, seed=seed, batch_seqs=BATCH, weight_decay=0.0,
                  log2_lr=LOG2_LR)
    model, groups, _ = arms.build(cfg)
    model.double()
    names = {id(p): name for name, p in model.named_parameters()}
    rule_lr = {names[id(p)]: group["lr"] for group in groups for p in group["params"]}
    eps = {names[id(p)]: group["eps"] for group in groups for p in group["params"]}
    if plant:
        for group in groups:
            if any(names[id(p)].endswith(f"{PLANT_CLASS}.weight") for p in group["params"]):
                group["lr"] *= (width / WIDTHS[0]) ** PLANT_EXPONENT
    optimizer = torch.optim.AdamW(groups)
    linears = {name: module for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)}
    store = {}
    for name, module in linears.items():
        def hook(_, inputs, output, name=name):
            if output.requires_grad:
                store[name] = [inputs[0].detach().flatten(0, -2)]
                output.register_hook(lambda g, name=name: store[name].append(g.detach().flatten(0, -2)))
        module.register_forward_hook(hook)
    transition = chain(cfg.vocab)
    g = torch.Generator().manual_seed(10_000 + seed)
    beta2 = cfg.betas[1]
    rows = []
    for t in range(1, max(STEPS) + 1):
        idx, target = batch(transition, cfg.seq, g)
        store.clear()
        optimizer.zero_grad()
        loss = F.cross_entropy(model(idx).flatten(0, 1), target.flatten())
        loss.backward()
        before = {name: m.weight.detach().clone() for name, m in linears.items()} if t in STEPS else None
        optimizer.step()
        if before is None:
            continue
        for name, module in linears.items():
            x, d = store[name]
            n = x.shape[1]
            delta = module.weight.detach() - before[name]
            key = f"{name}.weight"
            v_hat = optimizer.state[module.weight]["exp_avg_sq"] / (1 - beta2 ** t)
            u = eps[key] / math.sqrt(v_hat.mean().item())
            s = x.pow(2).mean().item()
            predicted, p_eff, meeting, plug = law_step((x @ x.T / n).numpy(), d.numpy(), n, s, u)
            rows.append({
                "width": width, "seed": seed, "step": t, "param": name, "cls": name.split(".")[-1], "n": n,
                "loss": loss.item(), "lr": rule_lr[key], "u": u, "s": s, "p_eff": p_eff, "meeting": meeting,
                "plug_inverse": plug, "a_pred": predicted,
                "a_meas": (x @ delta.T).pow(2).mean().sqrt().item() / rule_lr[key],
                "update_rms": delta.pow(2).mean().sqrt().item() / rule_lr[key],
            })
    return rows


def control() -> list[dict]:
    """One sign-stepped matrix on Gaussian or Haar-orthogonal inputs (Gram exactly I), Gaussian cotangents."""
    t, m, rows = 64, 512, []
    for seed in SEEDS:
        g = torch.Generator().manual_seed(seed)
        for n in WIDTHS:
            d = torch.randn(t, m, generator=g, dtype=torch.float64)
            for kind in ("gaussian", "orthogonal"):
                x = torch.randn(t, n, generator=g, dtype=torch.float64)
                if kind == "orthogonal":
                    x = math.sqrt(n) * torch.linalg.qr(x.T).Q.T
                gram = (x @ x.T / n).numpy()
                a = (x @ torch.sign(d.T @ x).T).pow(2).mean().sqrt().item()
                plug = fw.SignAction(from_kernels(gram, d.numpy()))
                population = fw.SignAction(declared(t, "control: Gram I by construction"))
                try:
                    corrected = math.sqrt(fw.SignAction(from_kernels(gram, d.numpy(), coordinates=n)).action_sq(n))
                except ValueError:
                    corrected = None
                c = 2 / math.pi
                rows.append({"seed": seed, "n": n, "kind": kind, "a_meas": a,
                             "a_plug": math.sqrt(plug.action_sq(n)), "a_population": math.sqrt(population.action_sq(n)),
                             "a_corrected": corrected, "meeting": population.meeting,
                             "a_gram_fixed": math.sqrt(c * n * n / t + (1 - c) * (1 - 1 / t) * n * n / (n - 1))})
    return rows


if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2])
    if mode == "control":
        rows = control()
    else:
        rows = []
        for width in WIDTHS:
            for seed in SEEDS:
                rows += run(width, seed, "--plant" in sys.argv)
                print(width, seed, len(rows), flush=True)
    out.write_text(json.dumps(rows))
