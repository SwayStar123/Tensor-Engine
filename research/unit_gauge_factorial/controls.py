"""PREREG §5 controls (i)-(iii), run before any cell; writes results/controls.json (with its CPU time, counted against
the cap) and prints a summary. (iv), the plant, is a sweep job (`cells.PLANTS`)."""
import json
import math
import os
import time

import torch

import cells
import common
import train
from demo_common import batch, ce, val_set

H_REPRO = -8.5          # c = 2^-5 in #356's units
U_JSONL = os.path.join(cells.HERE, "..", "structural_unit_gauge", "results", "U.jsonl")
CLONE_STEPS = 20
HEAD = "out.weight"
WINDOWS = {"dense": [-10 + i / 2 for i in range(8)], "dense_out8": [-9 + i / 2 for i in range(8)]}


def same(a, b):
    """Group-by-group equality of name, betas and lr / eps / decay (relative 1e-12)."""
    if [g["name"] for g in a] != [g["name"] for g in b]:
        return False
    return all(ga["betas"] == gb["betas"] and all(math.isclose(ga[k], gb[k], rel_tol=1e-12, abs_tol=0)
                                                  for k in ("lr", "eps", "weight_decay")) for ga, gb in zip(a, b))


def identities():
    """(i) MMMM: lr 2^h, eps 1e-8, decay 0.1 for every group (= the muP engine groups at 2^h); UUUU = unit_arm.groups
    at 2^(h + 3.5)."""
    out = {}
    for variant, hs in WINDOWS.items():
        m, u = cells.model("MMMM", variant, 1), cells.model("UUUU", variant, 1)
        if any(m.multiplier(n) != 1.0 for n in m.first_use if n in m.rules) or m.op_scale:
            raise RuntimeError(f"{variant}: F_M executor has a multiplier or op constant")
        for h in hs:
            mm = cells.groups("MMMM", m, variant, h)
            out[f"MMMM {variant} {h}"] = same(mm, cells.unit_arm.groups(m, 2.0 ** h)) and all(
                g["lr"] == 2.0 ** h and g["eps"] == cells.EPS and math.isclose(g["weight_decay"], cells.WD,
                                                                              rel_tol=1e-12) for g in mm)
            out[f"UUUU {variant} {h}"] = same(cells.groups("UUUU", u, variant, h),
                                              cells.unit_arm.groups(u, 2.0 ** (h + 3.5)))
    return out


def repro():
    """(ii) UUUU dense at h = -8.5, seed 1 against #356's run at c = 2^-5."""
    prior = next(json.loads(line) for line in open(U_JSONL)
                 if '"arch": "dense",' in line and json.loads(line)["lr"] == 2.0 ** (H_REPRO + 3.5)
                 and json.loads(line)["seed"] == 1)
    now = train.run("UUUU", "dense", H_REPRO, 1)
    return dict(prior=prior["val"], now=now["val"], diff=abs(now["val"] - prior["val"]),
                passed=abs(now["val"] - prior["val"]) <= 1e-6)


def steps(model, groups, n, seed):
    opt = torch.optim.AdamW(groups)
    base = [g["lr"] for g in opt.param_groups]
    gen = torch.Generator().manual_seed(seed)
    for s in range(n):
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * common.lr_at(s, 1.0, common.spec("dense")["steps"])
        x, y = batch(gen, common.spec("dense")["batch"])
        loss = ce(model(x)[0][0], y)
        opt.zero_grad()
        loss.backward()
        opt.step()


def clone(cell, seed=1):
    """(iii) dense_out8 with the head's stored init x8, lr x8, eps x1/8, decay x1/8 against dense, after 20 steps."""
    dense, out8 = cells.model(cell, "dense", seed), cells.model(cell, "dense_out8", seed)
    same_draw = all(torch.equal(dense.params[k], out8.params[k]) for k in dense.params)
    with torch.no_grad():
        for k, p in out8.params.items():
            p.copy_(dense.params[k] * (8 if k.startswith(HEAD + "__") else 1))
    gd = cells.groups(cell, dense, "dense", H_REPRO)
    go = cells.groups(cell, out8, "dense_out8", H_REPRO)
    for g in go:
        if g["name"].startswith(HEAD + "__"):
            g.update(lr=8 * g["lr"], eps=g["eps"] / 8, weight_decay=g["weight_decay"] / 8)
    steps(dense, gd, CLONE_STEPS, seed)
    steps(out8, go, CLONE_STEPS, seed)
    xv, _ = val_set()
    with torch.no_grad():
        a, b = dense(xv[:64])[0][0], out8(xv[:64])[0][0]
    diff, rms = float((a - b).abs().max()), float(a.pow(2).mean().sqrt())
    return dict(same_draw=same_draw, max_diff=diff, rms=rms, bitwise=bool(torch.equal(a, b)), passed=diff <= 1e-6 * rms)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cpu0 = time.process_time()
    out = {"identities": identities()}
    out["identities_pass"] = all(out["identities"].values())
    out["clone"] = {cell: clone(cell) for cell in cells.CELLS}
    out["clone_pass"] = all(c["passed"] for c in out["clone"].values())
    out["repro"] = repro()
    out["cpu"] = time.process_time() - cpu0
    with open(os.path.join(cells.HERE, "results", "controls.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "identities"}, indent=1))
