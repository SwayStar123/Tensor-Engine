"""SOAP / Shampoo between refreshes along width, on the shipped path (blind wave 7, W7_vit_ls_soap / _shampoo).

The ViT of W7_vit_ls_soap/model.py at depth 2, traced as engine_case.py traces it; init, multipliers, lr, eps, wd and
the update all through the library API (trace, derive_for, parameterize, Traced.init_ / apply_multipliers /
param_groups, EngineOptimizer). Task: model.py's __main__ (randn images, labels arange(BATCH)), a fresh batch per step
("fresh") or one batch reused ("fixed"). Base constants, the same at every width: the source's init, BASE_LR, BASE_WD,
BETAS, and a base eps in one of two modes:
  tiny   base_eps = TINY_EPS for every group (README quickstart's value; negligible, as the blind agents ran it);
  sized  each group's eps is SIZED x its own step-1 gradient scale at (width 32, depth 2) (a matrix: ||G||_F / sqrt(r)
         under SOAP, its square under Shampoo, whose eps is added to L and R; a vector: its gradient's RMS), then
         moved along width by the engine's eps rule only;
  own    control, not the engine's rule: SIZED x the group's own step-1 gradient scale at each width.
"float64" is `torch.set_default_dtype`, a control separating float32 eigh roundoff from staleness.
The measured update is U = (W (1 - lr wd) - W') / lr, the transform's output. Refreshes fall on steps 1, 11, 21.
`every=1` is the descriptor's own field (`Optimizer.with_settings`); the rules are the default descriptor's.
Exits 1 if, with eps sized (the stated premise's regime at the tuning width) and fresh batches, ||U||_op's width slope
at a step inside a window exceeds the slope at that window's refresh step by more than GAP, for either optimizer.
"""
import importlib.util
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from tensor_engine import SHAMPOO, SOAP, EngineOptimizer, derive_for, parameterize, trace
from tensor_engine.calculus import Kronecker, Rotated

spec = importlib.util.spec_from_file_location("vit", Path(__file__).resolve().parents[1] / "W7_vit_ls_soap/model.py")
vit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vit)

WIDTHS, DEPTH, SEEDS, STEPS = (32, 64, 128, 256), 2, 3, 30
BASE_LR, BASE_WD, BETAS, TINY_EPS, SIZED, GAP = 1e-3, 0.01, (0.9, 0.99), 1e-8, 0.3, 0.25
WINDOWS = {1: (5, 9), 11: (15, 19), 21: (25, 29)}        # refresh step -> steps inside its window
MEASURED = sorted(set(WINDOWS) | {t for inside in WINDOWS.values() for t in inside})
MATRICES = ("patch_embed.weight", "blocks.0.attn.qkv.weight", "blocks.0.mlp.fc1.weight", "head.weight")
BUDGET = 780.0          # seconds: no new run starts past it (the probe queue kills at 900)
START = time.time()


def setup(case, width, seed, base_eps, every, dtype=torch.float32):
    """A library user's setup at ``width``: (model, optimizer, groups by name)."""
    torch.set_default_dtype(dtype)
    torch.manual_seed(seed)
    model, scale = vit.Model(width=width, depth=DEPTH), {"width": width, "depth": DEPTH}
    case["traced"].init_(model, case["rules"], scale)
    case["traced"].apply_multipliers(model, case["rules"], scale, factors=case["derivation"].factors)
    descriptor = case["optimizer"] if every is None else case["optimizer"].with_settings(every=every)
    groups = case["traced"].param_groups(model, case["rules"], scale, base_lr=BASE_LR, base_eps=base_eps,
                                         optimizer=descriptor, base_weight_decay=BASE_WD, base_betas=BETAS)
    optimizer = EngineOptimizer(groups)
    return model, optimizer, {group["name"]: group for group in optimizer.param_groups}


def batches(seed, data):
    generator = torch.Generator().manual_seed(1000 + seed)
    labels = torch.arange(vit.BATCH)
    draw = lambda: torch.randn(vit.BATCH, vit.CHANNELS, vit.IMAGE, vit.IMAGE, generator=generator)
    first = draw()
    yield first, labels
    while True:
        yield (first if data == "fixed" else draw()), labels


def view(optimizer, group, tensor):
    """``tensor`` as the (rows, cols) matrix the optimizer steps."""
    members, rows = optimizer._members(group, group["params"][0])
    assert members == 1
    return tensor.reshape(rows, -1)


def gradient_scale(optimizer, group):
    """What the group's eps is added to, at this gradient: a typical singular value (squared for Shampoo's L, R)."""
    grad = group["params"][0].grad
    if not isinstance(group["transform"], (Kronecker, Rotated)):
        return grad.square().mean().sqrt().item()
    values = torch.linalg.svdvals(view(optimizer, group, grad).double())
    typical = values.norm().item() / math.sqrt(int((values > 1e-3 * values[0]).sum()))
    return typical ** 2 if isinstance(group["transform"], Kronecker) else typical


def calibrate(case, width):
    """Per group, the base eps constant: SIZED x gradient scale over the rule's eps value, at (``width``, depth 2)."""
    sums = {}
    for seed in range(SEEDS):
        model, optimizer, groups = setup(case, width, seed, 1.0, None)
        images, labels = next(batches(seed, "fresh"))
        F.cross_entropy(model(images), labels).backward()
        for name, group in groups.items():
            sums[name] = sums.get(name, 0.0) + SIZED * gradient_scale(optimizer, group) / group["eps"] / SEEDS
    return sums


def run(case, width, seed, eps_mode, data, every, dtype):
    model, optimizer, groups = setup(case, width, seed, TINY_EPS if eps_mode == "tiny" else 1.0, every, dtype)
    if eps_mode != "tiny":
        base = case["base_eps"][WIDTHS[0] if eps_mode == "sized" else width]
        for name, group in groups.items():
            group["eps"] *= base[name]
    assert not any(group["gradient_coupled_l2"] for group in groups.values())
    out = {"loss": [], "logit": [], "op": {}, "rms": {}, "eps_ratio": {}}
    stream = batches(seed, data)
    for t in range(1, STEPS + 1):
        images, labels = next(stream)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        out["loss"].append(loss.item())
        out["logit"].append(logits.detach().square().mean().sqrt().item())
        if t == 1:
            out["eps_ratio"] = {name: groups[name]["eps"] / gradient_scale(optimizer, groups[name]) for name in MATRICES}
        before = {name: groups[name]["params"][0].detach().clone() for name in MATRICES} if t in MEASURED else {}
        optimizer.step()
        for name, old in before.items():
            group = groups[name]
            update = (old * (1 - group["lr"] * group["weight_decay"]) - group["params"][0].detach()) / group["lr"]
            out["op"][name, t] = torch.linalg.matrix_norm(view(optimizer, group, update).double(), ord=2).item()
            out["rms"][name, t] = update.square().mean().sqrt().item()
    return out


def slope(points):
    """OLS slope of log y on log width over finite (width, y) points; nan with fewer than three widths."""
    points = [(w, y) for w, y in points if math.isfinite(y) and y > 0]
    if len({w for w, _ in points}) < 3:
        return float("nan")
    lx, ly = torch.tensor([float(w) for w, _ in points]).log(), torch.tensor([y for _, y in points]).log()
    dx = lx - lx.mean()
    return ((dx * (ly - ly.mean())).sum() / (dx ** 2).sum()).item()


def mean(values):
    return sum(values) / len(values)


def report(label, case, eps_mode, data, every, dtype):
    """Run one configuration at every width; print it; return its largest in-window slope excess (None: skipped)."""
    print(f"\n=== {label}: {case['name']} eps={eps_mode} data={data} every={every or 'default (10)'} "
          f"{str(dtype).split('.')[-1]}", flush=True)
    runs = {}
    for width in WIDTHS:
        for seed in range(SEEDS):
            if time.time() - START > BUDGET:
                break
            runs[width, seed] = run(case, width, seed, eps_mode, data, every, dtype)
        done = [runs[w, s] for w, s in runs if w == width]
        if len(done) < SEEDS:
            print(f"  width {width}: SKIPPED (time budget), {len(done)} of {SEEDS} seeds dropped from the fits")
            for seed in range(len(done)):
                del runs[width, seed]
            continue
        finite = sum(all(math.isfinite(x) for x in r["loss"]) for r in done)
        ratios = "  ".join(f"{name.split('.')[-2]} {mean([r['eps_ratio'][name] for r in done]):.1e}" for name in MATRICES)
        print(f"  width {width:4d}: finite loss curves {finite}/{SEEDS}  loss step 1 -> {STEPS}: "
              f"{mean([r['loss'][0] for r in done]):.3f} -> {mean([r['loss'][-1] for r in done]):.3f}  logit rms "
              f"{mean([r['logit'][0] for r in done]):.2e} -> {mean([r['logit'][-1] for r in done]):.2e}  "
              f"eps / gradient scale at step 1: {ratios}", flush=True)
    widths = sorted({w for w, _ in runs})
    worst = None
    for name in MATRICES:
        print(f"  {name}   steps " + " ".join(f"{t:>9d}" for t in MEASURED))
        for stat in ("op", "rms"):
            for width in widths:
                row = [mean([runs[width, s][stat][name, t] for s in range(SEEDS)]) for t in MEASURED]
                print(f"    ||U||_{stat:3s} n={width:<4d}    " + " ".join(f"{x:9.2e}" for x in row))
            slopes = {t: slope([(w, runs[w, s][stat][name, t]) for w, s in runs]) for t in MEASURED}
            print(f"    ||U||_{stat:3s} width slope " + " ".join(f"{slopes[t]:+9.2f}" for t in MEASURED))
            if stat == "op":
                excess = max((slopes[t] - slopes[refresh] for refresh, inside in WINDOWS.items() for t in inside),
                             default=float("nan"))
                print(f"    in-window op slope minus its refresh step's, largest: {excess:+.2f}")
                if math.isfinite(excess):
                    worst = excess if worst is None else max(worst, excess)
    logit = slope([(w, r["logit"][-1]) for (w, _), r in runs.items()])
    print(f"  logit rms at step {STEPS}: width slope {logit:+.2f}   elapsed {time.time() - START:.0f}s", flush=True)
    return worst


torch.set_num_threads(2)
cases = []
for name, descriptor in (("SOAP", SOAP), ("SHAMPOO", SHAMPOO)):
    traced = trace(lambda width, depth: vit.Model(width=width, depth=depth),
                   lambda model: (torch.randn(vit.BATCH, vit.CHANNELS, vit.IMAGE, vit.IMAGE),), None, {"image": "BCHW"},
                   axes={"width": (32, 64), "depth": (1, 2)})
    derivation = derive_for(traced.graph, descriptor)
    case = dict(name=name, traced=traced, derivation=derivation, rules=parameterize(derivation, descriptor),
                optimizer=descriptor)
    case["base_eps"] = {width: calibrate(case, width) for width in WIDTHS}
    cases.append(case)
    print(f"{name}: derived, elapsed {time.time() - START:.0f}s; refresh every {descriptor.transform.every}; rules "
          + "; ".join(f"{m.split('.')[-2]} lr {case['rules'][traced.engine_name(m)].lr} eps "
                      f"{case['rules'][traced.engine_name(m)].eps}" for m in MATRICES), flush=True)
print(f"widths {WIDTHS} depth {DEPTH} seeds {SEEDS} steps {STEPS} base lr {BASE_LR} wd {BASE_WD} betas {BETAS} "
      f"tiny eps {TINY_EPS} sized {SIZED}; float32 (the shipped default)")

F32, F64 = torch.float32, torch.float64
CONFIGS = (("B sized", "sized", "fresh", None, F32), ("A tiny", "tiny", "fresh", None, F32),
           ("E own-width eps", "own", "fresh", None, F32), ("F tiny float64", "tiny", "fresh", None, F64),
           ("C tiny every-step", "tiny", "fresh", 1, F32), ("G tiny every-step f64", "tiny", "fresh", 1, F64),
           ("D tiny fixed-batch", "tiny", "fixed", None, F32))
excess = {(label, case["name"]): report(label, case, *config) for label, *config in CONFIGS for case in cases}
print("\nSUMMARY largest in-window excess of ||U||_op's width slope over its refresh step's (None: not run)")
for (label, name), value in excess.items():
    print(f"  {label:24s} {name:8s} {'None' if value is None else f'{value:+.2f}'}")
verdict = {name: excess["B sized", name] for name in ("SOAP", "SHAMPOO")}
if any(value is None for value in verdict.values()):
    print("INCOMPLETE: the verdict configuration did not run")
    sys.exit(2)
failed = [name for name, value in verdict.items() if value > GAP]
print(f"VERDICT (eps sized, fresh batches, every 10): {'EXCEEDS ' + str(GAP) + ' for ' + ', '.join(failed) if failed else 'within ' + str(GAP)}")
sys.exit(1 if failed else 0)
