"""Lead's cross-check of class B1 on the shipped path: branch / stream RMS per block at init under the engine's rules."""
import math
import torch

from engine_case import example, freeze
from model import Model

torch.set_num_threads(2)
frozen = freeze()
traced, rules = frozen["traced"], frozen["rules"]
rows = []
for depth in (2, 4, 8, 16, 32):
    ratios = {"attn": [], "ffn": []}
    for seed in range(4):
        torch.manual_seed(seed)
        model = Model(width=64, depth=depth)
        traced.init_(model, rules, {"width": 64, "depth": depth})
        seen = {}
        hooks = []
        for block in model.blocks:
            hooks.append(block.attn.register_forward_hook(lambda m, i, o, s=seen: s.setdefault("attn", []).append(
                (o.pow(2).mean().sqrt() / i[0].pow(2).mean().sqrt()).item())))
            hooks.append(block.ffn.register_forward_hook(lambda m, i, o, s=seen: s.setdefault("ffn", []).append(
                (o.pow(2).mean().sqrt() / i[0].pow(2).mean().sqrt()).item())))
        model(*example(model))
        for name in ratios:
            ratios[name].append(sum(seen[name]) / len(seen[name]))
    rows.append((depth, *(sum(v) / len(v) for v in ratios.values())))
    print(f"L={depth:3d} attn branch/stream {rows[-1][1]:.4f}  ffn branch/stream {rows[-1][2]:.4f}")
for column, name in ((1, "attn"), (2, "ffn")):
    xs = [math.log(r[0]) for r in rows]
    ys = [math.log(r[column]) for r in rows]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    print(name, "slope in depth:", round(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs), 3))
