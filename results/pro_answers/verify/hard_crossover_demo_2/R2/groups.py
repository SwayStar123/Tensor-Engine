"""Rendered Engine-arm groups and init at small widths (shipped path via round-1 TRAIN/common.py)."""
import sys, os
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, "<scratch>/work/TRAIN")
import torch, common
torch.set_num_threads(1)
common.SEQ = 64
for width in (64, 128):
    cfg = common.cfg_for(width, -8.0, 1, 8, 40, head_dim=16)
    model, groups, info = common.build(cfg)
    names = {id(p): n for n, p in model.named_parameters()}
    print("width", width)
    for g in groups:
        for p in g["params"]:
            n = names[id(p)]
            if "blocks.2" in n or "blocks.3" in n:
                continue
            print(f"  {n:28s} {tuple(p.shape)!s:16s} lr {g['lr']:.5g} (x{g['lr']/2**-8:.3g}) eps {g['eps']:.2g} wd {g['weight_decay']:.3g} std {float(p.std()):.4g} mean {float(p.mean()):.3g}")
