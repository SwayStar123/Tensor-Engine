"""Dump the Engine arm's rendered groups (lr per unit base lr, init std) at CPU widths. usage: variant widths head_dim"""
import sys, time
sys.path.insert(0, "<scratch>/work/TRAIN")
import common
from common import plan, arms, RunConfig, torch
variant = sys.argv[1]; widths = [int(w) for w in sys.argv[2].split(",")]; hd = int(sys.argv[3])
for w in widths:
    t0 = time.time()
    c = plan.config(variant, "engine", w, 0.0, 1)
    tok = 4 * 2 * 128
    c.update(seq=128, head_dim=hd, batch_seqs=2, tokens=tok, micro_seqs=2, compile=False,
             reference={"batch_seqs": 2, "tokens": tok, "trace_seqs": 1}, name="x")
    cfg = RunConfig(**c)
    torch.manual_seed(1)
    model, groups, info = arms.build(cfg, fast=True)
    print(f"# {variant} width {w} head_dim {hd} build {time.time()-t0:.1f}s; mult/info keys {list(info)[:8] if hasattr(info,'keys') else type(info)}")
    names = {id(p): n for n, p in model.named_parameters()}
    for g in groups:
        for p in g["params"]:
            print(f"{w} {names[id(p)]:38s} {str(tuple(p.shape)):16s} lr {g['lr']:.5g} std {float(p.detach().double().std()):.5g} "
                  f"mean {float(p.detach().double().mean()):+.3g} wd {g.get('weight_decay')} eps {g.get('eps')}")
    sys.stdout.flush()
