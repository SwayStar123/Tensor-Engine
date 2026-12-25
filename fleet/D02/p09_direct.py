"""Direct torch measurement on the engine-initialised bottleneck (p08): conv3 output RMS and conv3.weight gradient RMS
against width, BN in train and in eval mode; log2 slopes over widths 8..128, 3 seeds."""
import math, torch
from harness import *
from p08_bottleneck_model import Bneck

x, y = torch.randn(4, 3, 8, 8), torch.randint(0, 3, (4,))
for mode in ("train", "eval"):
    build = (lambda w: Bneck(w)) if mode == "train" else (lambda w: Bneck(w).eval())
    status, rules, traced, d, warns, dt = run(build, lambda m: (x,))
    rows = {}
    for w in (8, 16, 32, 64, 128):
        pre, grad = [], []
        for seed in range(3):
            torch.manual_seed(seed)
            m = build(w)
            traced.init_(m, rules, {"width": w})
            seen = {}
            def hook(mod, i, o):
                seen["pre"] = o.detach().square().mean().sqrt().item()
            h = m.conv3.register_forward_hook(hook)
            loss = torch.nn.functional.cross_entropy(m(x), y)
            h.remove()
            loss.backward()
            pre.append(seen["pre"])
            grad.append(m.conv3.weight.grad.square().mean().sqrt().item())
        rows[w] = (sum(pre) / 3, sum(grad) / 3)
        print(mode, w, "conv3 out rms %.4g  conv3.weight grad rms %.4g" % rows[w])
    for i, name in enumerate(("conv3 out", "conv3.weight grad")):
        print(f"  {mode} slope {name}: {math.log2(rows[128][i] / rows[8][i]) / 4:+.2f}")
    print("  engine row:", {f: str(getattr(rules['conv3.weight'], f)) for f in ("init_std", "lr", "eps")})
