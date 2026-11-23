"""Per-block gradient mean squares of every hyper-connection scalar/bias, per depth and seed (init, shipped path)."""
import json, sys, time, re
from common import *

depths = [int(x) for x in sys.argv[1].split(",")]
seeds = range(int(sys.argv[2]), int(sys.argv[3]))
out = sys.argv[4]
r, base, fixed, roles_at = setup()
pat = re.compile(r"^(enc|dec)\.(\d+)\.(attn|moe)\.hc\.(alpha_pre|alpha_post|alpha_res|base_pre|base_post|base_res|fn\.weight)$")
with open(out, "a") as f:
    for L in depths:
        for seed in seeds:
            t = time.time()
            with V.HeldSelection() as held:
                model, inputs, scale = model_at(r, base, fixed, seed, depth=L)
                gradient_pass(r, roles_at, model, inputs, held)
            row = {"depth": L, "seed": seed, "g": {}}
            for name, p in model.named_parameters():
                m = pat.match(name)
                if m and p.grad is not None:
                    row["g"].setdefault(f"{m[1]}.{m[3]}.{m[4]}", {})[int(m[2])] = p.grad.pow(2).mean().item()
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(L, seed, round(time.time() - t, 1), flush=True)
