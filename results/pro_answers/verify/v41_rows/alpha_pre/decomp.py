"""The factors of alpha_pre's gradient per block at init, read from the executed module by hooks on its leaf modules:
dL/dalpha_pre = sum_{pos, j} <X_j, g_h> pre'_j mixes_j, with h = sum_j pre_j X_j the read, g_h its cotangent (through
the RMSNorm, so <g_h, h> = 0) and dev_j = X_j - h / sum_j pre_j. Rows: per depth, seed, sublayer kind and block: the
gradient rebuilt from X_j and from dev_j against autograd's, cos(g_h, h), rms(dev) / rms(h), rms(g_h), rms(mixes)."""
import json, sys
from common import *

depths = [int(x) for x in sys.argv[1].split(",")]
seeds = range(int(sys.argv[2]), int(sys.argv[3]))
out = sys.argv[4]
r, base, fixed, roles_at = setup()
with open(out, "a") as f:
    for L in depths:
        for seed in seeds:
            with V.HeldSelection() as held:
                model, inputs, scale = model_at(r, base, fixed, seed, depth=L)
                model = model.double()
                seen, hooks = {}, []
                for name, sub in model.named_modules():
                    if hasattr(sub, "hc") and hasattr(sub, "body"):
                        def fn_hook(mod, args, result, name=name):
                            seen.setdefault(name, {}).update(xn=args[0].detach(), mixes=result.detach())
                        def norm_hook(mod, args, result, name=name):
                            args[0].retain_grad()
                            seen.setdefault(name, {})["h"] = args[0]
                        hooks += [sub.hc.fn.register_forward_hook(fn_hook), sub.norm.register_forward_hook(norm_hook)]
                gradient_pass(r, roles_at, model, inputs, held)     # the hooks keep the second (train-mode) pass
                for hook in hooks:
                    hook.remove()
            for name, s in seen.items():
                hc = model.get_submodule(name).hc
                n = hc.n
                h, g = s["h"].detach(), s["h"].grad
                z = s["mixes"][..., :n] * hc.alpha_pre.detach() + hc.base_pre.detach()
                pre = torch.sigmoid(z) + 1e-6
                xn = s["xn"].unflatten(-1, (n, -1))                 # X / rms(vec X)
                rho = h.norm(dim=-1) / (pre[..., None] * xn).sum(-2).norm(dim=-1)
                X = xn * rho[..., None, None]
                dev = X - (h / pre.sum(-1, keepdim=True))[..., None, :]
                weight = torch.sigmoid(z) * (1 - torch.sigmoid(z)) * s["mixes"][..., :n]
                kind, block = name.split(".")[0] + "." + name.split(".")[2], int(name.split(".")[1])
                row = {"depth": L, "seed": seed, "kind": kind, "block": block,
                       "autograd": hc.alpha_pre.grad.item(),
                       "from_X": ((X * g[..., None, :]).sum(-1) * weight).sum().item(),
                       "from_dev": ((dev * g[..., None, :]).sum(-1) * weight).sum().item(),
                       "cos_g_h": ((g * h).sum(-1) / (g.norm(dim=-1) * h.norm(dim=-1))).abs().max().item(),
                       "dev_over_h": (dev.pow(2).mean() / h.pow(2).mean()).sqrt().item(),
                       "g_h": g.pow(2).mean().sqrt().item(), "mixes": s["mixes"][..., :n].pow(2).mean().sqrt().item(),
                       "spread_pre": (pre - pre.mean(-1, keepdim=True)).pow(2).mean().sqrt().item()}
                f.write(json.dumps(row) + "\n")
            print(L, seed, flush=True)
