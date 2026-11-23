"""Hybrid first step: is the first-order row an executed object?  Joint sign step at base lr 2^k, k = -24..-8, against
the first-order joint change; and where in the sequence the first-order stream change sits.
    python kda_exec.py VARIANT WIDTH SEED"""
import sys, math
variant, width, seed = sys.argv[1], sys.argv[2], sys.argv[3]
src = open("joint.py").read().split("gnames = [nm for nm in params")[0]
sys.argv = ["joint.py", variant, width, "16", "4", "128", seed, "0", "none"]
exec(src)
with torch.no_grad():
    def joint(b):
        for nm in params:
            params[nm].sub_(b * lr[nm] * torch.sign(grads[nm]))
        cs = stream()
        Z1 = cs[-1] @ model.out.weight.T
        for nm in params:
            params[nm].add_(b * lr[nm] * torch.sign(grads[nm]))
        return cs, Z1
    Z0 = logits.detach()
    ref = None
    for k in (-30, -26, -22, -18, -16, -14, -12, -10, -8):
        b = 2.0 ** k
        cs, Z1 = joint(b)
        F_ = float(((Z1 - Z0) ** 2).sum()) / b ** 2 / P
        zz = [float(((a - a0) ** 2).sum()) / b ** 2 / (P * a.shape[1]) for a, a0 in zip(cs[:-1], base[:-1])]
        if ref is None:
            ref = (F_, zz)
            prof = [((a - a0) ** 2).reshape(B, S, -1).sum((0, 2)) for a, a0 in zip(cs[:-1], base[:-1])]
            for nm_, pr in zip(comp_names[:-1], prof):
                pr = pr / pr.sum()
                print(f"  first-order {nm_}: share of |d|^2 at sequence position 0: {float(pr[0]):.3f}, positions < 4: {float(pr[:4].sum()):.3f}, < 16: {float(pr[:16].sum()):.3f}, top position {int(pr.argmax())}")
        print(f"base lr 2^{k}: |dZ|^2_F/lr^2 per position {F_:.4g} (x{F_/ref[0]:.3f} of the 2^-30 value); rms(dz_l)^2/lr^2: " + " ".join(f"{v:.4g} (x{v/r_:.2f})" for v, r_ in zip(zz, ref[1])), flush=True)
