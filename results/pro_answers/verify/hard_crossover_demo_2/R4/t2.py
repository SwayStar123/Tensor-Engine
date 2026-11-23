"""Gain-exact tangent: Uhat2_ij = erf(z_i/sqrt2) + b_i (G_ij - gbar_i)/sigma_i with b_i = mean_j |G_ij - gbar_i| / sigma_i
(the row's own Bussgang gain; sqrt(2/pi) for Gaussian rows).  For centred rows <Uhat2_i, G_i> = |G_i|_1: the tangent
keeps the sign step's aligned gain row by row.  Recomputes t only and reuses FF and CORR of joint.py's npz.

    python t2.py VARIANT WIDTH SEED
"""
import sys, math
variant, width, seed = sys.argv[1], sys.argv[2], sys.argv[3]
src = open("joint.py").read().split("gnames = [nm for nm in params")[0]
sys.argv = ["joint.py", variant, width, "16", "4", "128", seed, "0", "none"]
exec(src)
old = np.load(f"{variant}_w{width}_s{seed}.npz")


def uhat2(G):
    gbar = G.mean(1, keepdim=True); sig = G.std(1, keepdim=True); ok = sig > 0
    s_ = sig.clamp_min(1e-300)
    z = torch.where(ok, gbar / s_, torch.zeros_like(gbar))
    b = (G - gbar).abs().mean(1, keepdim=True) / s_
    u = torch.erf(z / math.sqrt(2)) + b * torch.exp(-z * z / 2) * (G - gbar) / s_
    return torch.where(ok, u, torch.sign(G))


gnames = [nm for nm in params if nm != "out.weight"]
allg = gnames + ["out.weight"]
metrics = comp_names[:-1] + ["logitF", "logitH"]
Tl = [jvp(nm, uhat2(as2d(grads[nm])).reshape(params[nm].shape)) for nm in gnames]
dUt = uhat2(grads["out.weight"])
TT2 = np.zeros((len(metrics), len(allg), len(allg)))
for k in range(ncomp - 1):
    a = torch.stack([v[k].reshape(-1) for v in Tl]); TT2[k, :-1, :-1] = (a @ a.T).numpy()
hx = torch.stack([v[-1] for v in Tl])
for k, (A, Mv) in enumerate(((A_F, None), (A_H, pi))):
    idx = ncomp - 1 + k
    TT2[idx, :-1, :-1] = torch.einsum("apn,nm,bpm->ab", hx, A, hx).numpy()
    MU = U if Mv is None else (U * Mv[:, None] - torch.outer(Mv, Upi))
    cx = dUt.T @ MU
    TT2[idx, -1, :-1] = TT2[idx, :-1, -1] = torch.einsum("pn,nm,bpm->b", h0, cx, hx).numpy()
    MY = dUt if Mv is None else (dUt * Mv[:, None] - torch.outer(Mv, dUt.T @ Mv))
    TT2[idx, -1, -1] = float(((h0.T @ h0) * (dUt.T @ MY)).sum())
lrv = np.array([lr[nm] for nm in allg]); L = np.outer(lrv, lrv)
gain_rows = {nm: float((as2d(grads[nm]).abs().mean(1) / as2d(grads[nm]).std(1).clamp_min(1e-300))[as2d(grads[nm]).std(1) > 0].mean()) for nm in allg}
np.savez(f"t2_{variant}_w{width}_s{seed}.npz", TT2=TT2, gains=json.dumps(gain_rows))
for k, m_ in enumerate(metrics):
    meas = (old["FF"][k] * L).sum()
    print(f"{m_:7s} log(meas/formula): Gaussian gain {math.log(meas/((old['TT'][k]+old['CORR'][k])*L).sum()):+.4f}  row gain {math.log(meas/((TT2[k]+old['CORR'][k])*L).sum()):+.4f}")
kinds = {}
for nm, v in gain_rows.items():
    leaf = nm.split(".")[-2] if nm.endswith("weight") else nm.split(".")[-1]
    kinds.setdefault(leaf, []).append(v)
print("mean row gain E|G|/sd by kind (Gaussian 0.7979):", {k_: round(float(np.mean(v)), 3) for k_, v in kinds.items()})
