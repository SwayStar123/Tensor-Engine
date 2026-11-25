"""Claims 1-3 against the materialised network (finite_tok.trunk: the dense Llama blocks, float64) at width n.
Per seed: one JVP per coincident id v with its own xi_v ~ N(0, I) on every occurrence of v (step and held rows), and one
JVP with ONE shared xi on all of them, weighted sqrt(w_v) (w_v = h_v / sqrt(V'_v) from joint.ab). E_xi of the
independent-xi Grams is exactly (1/n) sum_v w_v tr(J_v^T J_v) at width n (no limit assumption), so their seed means test
pass 3 (x) and pass 2 (V'_v = <R, Pi^v>) against the network. Claim 1: per layer, the primal x tangent cross Gram
(1/n) z_p . z'_q normalised by the two norms, rms over pairs (an O(1) value times n^-1/2 if its limit is 0).
Usage: ref_finite.py n seeds"""
import math, sys, time, torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_real_referee.d")
from common import *
import finite_tok as FT
torch.set_num_threads(1)
HERE = "/home/user/wt-tok/results/pro_answers/kappa_tok_real_referee.d"
DT = torch.float64
n, seeds = map(int, sys.argv[1:3])
ref = torch.load(f"{HERE}/joint_1.pt", weights_only=False)
wv = {v: d["h"] / math.sqrt(d["Vp"]) for v, d in ref["detail"].items()}
ids = torch.cat((step, held[None]))                       # (4, P): step rows then the held row
N = step.numel()
y = Y.reshape(-1)
R = (y[:, None] == y[None]).to(DT) - 1 / K
labels = torch.unique(y)
onehot = (y[:, None] == labels[None]).to(DT)
arch = L.Arch()


def run(blocks, x, dx):
    def f(h):
        out = [h]
        for b in blocks:
            h = b(h)
            out.append(h)
        out.append(F.rms_norm(h, (n,)))
        return tuple(out)
    with sdpa_kernel(SDPBackend.MATH), torch.no_grad():
        return torch.func.jvp(f, (x,), (dx,))


acc = {"hs": {v: 0 for v in COINC}, "ss": {v: 0 for v in COINC}, "hs_sh": 0}
cross, per_seed = [], []
t0 = time.time()
for s in range(seeds):
    gen = torch.Generator().manual_seed(5000 + s)
    emb = torch.randn(128, n, generator=gen, dtype=DT) * math.sqrt(arch.emb_var)
    blocks = FT.trunk(n, arch, gen)
    x = emb[ids]
    shared = torch.randn(n, generator=gen, dtype=DT)
    dx_sh = sum(math.sqrt(wv[v]) * (ids == v).to(DT)[..., None] * shared for v in COINC)
    zs, dzs = run(blocks, x, dx_sh)
    acc["hs_sh"] = acc["hs_sh"] + dzs[-1][3] .reshape(P, n) @ dzs[-1][:3].reshape(N, n).T / n
    layer_cross = torch.zeros(len(zs))
    for v in COINC:
        xi = torch.randn(n, generator=gen, dtype=DT)
        zs, dzs = run(blocks, x, (ids == v).to(DT)[..., None] * xi)
        z = dzs[-1].reshape(-1, n)
        acc["hs"][v] = acc["hs"][v] + z[N:] @ z[:N].T / n
        acc["ss"][v] = acc["ss"][v] + z[:N] @ z[:N].T / n
        for i, (p, t) in enumerate(zip(zs, dzs)):
            p, t = p.reshape(-1, n), t.reshape(-1, n)
            keep = t.norm(dim=1) > 1e-12 * t.norm(dim=1).max()
            c = (p @ t[keep].T) / (p.norm(dim=1)[:, None] * t[keep].norm(dim=1)[None])
            layer_cross[i] += float(c.pow(2).mean()) / len(COINC)
    cross.append(layer_cross.sqrt())
    k = s + 1                                              # running means: their spread over seeds is the noise
    xs = ETA * OMEGA * sum(wv[v] * acc["hs"][v] / k for v in COINC) @ onehot
    per_seed.append([float((acc["ss"][v] / k * R).sum()) for v in COINC] + list(L.gain_curvature(xs, LAW, labels)))
hs = {v: acc["hs"][v] / seeds for v in COINC}
ss = {v: acc["ss"][v] / seeds for v in COINC}
vp = {v: float((ss[v] * R).sum()) for v in COINC}
x_ind = ETA * OMEGA * sum(wv[v] * hs[v] for v in COINC) @ onehot
x_sh = ETA * OMEGA * (acc["hs_sh"] / seeds) @ onehot
xr = ref["x"]
print(f"n {n} seeds {seeds} ({time.time() - t0:.0f} s)")
print("  V'_v finite vs joint: " + "  ".join(f"[{v}] {vp[v]:.4f}/{ref['detail'][v]['Vp']:.4f} ({vp[v] / ref['detail'][v]['Vp'] - 1:+.2%})"
                                         for v in COINC))
for name, xx in (("independent xi", x_ind), ("shared xi", x_sh)):
    a, b = L.gain_curvature(xx, LAW, labels)
    print(f"  {name}: a {a:.5g} ({a / ref['a'] - 1:+.2%}) b {b:.5g} ({b / ref['b'] - 1:+.2%})  |x - x_joint| / |x_joint| "
          f"{float((xx - xr).norm() / xr.norm()):.3%}")
c = torch.stack(cross)
if seeds >= 8:                                             # se from 8 disjoint batches of seeds (differences of running means)
    m = torch.tensor(per_seed, dtype=DT) * torch.arange(1, seeds + 1, dtype=DT)[:, None]
    edges = torch.linspace(0, seeds, 9).long()
    batch = torch.stack([(m[e1 - 1] - (m[e0 - 1] if e0 else 0)) / (e1 - e0) for e0, e1 in zip(edges[:-1], edges[1:])])
    rel = batch.std(0) / 8 ** .5 / batch.mean(0)
    print("  se of the seed mean (8 batches): V' " + " ".join(f"{float(r):.2%}" for r in rel[:-2])
          + f"  a {float(rel[-2]):.2%}  b {float(rel[-1]):.2%}")
print("  claim 1, rms normalised primal x tangent cross Gram per layer (emb, blocks 1-4, final norm), x sqrt(n): "
      + " ".join(f"{float(m) * n ** .5:.3f}" for m in c.mean(0)))
torch.save({"hs": hs, "ss": ss, "vp": vp, "x_ind": x_ind, "x_sh": x_sh, "cross": c}, f"{HERE}/finite_{n}_{seeds}.pt")
