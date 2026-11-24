"""One id pattern (held position p = step position q) of the dense limit recursion with entrywise error radii:
(i) `post`: sampled a-posteriori first-order radii (limit_direct.md Theorem 1 with Lemma A3), (ii) `crude`: radii from
the global closed-form constants of Lemma A2. One attention layer per call (checkpointed): python run_pattern.py
<tag> <p> <q> <layer> <N kernel groups> <N_J bound groups>;  layer 4 = final functional (a_out).
"""
import math
import sys
import time

import torch

sys.path.insert(0, "/home/user/Tensor-Engine")
import ld

torch.set_num_threads(1)
tag, p, q, layer, n, nj = sys.argv[1], *(int(v) for v in sys.argv[2:7])
P, T = ld.P, ld.T
COVER = tag.endswith("c")     # tags ending in c apply the tube law coverage
LOG = math.log(2 * 20000 / 1e-3)        # union bound: at most 2e4 two-sided intervals at total confidence 1 - 1e-3
QK, CMAX = 64 / 62, 1.6896              # constants.log: E[64 / chi2_64], bound of E max_a 64 / |k_a|^2
path = f"runs/{tag}_state.pt"
blocks = lambda m: (m[:P, :P], m[P:, P:], m[P:, :P])        # SS, HH, HS


def causal_max(c):
    """max of c over a <= u, b <= v inside each row block pair: the range of an attention summand entry."""
    out = c.clone()
    for i in (slice(0, P), slice(P, T)):
        for j in (slice(0, P), slice(P, T)):
            out[i, j] = c[i, j].cummax(0).values.cummax(1).values
    return out


if layer == 0:
    ids = torch.arange(T)
    ids[P + p] = q
    k = (ids[:, None] == ids[None]).to(torch.float64)
    state = {"k": k, "post": torch.zeros(T, T, dtype=torch.float64), "crude": torch.zeros(T, T, dtype=torch.float64),
             "log": []}
else:
    state = torch.load(path)
k, post, crude = state["k"], state["post"], state["crude"]
gen = torch.Generator().manual_seed(1000 * layer + 17 + sum(tag.encode()) % 1000)
out = []

if layer < 4:
    t0 = time.time()
    c = ld.normalise(k)
    assert (c >= 0).all()
    e_post, e_crude = ld.normalise_radii(k, post), ld.normalise_radii(k, crude)
    mean, var = ld.attention_kernel(c, n, gen)
    width = causal_max(c)                   # summand in [0, width]: A >= 0, c >= 0
    r = ld.bernstein(var, n, width, LOG)
    r = torch.minimum(r, width)             # a-priori enclosure
    out.append(f"layer {layer} attention: N = {n}, {time.time() - t0:.0f} s; lambda_min(C) = {torch.linalg.eigvalsh(c)[0]:.4f};"
               f" diag K min/mean = {k.diagonal().min():.4f}/{k.diagonal().mean():.4f}")
    for name, blk, rr, vv in zip(("SS", "HH", "HS"), blocks(mean), blocks(r), blocks(var)):
        out.append(f"  {name}: max |Att| = {blk.abs().max():.4e}, mean sd = {vv.sqrt().mean():.3e}, MC radius max/mean ="
                   f" {rr.max():.3e}/{rr.mean():.3e}")
    if layer:
        t0 = time.time()
        z, zvar, z2, parts = ld.lipschitz_bound(c, e_post, e_post.max().item(), nj, gen)
        zse = (zvar / nj).sqrt()
        fro = e_post.norm().item()
        lam = torch.linalg.eigvalsh(c)[0].item()
        afro = fro / lam
        chi = math.expm1(160 * afro ** 2 / (1 - afro ** 2)) if afro < 1 else math.inf
        out.append(f"  a-posteriori bound: N_J = {nj}, {time.time() - t0:.0f} s; |e_C|_max = {e_post.max():.3e},"
                   f" |e_C|_F = {fro:.3e}; tube law coverage: chi2 <= {chi:.3e} (theta = sqrt = {math.sqrt(chi):.3f})")
        ones = (e_post > 0).to(torch.float64)
        for name, zb, eb, pb in zip(("SS", "HH", "HS"), blocks(z), blocks(e_post), zip(*(blocks(x) for x in parts))):
            out.append(f"  {name}: |e_C| max/mean = {eb.max():.3e}/{eb.mean():.3e}; Z max/mean = {zb.max():.3e}/{zb.mean():.3e};"
                       f" parts (explicit, q, k) mean = {pb[0].mean():.3e}, {pb[1].mean():.3e}, {pb[2].mean():.3e}")
        out.append(f"  Z relative se (max over entries with Z > 0): {(zse / z.clamp_min(1e-300))[z > 0].max():.3f};"
                   f" sqrt(E Z^2) / E Z mean: {(z2.sqrt() / z.clamp_min(1e-300))[z > 0].mean():.3f}")
        z_post = z + 3 * zse
        if COVER:               # Lemma A3(b): the law at every point of the tube, by the chi-square bound
            assert math.isfinite(chi)
            z_post = z_post + math.sqrt(chi) * z2.sqrt()
        # crude global constants (Lemma A2), scalar per block type
        ess, ehh, ehs = (b.max().item() for b in blocks(e_crude))
        ew = max(ess, ehh)
        mmax = min(1.0, c[P:, :P].max().item() + ehs)
        z_crude = torch.zeros(T, T, dtype=torch.float64)
        z_crude[:P, :P] = z_crude[P:, P:] = (1 + QK + 8 * CMAX) * ew
        z_crude[P:, :P] = z_crude[:P, P:] = (1 + (QK + 2 * CMAX) * mmax) * ehs + 4 * CMAX * mmax * ew
        out.append(f"  crude: e_C within/cross = {ew:.3e}/{ehs:.3e}; z within/cross = {z_crude[0, 0]:.3e}/{z_crude[P, 0]:.3e}")
    else:
        z_post = z_crude = torch.zeros(T, T, dtype=torch.float64)
    k = k + mean
    post, crude = post + z_post + r, crude + z_crude + r
    # SwiGLU
    c = ld.normalise(k)
    for name, e in (("post", post), ("crude", crude)):
        ec = ld.normalise_radii(k, e)
        slope = ld.gprime_majorant((c.abs() + ec).clamp_max(1))
        e += slope * ec          # diagonal: ec = 0 (g(1) = E silu^2 exactly)
    k = k + ld.g(c)
    for name, e in (("post", post), ("crude", crude)):
        out.append(f"  after MLP {layer}: radii {name}: SS max/mean {e[:P, :P].max():.3e}/{e[:P, :P].mean():.3e},"
                   f" HS max/mean {e[P:, :P].max():.3e}/{e[P:, :P].mean():.3e}; K_HS max = {k[P:, :P].max():.4f}")
    state.update(k=k, post=post, crude=crude)
else:
    kt = ld.normalise(k)
    zipf = 1 / torch.arange(1, ld.VOCAB + 1, dtype=torch.float64)
    zipf = zipf / zipf.sum()
    ss, hs = kt[:P, :P], kt[P:, :P]
    canon = (hs @ torch.linalg.solve(ss, hs.T)).diagonal().clamp_min(0).sqrt()
    out.append(f"final: lambda_min(K~) = {torch.linalg.eigvalsh(kt)[0]:.4f}, lambda_min(K~_SS) = {torch.linalg.eigvalsh(ss)[0]:.4f},"
               f" max K~_HS = {hs.max():.4f}, canonical correlation mean/max = {canon.mean():.4f}/{canon.max():.4f}")
    c0 = math.sqrt(2 / math.pi)
    res = {}
    for name, e in (("post", post), ("crude", crude)):
        et = ld.normalise_radii(k, e)
        e_ss, e_hs = et[:P, :P], et[P:, :P]
        vals, rads = [], []
        for _ in range(n):
            targets = torch.multinomial(zipf, P, True, generator=gen)
            labels = torch.unique(targets)
            onehot = (targets[:, None] == labels[None]).to(torch.float64)
            ell = torch.cat(((1 / ld.VOCAB - onehot) / P, torch.ones(P, 1, dtype=torch.float64)), 1)     # (P, D + 1)
            wts = zipf[labels] - 1 / ld.VOCAB
            num = hs @ ell                                                        # (held, D + 1)
            num_r = e_hs @ ell.abs()
            var_ = (ell * (ss @ ell)).sum(0)
            var_lo = var_ - (ell.abs() * (e_ss @ ell.abs())).sum(0)
            var_hi = var_ + (ell.abs() * (e_ss @ ell.abs())).sum(0)
            rho = num / var_.sqrt()
            if (var_lo <= 0).any():
                rho_r = torch.full_like(rho, 2.0)
            else:
                lo, hi = num - num_r, num + num_r
                y_lo, y_hi = var_hi.rsqrt(), var_lo.rsqrt()
                rho_lo = torch.minimum(lo * y_lo, lo * y_hi)
                rho_hi = torch.maximum(hi * y_lo, hi * y_hi)
                rho_r = torch.maximum(rho_hi - rho, rho - rho_lo).clamp_max(2.0)
            x = c0 * (-rho[:, :-1] + rho[:, -1:])
            x_r = c0 * (rho_r[:, :-1] + rho_r[:, -1:])
            vals.append((x @ wts).mean().item())
            rads.append((x_r @ wts.abs()).mean().item())
        vals, rads = torch.tensor(vals), torch.tensor(rads)
        top = (1 / torch.arange(1, P + 1, dtype=torch.float64)).sum().item() / (1 / torch.arange(1, ld.VOCAB + 1, dtype=torch.float64)).sum().item()
        width_a = 2 * c0 * top * canon.mean().item()          # |a_t| at the computed Gram
        log2 = math.log(2 * 4 / 1e-3)
        mc_val = ld.bernstein(vals.var(), n, 2 * width_a, log2).item()
        mc_rad = ld.bernstein(rads.var(), n, rads.max().item(), log2).item()
        centre, prop = vals.mean().item(), rads.mean().item()
        res[name] = (centre, prop, mc_val, mc_rad)
        out.append(f"a_out | pattern ({p}, {q}), targets integrated ({n} draws), radii {name}: centre {centre:.6e};"
                   f" propagated radius {prop:.3e} (+ its MC {mc_rad:.1e}); target-integration radius {mc_val:.3e};"
                   f" total {prop + mc_rad + mc_val:.3e} = {100 * (prop + mc_rad + mc_val) / centre:.1f}% of the centre;"
                   f" sd over targets {vals.std():.3e}")
    state["a_out"] = res
state["log"] += out
torch.save(state, path)
print("\n".join(out), flush=True)
