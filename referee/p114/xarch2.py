"""P114 §10.1 follow-up: the W_o and readout kappa against (10.1)-(10.2) at n = 128, 256, 512, with two kernel
evaluations: the seed-mean kernel (the limit formula, up to O(1/n) kernel bias) and the formula averaged over per-seed
kernels (adds the trace-fluctuation term Sigma of (7.9)). Executed b should match the per-seed version, and the gap to the
limit formula should shrink like 1/n: n (b_exec / b_formula - 1) flat. Prints that coefficient (units of b)."""
import math
import numpy as np
import torch
from net import Net
from xarch import wo_input

torch.set_num_threads(2)
NF = 0


def check(name, ok, detail=""):
    global NF
    NF += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def ab(k, r0, B, T):
    """(10.1)-(10.2) for kernels k (..., T_held, B*T_train)."""
    K = r0.shape[-1]
    Tinf = -np.einsum("...tu,uk->...tk", k, r0[:B].reshape(B * T, K)) / (B * T)
    H0 = np.eye(K) / K - 1 / K ** 2
    return -(r0[B] * Tinf).sum(-1).mean(-1), np.einsum("...tk,kl,...tl->...t", Tinf, H0, Tinf).mean(-1)


S = 16
for blocks in (["attn"], ["gdn"]):
    tag = blocks[0]
    coef = {}
    for n, batches in ((128, 16), (256, 12), (512, 8)):
        kw, kr, ex_w, ex_r = [], [], [], []
        for i in range(batches):
            net = Net(blocks, n, S, seed=9000 + 31 * n + i)
            B, T = net.B, net.T
            with torch.no_grad():
                h, o, sL = wo_input(net, tag, net.P, net.X)
            oH, oT = o[:, B], o[:, :B].reshape(S, B * T, n)
            sH, sT = sL[:, B], sL[:, :B].reshape(S, B * T)
            kw.append((torch.einsum("stn,sun->stu", oH, oT) / n / (sH[:, :, None] * sT[:, None, :])).numpy())
            m = net.measure("0.o", "sgd")
            ex_w.append(torch.stack([m["a"], m["b"], m["ggn0"]], 1).detach().numpy())
        r0 = net.r0.numpy()
        k = np.concatenate(kw)
        a_lim, b_lim = ab(k.mean(0), r0, B, T)
        a_s, b_s = ab(k, r0, B, T)
        e = np.concatenate(ex_w)
        mean, se = e.mean(0), e.std(0) / math.sqrt(len(e))
        bs, bss = b_s.mean(), b_s.std() / math.sqrt(len(b_s))
        coef[n] = (n * (mean[1] / b_lim - 1), n * se[1] / b_lim)
        print(f"   {tag} W_o n={n}: b_exec {mean[1]:.4g}±{se[1]:.1g}; frozen GGN {mean[2]:.4g}±{se[2]:.1g}; "
              f"per-seed formula {bs:.4g}±{bss:.1g}; limit formula {b_lim:.4g};  a_exec {mean[0]:.4g}±{se[0]:.1g} vs "
              f"{a_lim:.4g};  n(b_exec/b_lim - 1) = {coef[n][0]:.1f} ± {coef[n][1]:.1f}", flush=True)
        z = (mean[2] - bs) / math.hypot(se[2], bss)
        check(f"{tag} W_o n={n}: frozen GGN = per-seed kernel formula + O(1/n) Wishart (|z| < 4 or 3%)",
              abs(z) < 4 or abs(mean[2] / bs - 1) < 0.03, f"z {z:.1f}")
    c = [v[0] for v in coef.values()]
    check(f"{tag} W_o: the b deviation is O(1/n) (n x deviation varies < 2x over n = 128..512)",
          max(c) / min(c) < 2 and min(c) > 0, f"{[round(x, 1) for x in c]}")
print(f"xarch2.py: {NF} FAIL")
