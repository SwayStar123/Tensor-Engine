"""P114 §10.1: kappa of shared and matched groups computed from each model separately, by (10.1)-(10.2) with that
model's own SGD kernel, against the executed kappa (realised residual) at n = 512.
  readout (multiplier eta/n): k(t,s) = eta E[h_t.h_s / n]          (h the final normalised features)
  last-block W_o (eta = 1):   k(t,s) = alpha^2 E[(o_t.o_s / n) / (s_L(t) s_L(s))]   (o the input of W_o, s_L the
                              final RMS scale): the branch-Gram ("energy") statistic with the final-norm factor.
Control: with an MLP block after the attention block the W_o kernel keeps the downstream Jacobian, so the branch-Gram
formula must miss the executed value."""
import math
import numpy as np
import torch
from net import Net, rms

torch.set_num_threads(2)
NF = 0
n, S, BATCHES = 512, 16, 8


def check(name, ok, detail=""):
    global NF
    NF += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


def wo_input(net, kind, P, X):
    """Features, the W_o input o (S,B,T,n) of block 0, and the final RMS scale (S,B,T)."""
    x = torch.einsum("snd,btd->sbtn", P["W0"], X)
    cap = {}
    lin = net.lin

    def spy(W, z):
        if W is P["0.o"]:
            cap["o"] = z
        return lin(W, z)
    net.lin = spy
    for i, k in enumerate(net.blocks):
        x = x + net.alpha * net.block(i, k, P, x)
    net.lin = lin
    return rms(x, net.eps), cap["o"], torch.sqrt((x * x).mean(-1) + net.eps)


def limit_ab(k, r0, B, T):
    """(10.1)-(10.2) with kernel k (T_held, B*T_train): a = -mean_t r0_t.T_t, b = mean_t T_t H0 T_t."""
    K = r0.shape[-1]
    rtr = r0[:B].reshape(B * T, K)
    Tinf = -(k @ rtr) / (B * T)
    H0 = np.eye(K) / K - 1 / K ** 2
    a = -(r0[B] * Tinf).sum(-1).mean()
    b = np.einsum("tk,kl,tl->t", Tinf, H0, Tinf).mean()
    return a, b


if __name__ == "__main__":
    res = {}
    for blocks in (["attn"], ["gdn"], ["attn", "mlp"]):
        tag = "+".join(blocks)
        kr, kw, ex_r, ex_w = [], [], [], []
        for i in range(BATCHES):
            net = Net(blocks, n, S, seed=777 + i)
            B, T = net.B, net.T
            with torch.no_grad():
                h, o, sL = wo_input(net, blocks[0], net.P, net.X)
            hH, hT = h[:, B], h[:, :B].reshape(S, B * T, n)
            oH, oT = o[:, B], o[:, :B].reshape(S, B * T, n)
            sH, sT = sL[:, B], sL[:, :B].reshape(S, B * T)
            kr.append((torch.einsum("stn,sun->stu", hH, hT) / n).numpy())
            kw.append((net.alpha ** 2 * torch.einsum("stn,sun->stu", oH, oT) / n / (sH[:, :, None] * sT[:, None, :])).numpy())
            # executed readout step (exact: logits linear in R, W = 0)
            f, p, r = net.residual()
            rt = r[:, :B].reshape(S, B * T, -1)
            Tr = -torch.einsum("stu,suk->stk", torch.einsum("stn,sun->stu", hH, hT) / n, rt) / (B * T)
            Hh = torch.diag_embed(p[:, B]) - p[:, B, :, :, None] * p[:, B, :, None, :]
            ex_r.append(torch.stack([-(r[:, B] * Tr).sum(-1).mean(-1),
                                     torch.einsum("stk,stkl,stl->st", Tr, Hh, Tr).mean(-1)], 1).numpy())
            m = net.measure("0.o", "sgd")
            ex_w.append(torch.stack([m["a"], m["b"]], 1).detach().numpy())
        r0 = net.r0.numpy()
        for name, k, ex in (("readout", kr, ex_r), ("W_o", kw, ex_w)):
            a_lim, b_lim = limit_ab(np.concatenate(k).mean(0), r0, B, T)
            e = np.concatenate(ex)
            (am, bm), (ase, bse) = e.mean(0), e.std(0) / math.sqrt(len(e))
            res[(tag, name)] = (b_lim / a_lim, bm / am)
            za, zb = (am - a_lim) / ase, (bm - b_lim) / bse
            print(f"   {tag:9s} {name:7s}: kappa formula {b_lim / a_lim:.5g}, executed {bm / am:.5g};  a {a_lim:.4g} vs "
                  f"{am:.4g}±{ase:.1g} (z {za:.1f}); b {b_lim:.4g} vs {bm:.4g}±{bse:.1g} (z {zb:.1f})")
            rel = max(abs(am / a_lim - 1), abs(bm / b_lim - 1))
            if tag == "attn+mlp" and name == "W_o":
                check("control attn+mlp W_o: the branch-Gram kernel misses (|rel dev| > 10% and z > 5)",
                      rel > 0.1 and max(abs(za), abs(zb)) > 5, f"rel {rel:.2f}")
            else:
                check(f"(10.1)-(10.2) {tag} {name}: kappa from the model's own kernel (|rel dev| < 5% or |z| < 4)",
                      rel < 0.05 or max(abs(za), abs(zb)) < 4, f"rel {rel:.3f}")
    ra, rd = res[("attn", "readout")], res[("gdn", "readout")]
    print(f"   readout: kappa_attn / kappa_gdn = {ra[0] / rd[0]:.4f} (formula), {ra[1] / rd[1]:.4f} (executed)")
    check("§10.1 shared readout: the ratio is not 1 and is predicted per model (5%)",
          abs(ra[1] / rd[1] - 1) > 0.05 and abs((ra[0] / rd[0]) / (ra[1] / rd[1]) - 1) < 0.05)
    print(f"   W_o: kappa_attn / kappa_gdn = {res[('attn', 'W_o')][1] / res[('gdn', 'W_o')][1]:.4f} (executed; meaningful "
          f"only if both gains are positive, see the a lines)")
    print(f"xarch.py: {NF} FAIL")
