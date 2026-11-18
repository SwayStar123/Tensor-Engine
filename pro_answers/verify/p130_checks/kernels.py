"""P130 sections 2.2, 7, 8 at the demo's init law: is a common role's SGD response kernel K = J J^T on one mixer a
scalar multiple of its counterpart's (criterion (6))? GDN vs KDA (native init and tied), attention (the prompt's:
softmax(q.k/d_h), no conv / norm / gate) vs GDN. Null: GDN vs GDN with only the decay parameters redrawn."""
import copy
import math

import torch
from torch.func import functional_call, jacrev

from common import sys  # noqa: F401
from experiments.models.llama import DeltaMixer

torch.set_default_dtype(torch.float64)
WIDTH, HD, B, T = 32, 8, 2, 8


class Attn(torch.nn.Module):
    """The prompt's attention block with the GDN mixer's wq / wk / wv / wo (copied)."""

    def __init__(self, g):
        super().__init__()
        self.heads, self.hd = g.heads, g.head_dim
        self.wq, self.wk, self.wv, self.wo = (copy.deepcopy(getattr(g, n)) for n in ("wq", "wk", "wv", "wo"))

    def forward(self, z):
        b, t, _ = z.shape
        sh = (b, t, self.heads, self.hd)
        q, k, v = (getattr(self, n)(z).view(sh).transpose(1, 2) for n in ("wq", "wk", "wv"))
        s = (q @ k.transpose(-1, -2) / self.hd).masked_fill(torch.ones(t, t).triu(1).bool(), -math.inf)
        return self.wo((s.softmax(-1) @ v).transpose(1, 2).reshape(b, t, -1))


def kernel(m, name, z):
    p = dict(m.named_parameters())
    J = jacrev(lambda w: functional_call(m, {**p, name: w}, (z,)).reshape(-1))(p[name]).reshape(z.numel(), -1)
    return J @ J.T


def criterion(KA, KB, tol=1e-10):
    """(support leak ||K_B (I - Pi_A)|| / ||K_B||, generalized eigenvalues of K_B on K_A's support)."""
    w, Q = torch.linalg.eigh(KA)
    keep = w > tol * w.max()
    Qs, ws = Q[:, keep], w[keep]
    leak = (KB - KB @ Qs @ Qs.T).norm() / KB.norm()
    C = (Qs / ws.sqrt()).T @ KB @ (Qs / ws.sqrt())
    return leak.item(), torch.linalg.eigvalsh(C)


def report(tag, KA, KB):
    """Support leak; generalized eigenvalues (max/min, sd of log, median); the robust distance from proportionality:
    min_t ||K_B - t K_A|| / ||K_B||."""
    leak, g = criterion(KA, KB)
    g = g[g > 1e-12 * g.max()]
    t = (KA * KB).sum() / (KA * KA).sum()
    print(f"  {tag:36s} leak {leak:.1e}  gen-eig max/min {(g.max() / g.min()).item():9.3g}  "
          f"sd(log) {g.log().std().item():.3f}  median {g.median().item():.3g}  "
          f"prop. residual {((KB - t * KA).norm() / KB.norm()).item():.3f}")


def mixer(kind, seed):
    torch.manual_seed(seed)
    return DeltaMixer(WIDTH, HD, kind, fast=False).double()


def main():
    for seed in (0, 1, 2):
        torch.manual_seed(100 + seed)
        z = torch.nn.functional.rms_norm(torch.randn(B, T, WIDTH), (WIDTH,))
        g = mixer("gdn", seed)
        common = {k: v for k, v in g.state_dict().items() if "a_proj" not in k and "decay_bias" not in k}
        k_native = mixer("kda", 1000 + seed)
        k_native.load_state_dict(common, strict=False)
        k_tied = mixer("kda", 1000 + seed)
        k_tied.load_state_dict(common, strict=False)
        with torch.no_grad():
            H = g.heads
            k_tied.f_down.weight.zero_()
            k_tied.f_down.weight[:H] = g.a_proj.weight
            k_tied.f_up.weight.zero_()
            for h in range(H):
                k_tied.f_up.weight[h * HD:(h + 1) * HD, h] = 1.0
            k_tied.decay_bias.copy_(g.decay_bias.repeat_interleave(HD))
            g2 = mixer("gdn", 2000 + seed)                           # null: only a_proj redrawn (bias is constant)
            g2.load_state_dict(common, strict=False)
            logits = k_native.f_up(k_native.f_down(z)).view(B, T, H, HD)
            dev = (logits - logits.mean(-1, keepdim=True)).std().item()
            ga = g.a_proj(z).std().item()
        print(f"seed {seed}: KDA native init: channel-deviation sd of the decay logit {dev:.3f} (GDN head logit sd {ga:.3f})")
        attn = Attn(g)
        for name in ("wq", "wk", "wv", "b_proj", "g_proj", "wo"):
            print(f" role {name}")
            KG = kernel(g, name + ".weight", z)
            report("control: GDN vs 3*GDN", KG, 3 * KG)
            report("GDN vs KDA tied", KG, kernel(k_tied, name + ".weight", z))
            report("null: GDN vs GDN (a_proj redrawn)", KG, kernel(g2, name + ".weight", z))
            report("GDN vs KDA native init", KG, kernel(k_native, name + ".weight", z))
            if name in ("wq", "wk", "wv", "wo"):
                report("GDN vs attention", KG, kernel(attn, name + ".weight", z))


def expected(draws=40):
    """Criterion (6) on init-law expected kernels E[K] (same inputs, all weights redrawn): GDN vs KDA native init, with
    the null two independent GDN averages; the null's spread shrinks with draws, a population difference does not."""
    torch.manual_seed(7)
    z = torch.nn.functional.rms_norm(torch.randn(1, T, WIDTH), (WIDTH,))
    mean = lambda kind, base, name: sum(kernel(mixer(kind, base + i), name, z) for i in range(draws)) / draws  # noqa
    print(f"expected kernels over {draws} init draws (same inputs)")
    for name in ("wq", "wk", "wv", "b_proj", "g_proj"):
        G1 = mean("gdn", 10_000, name + ".weight")
        print(f" role {name}")
        report("null: E_GDN vs E_GDN (indep. half)", G1, mean("gdn", 20_000, name + ".weight"))
        report("E_GDN vs E_KDA native", G1, mean("kda", 30_000, name + ".weight"))
        for half in (draws // 4,):
            Gq = sum(kernel(mixer("gdn", 40_000 + i), name + ".weight", z) for i in range(half)) / half
            report(f"null at {half} draws (shrinkage)", G1, Gq)


if __name__ == "__main__":
    main() if sys.argv[1:] != ["expected"] else expected()
