"""Check of Theorem R (forward_dense.md): the conditional-Gaussian replica (`chain.forward`) against the real module
`experiments.models.llama.Llama` at width 256 w with materialised Gaussian weights (tok N(0, 1), linear N(0, 1/fan_in)),
on the same ids: statistics of the final normalised Gram over independent inits. Usage: real_vs_chain.py w replicas"""
import sys

import torch

import chain as C
from experiments.models.llama import Llama

torch.set_num_threads(1)
w, replicas = int(sys.argv[1]), int(sys.argv[2])
ids, targets = C.data(0)
vocab = 64


def stats(z):
    kt = z.T @ z / z.shape[0]
    ss, hs = kt[:C.P, :C.P], kt[C.P:, :C.P]
    a_kern, b_kern = C.out_kernel(kt, targets, z.shape[0])
    return [((ss.sum() - ss.trace()) / (C.P * (C.P - 1))).item(), ss[0, 1].item(), ss[30, 31].item(),
            hs.pow(2).mean().item(), a_kern, b_kern, torch.linalg.eigvalsh(kt)[0].item()]


def real(seed):
    torch.manual_seed(seed)
    net = Llama(C.BASE * w, C.DEPTH, vocab, C.P).double()
    with torch.no_grad():
        for name, p in net.named_parameters():
            if name == "tok.weight":
                p.normal_()
            elif p.dim() == 2:
                p.normal_(0, p.shape[1] ** -0.5)
        x = net.tok(torch.arange(C.T).reshape(2, C.P))
        for block in net.blocks:
            x = block(x)
        return stats(net.norm(x).reshape(C.T, -1).T)


def chain(seed):
    x = C.forward(w, torch.arange(C.T), torch.Generator().manual_seed(seed))
    return stats(C.rms_norm(x))


names = ["mean within-row offdiag", "K~[0,1]", "K~[30,31]", "mean cross^2", "A_out(K~)", "B_out(K~)", "lambda_min"]
r, c = (torch.tensor([f(s) for s in range(replicas)], dtype=torch.float64) for f in (real, chain))
for i, name in enumerate(names):
    se = (r[:, i].var() / replicas + c[:, i].var() / replicas).sqrt()
    print(f"{name:24s} real {r[:, i].mean():+.6e} (sd {r[:, i].std():.2e})  chain {c[:, i].mean():+.6e} "
          f"(sd {c[:, i].std():.2e})  z = {(r[:, i].mean() - c[:, i].mean()) / se:+.2f}")
