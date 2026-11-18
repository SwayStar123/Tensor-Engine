"""Data + graph statistics for model (Q) on the Llama skeleton, no training: the Adam-preconditioned Gauss-Newton
tangent kernel on N sketched token rows, its eigendecomposition, the target residual's projection (mu) and the
per-sequence gradient noise per mode (nu), for the whole network and per parameter group.

Row r = (sequence, position) with a Gaussian sketch z_r: output s_r = z_r . A_r^T logits_r, where A A^T = diag(p) - p p^T
(A^T l = sqrt(p) (l - p.l)); residual e_r = z_r . (p - target) / sqrt(p). E_z of 1/2N |s + e|^2 is the CE's quadratic
model at the current state, so its kernel spectrum and residual masses are an unbiased Monte Carlo of the GGN's.
"""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from llama import Llama
from source import SEQ, VOCAB, Source

ARCHS = {"dense": ("attention",), "gdn": ("gdn", "gdn", "gdn", "attention"), "kda": ("kda", "kda", "kda", "attention")}
WIDTH, DEPTH, HEAD_DIM = 64, 4, 16


def build(arch: str, seed: int):
    torch.manual_seed(seed)
    return Llama(WIDTH, DEPTH, VOCAB, SEQ, head_dim=HEAD_DIM, mixers=ARCHS[arch], fast=True)


def group_of(name: str):
    """Structural role of a parameter in this skeleton (research script; the engine derives roles from the graph)."""
    if name.startswith("tok."):
        return "embed"
    if name.startswith("out."):
        return "head"
    if "norm" in name:
        return "gains"
    if ".mlp.w2" in name:
        return "mlp_out"
    if ".mlp." in name:
        return "mlp_in"
    if ".mixer.wo" in name:
        return "mix_out"
    if any(f".mixer.{k}." in name for k in ("wq", "wk", "wv")):
        return "mix_qkv"
    return "mix_gates"           # delta mixers' convs, beta / decay / output-gate projections, decay bias


def loss_fn(net, x):
    return F.cross_entropy(net(x[:, :-1]).reshape(-1, VOCAB), x[:, 1:].reshape(-1))


def flat_grad(params, loss):
    return torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss, params)])


def statistics(net, src: Source, n_seq: int, n_noise: int, batch: int, adam_state=None, data_seed: int = 0):
    """Kernel K (N x N), C = Phi~ G~^T (N x n_noise), residuals and group slices; Phi~ = Phi P^1/2."""
    named = sorted(net.named_parameters(), key=lambda kv: group_of(kv[0]))    # each group one contiguous slice
    params = [p for _, p in named]
    names = [n for n, _ in named]
    sizes = [p.numel() for p in params]
    rng = np.random.default_rng(10_000 + data_seed)
    noise_x = src.sample(n_noise, np.random.default_rng(20_000 + data_seed))
    g = torch.stack([flat_grad(params, loss_fn(net, noise_x[i : i + 1])) for i in range(n_noise)])
    if adam_state is None:
        v = g.mean(0) ** 2 + g.var(0) / batch
    else:          # Adam's v-hat, stored in net.parameters() order
        order = {id(p): i for i, p in enumerate(net.parameters())}
        chunks = adam_state.split([p.numel() for p in net.parameters()])
        v = torch.cat([chunks[order[id(p)]] for p in params])
    half = (v.sqrt() + 1e-8).rsqrt()
    g_t = g * half
    kx = src.sample(n_seq, rng)
    target = src.conditional(kx).float()
    rows, e_or, e_ob = [], [], []
    for i in range(n_seq):
        logits = net(kx[i : i + 1, :-1])[0]
        p = logits.softmax(-1).detach()
        z = torch.from_numpy(rng.standard_normal((SEQ, VOCAB))).float()
        sp = p.sqrt()
        s = (z * sp * (logits - (p * logits).sum(-1, keepdim=True))).sum(-1)
        onehot = F.one_hot(kx[i, 1:], VOCAB).float()
        e_or.append((z * (p - target[i]) / sp).sum(-1))
        e_ob.append((z * (p - onehot) / sp).sum(-1))
        for t in range(SEQ):
            gr = torch.autograd.grad(s[t], params, retain_graph=t < SEQ - 1)
            rows.append(torch.cat([a.reshape(-1) for a in gr]) * half)
    phi = torch.stack(rows)
    del rows
    n = phi.shape[0]
    groups = {}
    offset = 0
    for name, size in zip(names, sizes):
        groups.setdefault(group_of(name), []).append((offset, offset + size))
        offset += size
    kernels, cross = {}, {}
    for gname, spans in groups.items():
        a, b = spans[0][0], spans[-1][1]
        pg = phi[:, a:b]
        kernels[gname] = (pg @ pg.T).double() / n
        cross[gname] = (pg @ g_t[:, a:b].T).double()
    return dict(kernels=kernels, cross=cross, e_oracle=torch.cat(e_or).double(), e_observed=torch.cat(e_ob).double(),
                sizes={k: int(sum(b - a for a, b in v)) for k, v in groups.items()})


def modes(kernel: torch.Tensor, cross: torch.Tensor, residuals: dict):
    """Eigenvalues, mu per residual, nu: lam_i, (v_i.e)^2/2N, Var_n(v_i^T C_n / sqrt(N lam_i))."""
    n = kernel.shape[0]
    lam, vec = torch.linalg.eigh(kernel)
    lam = lam.clamp(min=0)
    out = {"lam": lam.numpy()}
    for key, e in residuals.items():
        out["mu_" + key] = ((vec.T @ e) ** 2 / (2 * n)).numpy()
    proj = (vec.T @ cross) / torch.sqrt(n * lam.clamp(min=1e-30))[:, None]
    out["nu"] = torch.where(lam > 1e-12 * lam.max(), proj.var(1), torch.zeros_like(lam)).numpy()
    return out


def proxy_step(net, src: Source, lr: float, n_noise: int, batch: int, seed: int):
    """Theory-only proxy: one frozen-preconditioner step theta -= lr gbar / (sqrt(v) + eps) at the predicted lr, with
    gbar, v = gbar^2 + Var/B from fresh per-sequence gradients (no optimizer run)."""
    params = list(net.parameters())
    x = src.sample(n_noise, np.random.default_rng(30_000 + seed))
    g = torch.stack([flat_grad(params, loss_fn(net, x[i : i + 1])) for i in range(n_noise)])
    step = lr * g.mean(0) / ((g.mean(0) ** 2 + g.var(0) / batch).sqrt() + 1e-8)
    with torch.no_grad():
        for p, d in zip(params, step.split([p.numel() for p in params])):
            p -= d.view_as(p)


def run(arch: str, seed: int, n_seq: int, n_noise: int, batch: int, out: str, state_path: str | None = None,
        threads: int = 4, proxy_lr: float | None = None, adam_v: bool = False):
    t0 = time.time()
    torch.set_num_threads(threads)
    net = build(arch, seed)
    adam_state = None
    if state_path:
        ckpt = torch.load(state_path)
        net.load_state_dict(ckpt["model"])
        adam_state = ckpt["v"] if adam_v else None
    src = Source()
    if proxy_lr:
        proxy_step(net, src, proxy_lr, n_noise, batch, seed)
    st = statistics(net, src, n_seq, n_noise, batch, adam_state, data_seed=seed)
    res = {"oracle": st["e_oracle"], "observed": st["e_observed"]}
    save = {}
    total_k = sum(st["kernels"].values())
    total_c = sum(st["cross"].values())
    for gname, k in st["kernels"].items():
        for key, val in modes(k, st["cross"][gname], res).items():
            save[f"{gname}/{key}"] = val
    for key, val in modes(total_k, total_c, res).items():
        save[f"all/{key}"] = val
    save["all/K"] = total_k.float().numpy()
    save["all/C"] = total_c.float().numpy()
    save["e_oracle"] = st["e_oracle"].numpy()
    save["e_observed"] = st["e_observed"].numpy()
    save["groups"] = np.array(sorted(st["kernels"]))
    save["sizes"] = np.array([st["sizes"][g] for g in sorted(st["kernels"])])
    np.savez_compressed(out, **save)
    print(f"{arch} seed {seed} N={n_seq * SEQ}: {time.time() - t0:.0f}s, "
          f"risk(oracle) {0.5 * float((st['e_oracle'] ** 2).mean()):.3f}, "
          f"risk(observed) {0.5 * float((st['e_observed'] ** 2).mean()):.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arch", choices=ARCHS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-seq", type=int, default=128)
    ap.add_argument("--n-noise", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--state", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--proxy-lr", type=float, default=None)
    ap.add_argument("--adam-v", action="store_true", help="precondition with the checkpoint's Adam v-hat")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a.arch, a.seed, a.n_seq, a.n_noise, a.batch, a.out, a.state, a.threads, a.proxy_lr, a.adam_v)
