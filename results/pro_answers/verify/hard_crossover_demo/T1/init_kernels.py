"""The dense Llama as constructed (repo class, read-only import), at init: per matrix, the diagnosis' split-half
P_eff estimate, the directly measured sign-step action A^2 (-> P_eff_direct), and Gram / cotangent summaries.
The head's logits are formed in chunks (memory).

    python init_kernels.py ZIPF_S BATCHES SEED OUT.json [WIDTH SEQ VOCAB TARGETS]
TARGETS: "unigram" (independent draws from the id law) or "uniform".
"""
import json
import math
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/user/Tensor-Engine")
from experiments.models.llama import Llama  # noqa: E402

ROWS = 256


def zipf(s, V):
    w = np.arange(1, V + 1, dtype=np.float64) ** -s
    return w / w.sum()


def split_half(X, D, gen):
    half = torch.randperm(X.shape[1], generator=gen)
    a, b = X[:, half[: len(half) // 2]], X[:, half[len(half) // 2:]]
    s = float(X.pow(2).mean())
    S1D, S2D, SD = a @ (a.T @ D) / a.shape[1], b @ (b.T @ D) / b.shape[1], X @ (X.T @ D) / X.shape[1]
    w = (D * SD).sum(0)
    return s, float(((S1D * S2D).sum(0) / w).mean()) / (X.shape[0] * s)


def direct(X, D):
    """A^2 = ||sign(D'X) X'||^2 / (m P), and the P_eff the law would need to give it."""
    n = X.shape[1]
    U = torch.sign(D.T @ X)
    a2 = float((U @ X.T).pow(2).mean())
    s = float(X.pow(2).mean())
    excess = a2 / (n * s) - 1
    return a2, (excess / ((2 / math.pi) * (n - 1)))


def gram_summary(X, batch, seq):
    """Mean Gram entries: diagonal, same-sequence off-diagonal, cross-sequence; and 1'S1/P, 1'S^2 1 / 1'S1."""
    n, P = X.shape[1], X.shape[0]
    s = float(X.pow(2).mean())
    tot = X.sum(0)
    one_S_one = float(tot.pow(2).sum()) / n
    seq_sums = X.view(batch, seq, n).sum(1)
    within = (float(seq_sums.pow(2).sum()) / n - P * s) / (batch * seq * (seq - 1))
    cross = (one_S_one - float(seq_sums.pow(2).sum()) / n) / (P * (P - seq)) if batch > 1 else float("nan")
    S1 = X @ tot / n
    return dict(s=s, within=within, cross=cross, one_S_one=one_S_one / P, shared_R=float(S1.pow(2).sum()) / one_S_one)


def main(zs, batches, seed, out, width=256, seq=1024, vocab=50304, targets="unigram"):
    p = zipf(zs, vocab)
    cdf = np.cumsum(p)
    rows = []
    for batch in batches:
        torch.manual_seed(seed * 100 + batch)
        rng = np.random.default_rng(seed * 100 + batch)
        gen = torch.Generator().manual_seed(seed)
        model = Llama(width=width, depth=4, vocab=vocab, seq=seq)
        seen = {}

        def record(name):
            def hook(module, inputs, output):
                output.retain_grad()
                seen[name] = (inputs[0], output)
            return hook
        hooks = [m.register_forward_hook(record(name)) for name, m in model.named_modules()
                 if isinstance(m, torch.nn.Linear) and name != "out"]
        P = batch * seq
        ids = np.minimum(np.searchsorted(cdf, rng.random(P)), vocab - 1)
        tg = (np.minimum(np.searchsorted(cdf, rng.random(P)), vocab - 1) if targets == "unigram"
              else rng.integers(0, vocab, P))
        x = model.tok(torch.from_numpy(ids).view(batch, seq))
        for block in model.blocks:
            x = block(x)
        xh = model.norm(x)
        Xh = xh.detach().reshape(P, width)
        W = model.out.weight.detach()
        pick = torch.randperm(vocab, generator=gen)[:ROWS]
        delta, Dhead = torch.empty(P, width), torch.empty(P, ROWS)
        tgt = torch.from_numpy(tg)
        present = torch.zeros(vocab, dtype=torch.bool)
        present[tgt] = True
        for lo in range(0, P, 512):
            hi = min(P, lo + 512)
            d = torch.softmax(Xh[lo:hi] @ W.T, -1)
            d[torch.arange(hi - lo), tgt[lo:hi]] -= 1
            delta[lo:hi] = d @ W / P
            Dhead[lo:hi] = d[:, pick] / P
        xh.backward(delta.view(batch, seq, width))
        for hook in hooks:
            hook.remove()
        mats = {name: (xi.detach().reshape(P, -1).double(), y.grad.reshape(P, -1).double())
                for name, (xi, y) in seen.items()}
        mats["out"] = (Xh.double(), Dhead.double())
        for name, (X, Dfull) in mats.items():
            sel = torch.randperm(Dfull.shape[1], generator=gen)[:ROWS]
            D = Dfull[:, sel]
            s, inv = split_half(X, D, gen)
            a2, inv_direct = direct(X, Dfull)
            mean_share = float((Dfull.mean(0).pow(2) / Dfull.pow(2).mean(0)).mean())
            row = dict(zipf=zs, targets=targets, width=width, seq=seq, vocab=vocab, batch=batch, seed=seed, name=name,
                       n=X.shape[1], m=Dfull.shape[1], inv_p=inv, a2=a2, inv_direct=inv_direct,
                       cot_mean_share=mean_share, **gram_summary(X, batch, seq))
            if name == "out":
                pres = present[pick]
                row["present_frac"] = float(pres.float().mean())
                for label, mask in (("absent", ~pres), ("present", pres)):
                    if mask.any():
                        row[f"inv_p_{label}"] = split_half(X, D[:, mask], gen)[1]
                        row[f"inv_direct_{label}"] = direct(X, D[:, mask])[1]
            rows.append(row)
        print(zs, batch, flush=True)
        json.dump(rows, open(out, "w"))
        del model, mats, seen


if __name__ == "__main__":
    a = sys.argv
    torch.set_num_threads(1)
    extra = a[5:]
    main(float(a[1]), [int(x) for x in a[2].split(",")], int(a[3]), a[4],
         *(int(x) for x in extra[:3]), *extra[3:4])
