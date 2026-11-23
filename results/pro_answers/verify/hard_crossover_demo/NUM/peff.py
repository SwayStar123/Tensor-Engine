"""P_eff per matrix at the demo's proxy shape under a declared data law (extension of the diagnosis'
`release_shape.py`). Same model build, same split-half estimator, but:
- every output row is read (not a 256-row subset), via Z = X'D (n x m) and G = X'X:
  d'S d = |z|^2/n,  d'S1S2 d = z_a' G_ab z_b / (n_a n_b),  <s> = tr G / (T n);
- the head's logits and cross entropy are computed in position chunks (no T x V logits tensor), the head's cotangent
  g = (softmax - onehot)/T exactly as autograd's mean cross entropy gives it;
- the Gram-only count: the same estimator with the cotangents replaced by iid Gaussian columns;
- the head is also read target-weighted (rows weighted by target count) and as a ratio of sums.

    python peff.py VARIANT LAW B[,B..] SEED[,..] OUT.json [TOKENS.npy]
LAW: uniform | zipf1.0-next | zipf1.2-next | zipf1.0-unif | zipf1.2-unif | real-next | real-unif | real-shuf
"""
import json
import math
import sys

import numpy as np
import torch

from experiments.demos.predictions import proxy_config
from experiments.release import arms

WIDTH, SEQ, VOCAB = 256, 1024, 50304
NOISE = 512          # iid Gaussian cotangent columns for the Gram-only count
CHUNK = 512          # positions per head chunk
SUB = 256            # the diagnosis' random row subset, for the head's comparison


def zipf_p(s):
    p = np.arange(1, VOCAB + 1, dtype=np.float64) ** -s
    return p / p.sum()


def data(law, batch, rng, tokens):
    if law == "uniform":
        return rng.integers(0, VOCAB, (batch, SEQ)), rng.integers(0, VOCAB, (batch, SEQ))
    if law.startswith("zipf"):
        s, kind = law[4:].split("-")
        stream = rng.choice(VOCAB, size=(batch, SEQ + 1), p=zipf_p(float(s)))
        ids = stream[:, :SEQ]
        tgt = stream[:, 1:] if kind == "next" else rng.integers(0, VOCAB, (batch, SEQ))
        return ids, tgt
    starts = rng.integers(0, len(tokens) - SEQ - 1, batch)
    win = np.stack([tokens[a:a + SEQ + 1].astype(np.int64) for a in starts])
    ids, tgt = win[:, :SEQ], win[:, 1:]
    if law == "real-unif":
        tgt = rng.integers(0, VOCAB, (batch, SEQ))
    elif law == "real-shuf":
        tgt = rng.permutation(tgt.reshape(-1)).reshape(batch, SEQ)
    return ids, tgt


def token_stats(t):
    c = np.bincount(t.reshape(-1), minlength=VOCAB).astype(np.float64)
    P = c.sum()
    return dict(P=int(P), c2=float((c ** 2).sum() / P ** 2), c3=float((c ** 3).sum() / (P * (c ** 2).sum())),
                distinct=int((c > 0).sum()))


def readings(G, Z, half, n, T):
    """Per-row (d'S1S2d, d'Sd, d'S^2d) from G = X'X and Z = X'D (n x rows), all in float64."""
    a, b = half[: n // 2], half[n // 2:]
    na, nb = len(a), n - len(a)
    w = (Z * Z).sum(0) / n
    split = (Z[a] * (G[a][:, b] @ Z[b])).sum(0) / (na * nb)
    plug = (Z * (G @ Z)).sum(0) / n ** 2
    return split, w, plug


def summarise(split, w, plug, T, s, weights=None):
    keep = w > 0
    ratio = split[keep] / w[keep]
    pr = plug[keep] / w[keep]
    if weights is None:
        inv, invp = float(ratio.mean()), float(pr.mean())
    else:
        wt = weights[keep] / weights[keep].sum()
        inv, invp = float((ratio * wt).sum()), float((pr * wt).sum())
    return inv / (T * s), invp / (T * s), int((~keep).sum())


def main(variant, law, batches, seeds, out, tokens):
    cfg = proxy_config(variant)
    key = list(arms._engine_key(cfg))
    key[2], key[3] = VOCAB, SEQ
    build, _ = arms._builders(tuple(key))
    try:
        rows = json.load(open(out))
    except FileNotFoundError:
        rows = []
    done = {(r["seed"], r["batch"]) for r in rows}
    for seed in seeds:
        for batch in batches:
            if (seed, batch) in done:
                continue
            torch.manual_seed(seed)
            model = build(width=WIDTH)
            rng = np.random.default_rng([seed, batch, sum(map(ord, law))])
            ids_np, tgt_np = data(law, batch, rng, tokens)
            stats = dict(ids=token_stats(ids_np), targets=token_stats(tgt_np))
            ids, tgt = torch.from_numpy(ids_np), torch.from_numpy(tgt_np).reshape(-1)
            seen, calls = {}, {}

            def record(name):
                def hook(module, inputs, output):
                    output.retain_grad()
                    calls[name] = calls.get(name, 0) + 1
                    seen[name] = (inputs[0], output)
                return hook
            hooks = [m.register_forward_hook(record(name)) for name, m in model.named_modules()
                     if isinstance(m, torch.nn.Linear) and m is not model.out]
            x = model.tok(ids)
            for block in model.blocks:
                x = block(x)
            h = model.norm(x)
            for hk in hooks:
                hk.remove()
            assert all(v == 1 for v in calls.values()), calls
            Wout = model.out.weight.detach()
            H = h.detach().reshape(-1, WIDTH)
            T = H.shape[0]
            Zh = torch.zeros(WIDTH, VOCAB, dtype=torch.float64)
            dH = torch.empty_like(H)
            loss = 0.0
            for c0 in range(0, T, CHUNK):
                hc = H[c0:c0 + CHUNK]
                lg = hc @ Wout.T
                lp = torch.log_softmax(lg, -1)
                tc = tgt[c0:c0 + CHUNK]
                loss -= float(lp.gather(1, tc[:, None]).sum())
                g = lp.exp()
                g[torch.arange(len(tc)), tc] -= 1
                g /= T
                dH[c0:c0 + CHUNK] = g @ Wout
                Zh += hc.double().T @ g.double()
            h.backward(dH.reshape(h.shape))
            gen = torch.Generator().manual_seed(seed * 7919 + batch)
            out_rows = []

            def read(name, X, Z, extra=None):
                Xd = X.double()
                n = Xd.shape[1]
                G = Xd.T @ Xd
                s = float(G.diagonal().sum()) / (T * n)
                half = torch.randperm(n, generator=gen)
                sp, w, pl = readings(G, Z, half, n, T)
                inv, invplug, zero = summarise(sp, w, pl, T, s)
                xi = torch.randn(T, NOISE, generator=gen, dtype=torch.float64)
                nsp, nw, npl = readings(G, Xd.T @ xi, half, n, T)
                ginv, _, _ = summarise(nsp, nw, npl, T, s)
                row = dict(variant=variant, law=law, seed=seed, batch=batch, name=name, n=n, m=Z.shape[1], T=T,
                           s=s, inv_p=inv, inv_p_plugin=invplug, inv_p_gram=ginv, zero_rows=zero)
                if extra:
                    row.update(extra(sp, w, pl, s))
                out_rows.append(row)

            for name, (xin, y) in seen.items():
                X = xin.detach().reshape(-1, xin.shape[-1])
                D = y.grad.reshape(-1, y.shape[-1]).double()
                read(name, X, X.double().T @ D)

            counts = torch.from_numpy(np.bincount(tgt_np.reshape(-1), minlength=VOCAB)).double()
            sub = torch.randperm(VOCAB, generator=gen)[:SUB]

            def head_extra(sp, w, pl, s):
                ratio = sp / w
                return dict(inv_p_target=summarise(sp, w, pl, T, s, counts)[0],
                            inv_p_sum=float(sp.sum() / w.sum()) / (T * s),
                            inv_p_sub256=float(ratio[sub].mean()) / (T * s),
                            inv_p_untargeted=float(ratio[counts == 0].mean()) / (T * s),
                            inv_p_targeted=float(ratio[counts > 0].mean()) / (T * s))
            read("out", H, Zh, head_extra)
            for r in out_rows:
                r.update(stats=stats, loss=loss / T)
            rows += out_rows
            json.dump(rows, open(out, "w"))
            print(variant, law, seed, batch, f"loss {loss / T:.3f}",
                  " ".join(f"{r['name'].replace('blocks.', '')}:{1 / r['inv_p']:.0f}" for r in out_rows
                           if r["inv_p"] > 0 and (r["name"] == "out" or r["name"].startswith("blocks.0"))), flush=True)
            del model, seen, Zh, dH, h, x


if __name__ == "__main__":
    a = sys.argv
    torch.set_num_threads(2)
    tok = np.load(a[6], mmap_mode="r") if len(a) > 6 else None
    main(a[1], a[2], [int(x) for x in a[3].split(",")], [int(x) for x in a[4].split(",")], a[5], tok)
