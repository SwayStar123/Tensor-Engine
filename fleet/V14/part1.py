"""Part 1: the alignment identity 1/P_eff(P) = (P + B_noise) / (r_s (P + B_simple)) on a small transformer.

python part1.py OUT_DIR   (writes part1.json, checkpoints and per-entry moments for part 2)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from common import Net, Source, T, capture, token_losses, train

OUT = Path(sys.argv[1])
CKPTS, SEEDS, BATCHES = (0, 200, 2000), (0, 1, 2), (4, 16, 64, 256, 1024)
N_S, N_A, N_B, CHUNK = 2048, 8192, 16384, 512


def seq_grads(net, layer, src, n):
    a, g = capture(net, layer, *src.sample(n))
    return a, g, torch.einsum("btm,btn->bmn", g, a) / T


def moments(n_units, s2, s2w, mean, sig):
    """Unbiased s, q, tr C, tr(Sigma C) from a mean gradient and mean squared norms over n_units independent units."""
    m2, m2w = (mean ** 2).sum().item(), ((mean @ sig) * mean).sum().item()
    tr_c, tr_sc = (s2 - m2) * n_units / (n_units - 1), (s2w - m2w) * n_units / (n_units - 1)
    return m2 - tr_c / n_units, m2w - tr_sc / n_units, tr_c, tr_sc


def predict(s, q, tr_c, tr_sc, n, p):
    return (q + tr_sc / p) / (n * (s + tr_c / p))


def measure(net, layer, src):
    n = layer.in_features
    a, _, _ = seq_grads(net, layer, src, N_S)
    sig = torch.einsum("btn,btk->nk", a, a) / (a.shape[0] * T)
    sig *= n / sig.trace()
    # pool A, in chunks (the jackknife blocks)
    chunks = []
    tok = np.zeros(4)   # E|g|^2|x|^2, E|g|^2 x Sigma x, E|g|^2, E|x|^2 over tokens
    sq = torch.zeros(layer.out_features, n, dtype=torch.double)
    for _ in range(N_A // CHUNK):
        a, g, G = seq_grads(net, layer, src, CHUNK)
        g2, x2, xsx = (g ** 2).sum(-1), (a ** 2).sum(-1), ((a @ sig) * a).sum(-1)
        tok += [(g2 * x2).mean().item(), (g2 * xsx).mean().item(), g2.mean().item(), x2.mean().item()]
        sq += (G ** 2).mean(0)
        chunks.append((G.mean(0), (G ** 2).sum((1, 2)).mean().item(), ((G @ sig) * G).sum((1, 2)).mean().item()))
    tok /= len(chunks)
    k = len(chunks)

    def from_chunks(idx):
        mean = sum(chunks[i][0] for i in idx) / len(idx)
        s2, s2w = (sum(chunks[i][j] for i in idx) / len(idx) for j in (1, 2))
        return moments(len(idx) * CHUNK, s2, s2w, mean, sig), mean

    (s, q, tr_c, tr_sc), mean = from_chunks(range(k))
    jack = [from_chunks([i for i in range(k) if i != j])[0] for j in range(k)]
    tr_c_tok, tr_sc_tok = tok[0] - s, tok[1] - q   # per-use covariance traces (uses treated as the unit)
    # pool B: direct batch-mean gradients
    stats = {b: [] for b in BATCHES}
    for _ in range(N_B // 1024):
        _, _, G = seq_grads(net, layer, src, 1024)
        for b in BATCHES:
            Gb = G.view(1024 // b, b, *G.shape[1:]).mean(1)
            S = Gb.sign()
            stats[b].append(torch.stack([(Gb ** 2).sum((1, 2)), ((Gb @ sig) * Gb).sum((1, 2)),
                                         ((S @ sig) * S).sum((1, 2)) / (n * (S ** 2).sum((1, 2)))], 1))
    rows = []
    for b in BATCHES:
        st = torch.cat(stats[b]).numpy()
        nb = len(st)
        direct = st[:, 1].mean() / (n * st[:, 0].mean())
        infl = (st[:, 1] - st[:, 1].mean()) / st[:, 1].mean() - (st[:, 0] - st[:, 0].mean()) / st[:, 0].mean()
        se_direct = direct * infl.std(ddof=1) / np.sqrt(nb)
        pred = predict(s, q, tr_c, tr_sc, n, b)
        pj = np.array([predict(*m, n, b) for m in jack])
        se_pred = np.sqrt((k - 1) / k * ((pj - pj.mean()) ** 2).sum())
        rel = pred / direct - 1
        se_rel = np.hypot(se_pred / pred, se_direct / direct)
        rows.append(dict(B=b, batches=nb, pred=pred, direct=direct, rel=rel, se_rel=se_rel,
                         passed=bool(abs(rel) <= max(3 * se_rel, 0.02)),
                         mean_of_ratios=float((st[:, 1] / (n * st[:, 0])).mean()),
                         pred_token_units=predict(s, q, tr_c_tok, tr_sc_tok, n, b * T),
                         sign_alignment=float(st[:, 2].mean())))
    r_s = n * s / q
    out = dict(n=n, m=layer.out_features, s=s, q=q, tr_C=tr_c, tr_SigmaC=tr_sc, r_s=r_s,
               B_simple=tr_c / s, B_noise=tr_sc / q, R=(tr_sc / q) / (tr_c / s),
               B_simple_tok=tr_c_tok / s, B_noise_tok=tr_sc_tok / q,
               bound_seq=bool(r_s <= 1 + tr_c / s), bound_tok=bool(r_s <= 1 + tr_c_tok / s),
               bound_premise_ratio=tok[0] / (n * tok[2]), mean_x2_over_n=tok[3] / n,
               s_jack_se=float(np.sqrt((k - 1) / k * ((np.array([m[0] for m in jack]) - s) ** 2).sum())), rows=rows)
    diag_c = (sq / k - mean ** 2) * N_A / (N_A - 1)
    return out, mean, diag_c, sig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    results = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net, src, done = Net(), Source(seed), 0
        for ck in CKPTS:
            train(net, src, ck - done)
            done = ck
            x, y = src.sample(2048)
            with torch.no_grad():
                loss = token_losses(net, x, y).mean().item()
            torch.save(net.state_dict(), OUT / f"ckpt_s{seed}_k{ck}.pt")
            for name in ("fc1", "fc2"):
                out, mean, diag_c, sig = measure(net, getattr(net.blocks[1], name), src)
                torch.save(dict(gbar=mean, diag_c=diag_c, sigma=sig), OUT / f"mom_s{seed}_k{ck}_{name}.pt")
                out.update(seed=seed, step=ck, matrix=name, loss=loss)
                results.append(out)
                print(seed, ck, name, f"loss {loss:.3f} r_s {out['r_s']:.2f} Bs {out['B_simple']:.1f} Bn "
                      f"{out['B_noise']:.1f} R {out['R']:.3f} bound seq/tok {out['bound_seq']}/{out['bound_tok']} | "
                      + " ".join(f"{r['B']}:{r['rel']:+.3f}({r['se_rel']:.3f}){'' if r['passed'] else '!'}"
                                 for r in out["rows"]), flush=True)
            (OUT / "part1.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
