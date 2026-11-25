"""Question (a)/(b) and claim 6: (i) within-cell heterogeneity of a along n_tgt (held target among step targets) and
position, and kappa post-stratified on (n_bg, n_in, n_tgt) with weights from an independent real-window sampler;
(ii) bias of the ratio at small batch counts by subsampling; (iii) the held-frequency noise of the plain estimator
predicted from the sampler's per-batch cell frequencies (no run data in the variance)."""
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from estimator import D, K, POS, ROWS, SEEDS, BG, IN, cell, jack, stratified, plain  # noqa: E402

TG = IN                     # n_tgt bins = n_in bins
KEYS = ("a_out", "b_out", "a_norm", "b_norm")


def cell3(n_bg, n_in, n_tgt):
    return cell(n_bg, n_in) * 6 + np.searchsorted(TG, n_tgt, side="right") - 1


def sampler(stream, batches):
    out2, out3 = np.zeros((batches, 36)), np.zeros((batches, 216))
    for b in range(batches):
        gen = torch.Generator().manual_seed(700000 + b)
        starts = torch.randint(0, len(stream) - POS - 1, (2 * ROWS,), generator=gen)
        win = stream[starts[:, None] + torch.arange(POS + 1)].numpy()
        i_s, t_s, i_h, t_h = win[:ROWS, :-1].ravel(), win[:ROWS, 1:].ravel(), win[ROWS:, :-1].ravel(), win[ROWS:, 1:].ravel()
        pk, pc = np.unique(i_s * K + t_s, return_counts=True)
        key = i_h * K + t_h
        at = np.clip(np.searchsorted(pk, key), 0, len(pk) - 1)
        n_bg = np.where(pk[at] == key, pc[at], 0)
        n_in, n_t = np.bincount(i_s, minlength=K)[i_h], np.bincount(t_s, minlength=K)[t_h]
        out2[b] = np.bincount(cell(n_bg, n_in), minlength=36) / len(key)
        out3[b] = np.bincount(cell3(n_bg, n_in, n_t), minlength=216) / len(key)
    return out2, out3


def stratified3(bs, w3, key):
    """Post-stratified on the 3-D cells; an empty weighted 3-D cell's weight goes to the pooled 2-D cell mean."""
    vals = np.concatenate([b[key] for b in bs])
    c3 = np.concatenate([b["cell3"] for b in bs])
    n3, t3 = np.bincount(c3, minlength=216), np.bincount(c3, weights=vals, minlength=216)
    n2, t2 = n3.reshape(36, 6).sum(1), t3.reshape(36, 6).sum(1)
    m2 = np.repeat(np.where(n2 > 0, t2 / np.maximum(n2, 1), 0), 6)
    m3 = np.where(n3 > 0, t3 / np.maximum(n3, 1), m2)
    return float((w3 * m3).sum())


def main(batches):
    stream = torch.from_numpy(np.load(D / "data" / "stream.npy").astype(np.int64))
    f2, f3 = sampler(stream, batches)
    w2, w3 = f2.mean(0), f3.mean(0)
    bs = []
    for seed in SEEDS:
        z = dict(np.load(D / "runs" / "text" / f"batch_{seed}.npz"))
        z["b_norm"] = z["b_norm_coh"] + z["b_perp"]
        z["cell"] = cell(z["n_bg"], z["count"])
        z["cell3"] = cell3(z["n_bg"], z["count"], z["n_tgt"])
        bs.append(z)
    # (i) heterogeneity: share of within-2D-cell variance of a explained by n_tgt bin, and by position
    for key in ("a_out", "a_norm"):
        v = np.concatenate([b[key] for b in bs])
        c2, c3 = np.concatenate([b["cell"] for b in bs]), np.concatenate([b["cell3"] for b in bs])
        cp = c2 * 32 + np.concatenate([b["pos"] for b in bs])

        def within(lab):
            n, t = np.bincount(lab), np.bincount(lab, weights=v)
            return ((v - (t / np.maximum(n, 1))[lab]) ** 2).mean()
        base = within(c2)
        print(f"{key}: within-(n_bg,n_in) variance explained by n_tgt bin {1 - within(c3) / base:.3f}, "
              f"by position {1 - within(cp) / base:.3f}")
        nt = np.concatenate([b["n_tgt"] for b in bs])
        row0 = c2 // 6 == 0
        print(f"   n_bg=0 cells: mean {key} with n_tgt=0 {v[row0 & (nt == 0)].mean():.4g}, n_tgt>=1 "
              f"{v[row0 & (nt > 0)].mean():.4g}")
    for role in ("out", "norm"):
        f2r = lambda b: stratified(b, w2, f"b_{role}")[0] / stratified(b, w2, f"a_{role}")[0]
        f3r = lambda b: stratified3(b, w3, f"b_{role}") / stratified3(b, w3, f"a_{role}")
        v2, se2, bias2 = jack(bs, f2r)
        v3, se3, bias3 = jack(bs, f3r)
        dv, dse, _ = jack(bs, lambda b: f3r(b) - f2r(b))
        print(f"kappa_{role}: 2-D (resampled weights) {v2:.4f} ± {se2:.4f}; 3-D {v3:.4f} ± {se3:.4f}; "
              f"3-D - 2-D {dv:+.4f} ± {dse:.4f}")
        # (ii) bias by subsampling: mean of the estimator over all-but-random subsets of size m
        rng = np.random.default_rng(1)
        for m in (5, 7, 10):
            vals = [f2r([bs[i] for i in rng.choice(len(bs), m, replace=False)]) for _ in range(400)]
            print(f"   subsets of {m}: mean {np.mean(vals):.4f} (full {v2:.4f}; diff {np.mean(vals) - v2:+.4f}"
                  f" ± {np.std(vals) / math.sqrt(400):.4f} MC)")
        # (iii) plain's held-frequency noise predicted from the sampler: per-batch sum_s f_s m_s, a and b jointly
        m = {k: np.array([np.concatenate([b[k] for b in bs])[np.concatenate([b["cell"] for b in bs]) == j].mean()
                          if (np.concatenate([b["cell"] for b in bs]) == j).any() else 0 for j in range(36)])
             for k in (f"a_{role}", f"b_{role}")}
        a_, b_ = f2 @ m[f"a_{role}"], f2 @ m[f"b_{role}"]
        kap = b_.mean() / a_.mean()
        d = kap * (b_ / b_.mean() - a_ / a_.mean())
        pred = d.std() / math.sqrt(len(bs))
        obs = np.mean([z["b_" + role].mean() for z in bs]) / np.mean([z["a_" + role].mean() for z in bs]) - v2
        print(f"   held-frequency noise of plain kappa_{role} at {len(bs)} batches (sampler): {pred:.4f}; plain - "
              f"stratified observed {obs:+.4f} ({obs / pred:+.2f} sigma)")
        fbar = np.array([np.mean([(z["cell"] == j).mean() for z in bs]) for j in range(36)])
        part = kap * ((fbar - w2) @ m[f"b_{role}"] / (w2 @ m[f"b_{role}"]) - (fbar - w2) @ m[f"a_{role}"] /
                      (w2 @ m[f"a_{role}"]))
        print(f"   of which the 21 batches' cell frequencies vs weights (cell means fixed): {part:+.4f}")


if __name__ == "__main__":
    main(int(sys.argv[1]))
