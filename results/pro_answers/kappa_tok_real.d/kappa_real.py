"""kappa_tok on real tokens pooled over batches (run_real_256x32_<seed>_<seed>_64_64_256.pt, one MC seed per batch):
kappa_real = mean b / mean a_real (held targets the actual next tokens: `DataLaw.stream`), the hybrid kappa_int (held
targets integrated over the unigram law) as a diagnostic. Per batch: the held-row se (delta method, where per-row a_real
is saved); pooled: the batch jackknife se."""
import glob, re, numpy as np, torch
HERE = "/home/user/wt-tok/results/pro_answers/kappa_tok_real.d"
runs = {}
for f in glob.glob(f"{HERE}/run_real_256x32_*_64_64_256.pt"):
    s, mc = map(int, re.search(r"256x32_(\d+)_(\d+)_", f).groups())
    if s == mc:
        runs[s] = torch.load(f, weights_only=False)


def ratio_se(num, den):
    rel = num / num.mean() - den / den.mean()
    return rel.std(ddof=1) / len(num) ** .5


rows = []
for s in sorted(runs):
    r = runs[s]
    pr = np.array(r["per_row"], dtype=float)
    se = ratio_se(pr[:, 1], pr[:, 2]) if pr.shape[1] > 2 else float("nan")
    rows.append((r["a_real"], r["a"], r["b"]))
    print(f"seed {s}: a_real {r['a_real']:.5g} a_int {r['a']:.5g} b {r['b']:.5g}  kappa_real {r['b'] / r['a_real']:.4g}"
          f" (held-row se {se:.1%})  kappa_int {r['b'] / r['a']:.4g}  {r['total_s'] / 60:.1f} min {r['max_rss_gb']:.2f} GB")
t = np.array(rows)
n = len(t)
for j, name in ((0, "kappa_real"), (1, "kappa_int (hybrid, diagnostic)")):
    k = t[:, 2].sum() / t[:, j].sum()
    jack = np.array([np.delete(t[:, 2], i).sum() / np.delete(t[:, j], i).sum() for i in range(n)])
    se = ((n - 1) / n * ((jack - jack.mean()) ** 2).sum()) ** .5
    per = t[:, 2] / t[:, j]
    print(f"{name}: pooled {k:.4g} +- {se:.2g} ({se / k:.1%}, batch jackknife, {n} batches); per-batch sd {per.std(ddof=1) / per.mean():.1%}")
