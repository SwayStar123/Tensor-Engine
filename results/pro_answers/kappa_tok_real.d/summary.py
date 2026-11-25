"""Summaries of run_*.pt: per batch a, b, kappa, a_real, the held rows' spread (se of the batch mean over its held
rows; kappa's by the delta method), coincidence counts, time, memory."""
import glob, sys, torch
runs = {f: torch.load(f, weights_only=False) for f in sorted(glob.glob("/home/user/wt-tok/results/pro_answers/kappa_tok_real.d/run_*.pt"))}
for f, r in runs.items():
    pr = torch.tensor(r.get("per_row", [(r["a"], r["b"])]), dtype=torch.float64)
    h = len(pr)
    se = pr.std(0) / h ** .5 if h > 1 else torch.full((2,), float("nan"))
    rel = pr[:, 1] / pr[:, 1].mean() - pr[:, 0] / pr[:, 0].mean()        # delta method for the ratio of means
    kse = float(rel.std() / h ** .5) if h > 1 else float("nan")
    print(f"{f.split('/')[-1]}: a {r['a']:.5g} (held-row se {se[0] / r['a']:.1%}) b {r['b']:.5g} ({se[1] / r['b']:.1%}) "
          f"kappa {r['kappa']:.5g} (+- {kse:.1%}) a_real {r['a_real']:.5g} kappa_real {r['b'] / r['a_real']:.5g} | ids {r['coincident_ids']}"
          f" held pos {r['coincident_held_positions']} step occ {r['step_occurrences']} | "
          + " ".join(f"{k} {v:.0f}s" for k, v in r["time"].items()) + f" | rss {r['max_rss_gb']:.2f} GB")
