"""A uniform-token B = 256 batch (run_real.py --uniform, 32 held rows) against the pattern library's B = 256 strata
(kappa_tok_jvp.d/strata_b256.log: E[a | m], E[b | m], m the held row's coincident positions): per held row the
library's stratum mean at its m, summed over the rows, against joint.ab's rows. Usage: check_uniform.py seed"""
import re, sys, torch
P, K, rows, held = 32, 50304, 256, 32
seed = int(sys.argv[1])
gen = torch.Generator().manual_seed(seed)
ids = torch.randint(0, K, (rows + held, P), generator=gen)
step = set(ids[:rows].reshape(-1).tolist())
m = [sum(v in step for v in r.tolist()) for r in ids[rows:]]
lib = {int(k): (float(a), float(b)) for k, a, b in re.findall(
    r"stratum m = +(\d+): P [\d.]+ +E\[a\|m\] ([\d.e+-]+)(?: \+- [\d.e+-]+)? +E\[b\|m\] ([\d.e+-]+)",
    open("/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d/strata_b256.log").read())}
run = torch.load(f"/home/user/wt-tok/results/pro_answers/kappa_tok_real.d/run_uniform_{rows}x{held}_{seed}_{seed}_64_64_256.pt",
                 weights_only=False)
pr = torch.tensor(run["per_row"], dtype=torch.float64)
pred = torch.tensor([lib[k] for k in m], dtype=torch.float64)
print("m per held row:", m)
for j, name in ((0, "a"), (1, "b")):
    ratio = pr[:, j].sum() / pred[:, j].sum()
    sel = pred[:, j] > 0
    r = pr[sel, j] / pred[sel, j]
    print(f"{name}: joint {pr[:, j].mean():.5g}  library strata at the rows' m {pred[:, j].mean():.5g}  ratio {ratio:.4f}"
          f"  (per-row ratio sd {r.std():.3f}, se of the mean {r.std() / sel.sum() ** .5:.3f})")
print(f"kappa: joint {pr[:, 1].mean() / pr[:, 0].mean():.5g}  library strata {pred[:, 1].mean() / pred[:, 0].mean():.5g}"
      f"  (library B = 256 law: 7.848e-3)")
