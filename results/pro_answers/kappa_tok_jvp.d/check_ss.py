"""Library consistency: Pi^SS of a pattern depends on the step position t only (the step row's own marginal), so two
patterns (a1, t), (a2, t) give the same ss up to Monte Carlo: relative differences of sum(ss) and max|diff|."""
import sys, torch
sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d")
from strata import library
by_t = {}
for a, entries in library().items():
    for t, hs, ss in entries:
        by_t.setdefault(t, []).append((a, ss))
rel = []
for t, lst in sorted(by_t.items()):
    for (a1, s1), (a2, s2) in zip(lst, lst[1:]):
        rel.append(float((s1 - s2).abs().max() / s1.abs().max()))
        print(f"t {t:2d}: a' {a1:2d} vs {a2:2d}: sum ss {s1.sum():.5f} vs {s2.sum():.5f}, max|diff|/max {rel[-1]:.2e}")
print("pairs", len(rel), "median rel", sorted(rel)[len(rel) // 2], "max", max(rel))
