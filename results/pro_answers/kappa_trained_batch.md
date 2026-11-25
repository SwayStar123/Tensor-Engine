# κ of arm (d)'s forward roles at the trained batch: exact strata, limit-direct Gram, dense proxy

Scripts, logs and per-batch outputs are in `results/pro_answers/kappa_trained_batch.d/`. Checkout `3f12b2d`. Labels:
**P** proved, or exact up to float rounding; **N** numerical, meaning Monte Carlo or quadrature, with its error
source named; **H** heuristic. Units are the engine's (`tp.kappa`: base lr 1, c the base constant, Λ = lr·n = 256 for
`out.weight`, η = lr·n·σ_W = 9.237 for `norm.weight`).

Setting: the dense proxy (width 256, depth 4, GQA 4:1, QK-norm, RoPE, SwiGLU 704) at the trained run's eps 1e-8 and
weight decay 0.1. The init is the engine's `Traced.base_values` (`base_50304.json`). Its hidden variances are within
0.5% of 1/(3 fan_in): they are a draw's empirical std, not the law's. K = 50304. Step batch B = 256 rows × P = 32
positions (N = 8192), held batch 256 × 32. The data law is the engine's `DataLaw.from_counts`: ids and targets i.i.d.
from the measured unigram law of 41.4M FineWeb-Edu sample-100BT train-split GPT-2 tokens (8 shards × 5 row groups,
`fetch_tokens.py`). Held targets are integrated as in `_Classes.gain`.

## 1. What is exact, what is estimated

| piece | status |
|---|---|
| K_0 = s_tok [id_a = id_b] over all 16384 tokens | P |
| Normaliser (both RMSNorm eps), MLP kernel g(c) = f_mlp c S(c) by its Mehler series at the trained variance (60 terms, tail 1e-16) | P |
| Attention kernel E[A C A^T]: joint Gaussian (q, k) over all step rows. Each held row is drawn conditionally on the step draw, which is exact in law: a block (r, r') depends only on rows r and r' | N: 64 draws (one head of a fresh group) per layer and batch |
| out.weight: X_ac = Λ√(2/π)[(1−r_R)ρ_a(1_S) − (1−r_c)ρ_a(l_c)] (Prop F corrected), a and b closed forms, Adam eps exact by Lemma E (r(t) by quadrature) | P given the Gram |
| norm.weight a: Stein form E ζ_a F(M) = Σ_j Cov(ζ_a, M_j) E ∂_j F, M = (m_C, M_R) a (D+1)-dim Gaussian (D ≈ 3400) | identity P; E over M is N (4000 draws, unbiased; half-split spread reported per batch) |
| norm.weight b = b_coh + b_perp, b_perp = ((K−1−D)/K) vn (1 − δ_ε + λ²) K~_aa (`tp.kappa._perp` at the proxy shape) | P, except δ_ε (≤ 4e-4) evaluated at the median draw: H, ≤ 1e-5 relative |
| Stratum weights P(n) of a held token by its id's count n among the 8192 step ids (finite enumeration) | P given the law; the law's sampling error is a delete-one-shard jackknife, se ≤ 4e-4 absolute (`strata.log`) |
| The average over the full id pattern and step targets (8192 positions) and over held rows | N: Monte Carlo over batches drawn from the law; this is the non-enumerable part |

Recursion Monte Carlo per batch, all N: two independent recursions of one batch (H = 32 held rows) differ by 0.15%
(a_out 19.245 / 19.274, b_out 105.35 / 105.52). With 256 draws per layer the values are 19.263 and 105.49, between
the two. So there is no visible O(1/samples) bias at 0.1% (`runs/h32_*`). The norm role's M-average spreads by about
1% per batch (half-split), unbiased, and averages out over batches. Smaller items: float32 attention arithmetic,
Cholesky jitter ≤ 1e-11 on the distinct-prefix step Gram, and a_norm's eps factor, which is omitted (≤ 4e-5 relative,
Lemma E bound at the largest draw).

## 2. Exact strata (`strata.py`, `strata.json`)

The measured law gives P(held id absent from 256×32) = **0.31501 ± 2e-4**; Zipf gave 0.323. At 256×1024 it is
**0.03979** (Zipf 0.054). Σp² = 0.00767. Weights at N = 8192, with bins [lo, hi):

| n (count of the held id among 8192 step ids) | 0 | 1 | 2 | 3–4 | 5–8 | 9–16 | 17–32 | 33–64 | 65–128 | 129–256 | 257–512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P(n) (P; jackknife se ≤ 4e-4) | 0.31501 | 0.10864 | 0.05600 | 0.05750 | 0.05107 | 0.04842 | 0.05696 | 0.05341 | 0.04679 | 0.08888 | 0.11731 |
| E[a_out \| n] (N) | 5.43 | 5.66 | 5.90 | 6.10 | 6.78 | 7.97 | 10.76 | 14.76 | 26.65 | 43.12 | 74.49 |
| contribution to a_out | 1.71 | 0.61 | 0.33 | 0.35 | 0.35 | 0.39 | 0.61 | 0.79 | 1.25 | 3.83 | 8.74 |
| contribution to b_out | 1.12 | 0.44 | 0.26 | 0.30 | 0.36 | 0.50 | 1.04 | 1.74 | 4.52 | 19.74 | 69.67 |
| contribution to a_norm (×1e-3) | 3.01 | 1.08 | 0.58 | 0.62 | 0.61 | 0.68 | 1.10 | 1.41 | 2.15 | 6.75 | 15.14 |

b_norm is the same per stratum (0.3137): it is b_perp-dominated. The 21% of held tokens whose id appears more than
128 times (the ~20 most frequent ids) carry 66% of a_out and 90% of b_out. The bulk is coincidence, as expected at
the trained batch.

The functional of a held token depends on more than its own count. It also depends on its context's coincidences:
K~_aS is supported on step tokens at or after any coincidence of the held prefix. The stratum "absent" (31.5%) still
carries a_out ≈ 5.5 per token from context coincidences and from the common part of K~. It is not a zero stratum,
unlike Theorem Z's row-level zero at B = 1. The step targets at the coincident positions and the denominators
l_cᵀK~l_c, which are sums over all 8192² entries, also depend on the whole pattern. That is why the within-stratum
means stay a batch average.

## 3. Results at B = 256, P = 32, K = 50304 (dense)

7 batches (seeds 200–206; 57 344 held tokens; `runs/h256/`, `runs/aggregate_h256.log`). ± is the batch-jackknife
se (N). "plain" is the mean of batch means. "strat." is Σ_n P(n)·(pooled within-stratum mean), with the exact
weights.

| | a | b | κ = E[b]/E[a] |
|---|---|---|---|
| out.weight, plain | 19.21 ± 0.19 | 102.0 ± 1.4 | **5.31 ± 0.03** |
| out.weight, strat. | 18.96 ± 0.10 | 99.7 ± 0.6 | 5.26 ± 0.02 |
| norm.weight, plain | 0.03355 ± 0.00037 | 0.31370 ± 0.00014 (b_coh 1.2e-5) | **9.35 ± 0.10** |
| norm.weight, strat. | 0.03311 ± 0.00031 | 0.31370 | 9.47 ± 0.09 |

The two estimators differ by 1.3% (a_out) and 2.3% (b_out), about 1–2 joint se. Both are consistent. The stratified
one is a ratio estimator: its pooled stratum means are biased at O(1/batches), and its stratum counts move with the
step batch, since one step batch fixes every held token's n. With 7 batches I take the plain mean as primary and the
gap as an unresolved estimator difference of up to 2%. Per batch: the eps factor of the rest classes is r_R = 0.0058–
0.0061, a 0.6% effect included exactly; D = 3338–3465. κ_out per batch is 5.19–5.43.

## 4. Validation against `tp.kappa.first_steps` (same batches, vocabulary 1024, measured law of the top 1024 ids)

The engine's per-replica rows at V/2, V, 2V (V = 16) were compared with the recursion on the engine's own probe
batches (`validate.py`, `compare_val.py`):

| role, B | engine(V) − recursion | engine(2V) − recursion | recursion mean | replicas |
|---|---|---|---|---|
| out a, B=1 | +0.65 ± 0.18 | +0.28 ± 0.16 | 8.42 | 5 |
| out b, B=1 | +3.7 ± 1.1 | +1.2 ± 0.7 | 53.2 | 5 |
| out a, B=2 | +0.49 ± 0.12 | +0.43 ± 0.36 | 13.17 | 2 |
| out b, B=2 | +1.9 ± 0.5 | +2.3 ± 2.2 | 104.7 | 2 |
| norm a, B=1 | +0.0003 ± 0.0028 | −0.0005 ± 0.0016 | 0.0183 | 5 |
| norm b, B=1 | −0.00046 ± 0.00011 | +0.00036 ± 0.00010 | 0.3296 | 5 |
| norm a, B=2 | −0.0042 ± 0.0029 | −0.0004 ± 0.0007 | 0.0225 | 2 |
| norm b, B=2 | −0.0011 ± 0.0007 | +0.0004 ± 0.0002 | 0.3220 | 2 |

The engine-minus-recursion gap halves per doubling of V: for B = 1 out.weight a it is +0.65 at V and +0.28 at 2V,
where a 1/V particle bias predicts +0.32. The 2V-to-∞ extrapolation, 2·(2V) − V, is −0.09 ± 0.3 for a and −1.3 ± 1.5
for b, consistent with 0. So the recursion reproduces the engine's limit, units Λ = 256 included, within the engine's
own particle bias. norm.weight b agrees with the engine to 1e-5 at wd = 0. (N)

**Decoupled decay** (P, with N evidence). Decay changes the line to θ0(1 − cλ) + c u. For both roles the logits are
affine in c: f = W(c)(g(c) ⊙ ζ), only one factor moves, and ζ does not depend on W or g. So fddot ≡ 0 and the
network-curvature term r0ᵀfddot still vanishes with decay present. Decay adds −λ f0 to fdot. f0 → 0 in the limit
(σ_W ∝ n⁻¹), so a and b are unchanged in the limit for both roles. The one place decay enters is the engine's
finite-shape b_perp of norm.weight, through E[(ψ + λ)² ζ²] = E[ψ²ζ²] + λ² (the cross term is 0 by W → −W symmetry).
That is +λ² = **+1.00% on b_norm, hence on κ_norm**. Evidence from the engine at B = 1, seeds 0 and 1, wd 0 against
0.1 (`runs/val_b1_v16_r2*.log`): the out.weight rows are bit-identical (a 6.0879 / 6.5092, b 45.046 / 33.922 in both
runs) and the norm.weight a rows are identical. The norm.weight b ratio is 1.0117 / 1.0105 in the engine and 1.0100
in the recursion. The engine's excess is the finite-V particle value of 2λE[ψζ²], whose mean is 0. At the finite
proxy, which is outside the engine's estimand, out.weight's own decay would add λ²·vn·(K−1)/K ≈ 3.3e-3 to b_out: 3e-5
relative.

## 5. Cost

One batch at 256×32 (256 held rows, 64 draws per layer) takes 300–520 s on 2 contended threads, at 3.7 GB peak RSS.
Per draw, the step root multiply is u_S²·128 MACs (u_S ≈ 8100 distinct prefixes), the held conditional draw is
n_H·u_S·128, and A C Aᵀ is 2P(n_S² + n_H n_S). Add 4 Choleskys of u_S. Recursion noise is about 0.15% per batch,
far below the batch spread, so 64 draws suffice.

Batches needed (at the 7-batch spread: batch sd 0.51 (a_out), 3.8 (b_out), 9.8e-4 (a_norm), 3.7e-4 (b_norm).
Radius 1% / 5% at δ = 0.01, normal: a_out 46 / 2, b_out 91 / 4, a_norm 57 / 3, b_norm 1 / 1. Empirical Bernstein:
5.2e4 / 9.9e3, 3.9e5 / 7.7e4, 4.1e5 / 8.1e4, 2.8e4 / 5.5e3; `aggregate.py`). The normal 99% count comes from the observed batch spread. The empirical-Bernstein
count (Theorem 1 (iv): Maurer–Pontil two-sided, δ = 0.01) uses the a-priori ranges |X_ac| ≤ 2√(2/π)Λ (out) and
≤ η(2/π)(1 + (K−N)^-1/2) (norm), summed over the N largest |π_c − 1/K|, with b ranges from Σ_C X²/K. Those ranges
are 35–1e5 times the centres, so the range term dominates. The certifiable count is 1e4–4e5 batches, which is
1e3–3e4 core-hours as written. A sharper per-batch range would need per-batch bounds such as |ρ_a| ≤ κ_a, which are
known only after the recursion.

**P = 1024** would cost a per-draw A C Aᵀ ∝ P·n² with n = 32·B·(P/32): (1024/32)³ ≈ 3.3e4 times the 256×32 cost per
batch, about 0.5 year on this VM per batch. It needs about 1.1 TB for K_SS + K_HS in float32, about 7e16 MACs per
batch. Only a sharded multi-GPU Gram (≥ 16 × 80 GB) can run it. The coincidence structure gives no sparsity there:
every pair of 1024-token rows shares ids.

## 6. Hybrids

`gram.py` is pluggable: `recursion(ids_step, ids_held, gen) -> {"ss", "hs", "hh_diag"}`, and the functionals read
nothing else. A hybrid recursion must give the same blocks. The joint-sampling design does not assume Theorem Z's
zeros, so the hybrids' nonzero common mode is fine. One caveat for that recursion: the delta mixer's output RMSNorm
makes its output nonlinear in v. Its kernel is then E[o oᵀ] over joint (q, k, v, β, decay) draws, not A C Aᵀ, and
the conditional held-row draw needs v as well.

## 7. Open / not done

- Real-text batches (next-token targets, real co-occurrence) were run where time allowed (2 batches, seeds 300–301: a_out 30.27 / 29.98, b_out 100.1 / 97.5, a_norm 0.0876 / 0.0919, b_norm 0.3148 /
  0.3150. That gives κ_out ≈ 3.29 and κ_norm ≈ 3.5, against 5.31 and 9.35 under the i.i.d. law. Real next-token
  structure raises a by 57% (out) and 2.7× (norm): a held bigram seen in the step batch pushes its own target. This is
  N, two batches only, below the three-seed bar. The i.i.d. law's independence is not a small stated approximation
  for κ). The engine's
  `DataLaw` states independence of targets from inputs, so they measure that assumption. They are not the engine's
  estimand.
- B = 4 validation: killed by the OOM killer under the shared VM; not rerun within the wall-time budget.
- Three seeds before a claim: 7 i.i.d. batches and 2 text batches. Validation: 5 replicas at B = 1, 2 at B = 2.
