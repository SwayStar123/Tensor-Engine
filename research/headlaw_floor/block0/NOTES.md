# Block-0 exact Ω = E[P R Pᵀ] (P126 first block, one head, d = 8, ε = 1e-6)

`block0_exact.py` (numpy/scipy, 2 workers, 1 BLAS thread), raw log `block0_exact.log`: 30 PASS, 3 FAIL (all three are
controls that did not reach the preset FIRE threshold |z| > 20; see below). Wall clock 20.4 min.

## Method
- Structure: q, k are one N(0,I)/√(1+ε) vector per distinct token, so Ω_ts = Σ_c w_t(c) w_s(c)/(1+ε), with
  w_t(c) = m_t(c) e^{g_tc}/Z_t. Ω_ts depends only on (tok t = tok s?, multiset of (m_t(c), m_s(c))), so it is computed once per class.
- Same row: 1-D outer (‖q‖²/2 ~ Γ(4), gen. Gauss–Laguerre), 1-D Laplace (trapezoid in u = log t), per-token F_a(m_c e^u) (GH).
- Cross row, same token: same 1-D outer, 2-D Laplace (u, v), per token F_a(m_t e^u + m_s e^v).
- Cross row, different tokens: 3-D Gram outer (‖q_t‖²/2 ~ Γ(4), α ~ N(0,1), ‖β‖²/2 ~ Γ(3.5)), 2-D Laplace, per-token
  2-D Gaussian kernel computed as a stabilised matmul Σ_i e^{A_i(u)} e^{B_i(v)}.
- BASE: GH 32, Laguerre 40, Gram 8³, h = 0.25 on u ∈ [-26, 8]. MC: 1e6 heads through `A_of` and `R_of` (only q and k
  drawn, value integrated: P R Pᵀ = W Wᵀ/(1+ε) with W = P S), se from 400 batch means. Deterministic entries (se = 0) are
  checked by |diff| < 1e-8 (observed 8e-15). PASS means max|z| < 5.

## Inputs, duplicates
- Real: B = 4, T = 32 (`real_tokens`, GPL-3, BOS shared), M = 128, 77 distinct tokens, max multiplicity 3.
  6129 distinct classes out of 8256 upper-triangle entries (0.742; 0.374 of M²). Diagonal: 81 of 128 distinct.
- Constructed: B = 3, T = 12, sequences 0 and 1 share 6 tokens, multiplicities up to 7. 425 of 666 (0.638).
- No exact-zero entries: BOS is shared by every pair of rows.

## Results (max |z| vs 1e6-head MC)
- Constructed, full matrix (666 entries): 3.15 overall (diag 3.06, same-token 3.15, different-token 2.75).
- Real, subset of 333 entries: 2.70 overall. Subset = all 128 diagonal entries, all 119 same-token off-diagonal pairs,
  80 sampled different-token pairs (40 same-sequence, 40 cross-sequence), 6 deterministic BOS/BOS pairs.
  Per group: diag 2.00, same-token same-seq 1.77, same-token cross-seq 2.21, diff-token same-seq 2.67, diff-token cross-seq 2.70.
  Max |diff| 1.0e-4.
- Quadrature convergence (max relative change under doubling, real batch):
  outer ×2: diag 7e-16, same-token 1e-15, diff-token 7e-14; inner GH ×2 + h/2 + wider u: 6e-15 / 2.5e-10 / 2.2e-10.
  In the first quick run, u0 = -20 gave 1e-7: the lower u cut-off limits the 2-D Laplace terms, so u0 was moved to -26.
- Controls (real batch): (a) repeats as independent tokens: |z| 271. (b) shared query ignored (independent queries
  for same-token pairs): 1095. (d) keys independent across sequences: 703. (c) mean-field ‖q‖ (no χ_d outer): **17.6**.
  This clearly fires (≫ 5) but is below the preset 20, so it is logged as FAIL. The threshold was not changed.

## RoPE (same-row, exact)
- Outer: 4 plane norms² (ρ_j²/2 ~ Exp(1), tensor Laguerre 6⁴). Per token: rank-m Gaussian (eigendecomposition of the
  m×m occurrence covariance SC² Σ_j ρ_j² cos(Δp ω_j)), tensor GH 16^m pruned at weight 1e-17. Minimum eigenvalue
  ratio: 2.3e-3 (m = 2), 1.2e-3 (m = 3). Full rank, no reduction needed.
- Real batch: max |z| = 2.75 (rows with repeats 2.36). Stress batch (B = 2, T = 12, one token at 4 positions): 3.41.
  Convergence: outer 6→12 per plane 2e-15, inner 16→32 2e-14, Laplace/GH 5e-15.
  Rows without repeats match NoPE to 3.6e-12. With ω = 0, the RoPE code reproduces NoPE to 7e-8 (reduced nodes).
- Controls: (e) NoPE identical-repeats formula: |z| 175 (real), 65 (stress): FIRES.
  (f) one total norm split equally over planes: **does not fire**: |z| 2.73 (real), 3.40 (stress). The exact difference
  is 5.7e-6 (real, 1.3 se) and 9.2e-6 (stress). The plane-norm split is a real effect that 1e6 heads cannot resolve
  (about 1e8 heads would be needed). The 4-D outer is therefore exact but numerically almost redundant here.
- Inner dimension distribution over (row, token) factors: real {1: 1727, 2: 158, 3: 23}; stress {1: 70, 2: 15, 3: 12, 4: 5}.
- Extra outer dimensions from RoPE: same row 1 → 4 (+3). Cross row, same token 1 → 4 (+3).
  Cross row, different tokens: 3 (Gram) → 12 (+9): per plane ‖a_j‖, ‖b_j‖ and the relative angle.
  Cross-row RoPE inner kernels have rank ≤ min(m_t + m_s, 8) per token. They were not computed.

## Costs (1 core unless noted)
- MC 1e6 heads: real NoPE full matrix 103 s, RoPE diagonal 101 s (2 workers); constructed 10 s.
- NoPE exact: diagonal 0.1 s total (kernels only per distinct multiplicity). Same-token pairs about 0.06 s/class.
  Different-token pairs 0.27 s/class (512 outer nodes × 137² Laplace grid). Constructed full matrix 104 s.
- Full real matrix: 5940 different-token classes ≈ 27 min at BASE (not run). Cost ∝ #classes, which grows like M²
  for real text (74% distinct), times the per-class (m_t, m_s) combos. It is roughly independent of the vocabulary.
- RoPE same-row: 59 s real (16 multi-occurrence kernels, one per (sequence, token, visible count)); 247 s stress, dominated by
  the five m = 4 kernels. Cost ∝ n_outer⁴ · n_GH^m · N_u, so exponential in the maximum multiplicity per sequence.
  Outer doubling 6→12 per plane costs 16× (261 s for one row).
