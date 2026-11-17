# Head-law floor: certified Ω through the Jensen floor, Stieltjes brackets, factor structure

Setup (P126 score closure): d_h = 8, C = ½I + ½e^{−|i−j|/3}, R = R_of(C, 1e-6). q and k are independent N(0, R) per
channel. Scores are θq·k/d, with a causal softmax. Ω_ts = E[p_tᵀRp_s]; the degree-4 monomials are Ψ = E[(p_tᵀRp_s)²].

Every number below is in a raw log in this directory:
- `floor.py` → `floor.log` (idea 1);
- `stieltjes.py` → `stieltjes.log` (idea 2);
- `cost_scale.py` → `cost_scale.log` (T = 128, 256 and costs);
- `block0/` (idea 3, block 0);
- `factor/` (idea 3, deeper blocks).

Shared code is in `hl_common.py`. `ref/common.py` is P122/P126's `common.py` (from `origin/cl-verify-p126`); `block0/` and `factor/` import it.

**Success criterion: met.** At T = 32, θ = 1, the certified half-width of the whole Ω bracket, relative to Ω, is:
- 7.1e-4 in max-entry;
- 7.9e-4 in Frobenius;
- 7.8e-4 in operator norm.

All 528 entries contain the control-variate MC truth. Against the θ-dependent signal max|Ω − Ω₀| = 1.21e-2, the
certified error is 5.9 %. P126 (68) certified 1456× the signal there. Costs and the T = 256 exponents are in §4.

## 1. Idea 1: Jensen floor + exact lognormal moments

**Construction.**
- Centre each score row at its causal-uniform mean: g̃ = g − a·g. Then Z̃ = Σa_u e^{g̃_u} ≥ 1 pathwise. Part A gives
  min Z̃ = 1.00003 over 10⁶ draws; with uncentred scores P(Z < 1) = 0.38 (control).
- Given q_t, row t is Gaussian with covariance (θ²|q_t|²/d²)·K̃, where K̃ = (I − 1aᵀ)R(I − a1ᵀ). So
  E[num·Z̃^k] = Σ over multisets of exp(½ cᵀΣc) is closed form (`hl_common.Joint`, `batch_moments`).
- Even-n Taylor of w^{−pw} (w = Z̃/m, m = E[Z̃|q]) has a remainder 0 ≤ r ≤ c*·(1−w)ⁿ. Here
  c* = sup_{w ≥ 1/m} r/(1−w)ⁿ = Σ_{j≥n} C(j+pw−1, j)(1−1/m)^{j−n}. For pw = 2 this is exactly m² + nm, tighter than
  the strategist's (n+1)mⁿ.
- Cross rows (two floors, pw per row): the upper bound adds c*_t m_s^{pw} x_tⁿ + c*_s m_t^{pw} x_sⁿ. Three lower
  bounds:
  - the tangent plane of the convex (w_t w_s)^{−pw};
  - the exact product term;
  - a Cauchy–Schwarz product term, num_ts x_t²x_s² ≤ √(num_tt x_t⁴ · num_ss x_s⁴) (R PSD), which reuses one-row
    moments.
- The numerator must be ≥ 0. That holds here because R ≥ 0 entrywise, and it holds in any pure-attention chain from a
  token-identity C⁰ (by induction). With MLPs or negative correlations, replace R by |R| in the remainder terms.
- The outer integral uses the query law: χ_d per row, Wishart₂ (u_t, u_s, ρ) per pair. Gauss–Legendre/Jacobi is
  truncated at |q| ≤ 9√R_tt, and the tail mass (2e-14) is charged at the trivial bound max R.
- Truncation is not optional. At θ = 1, d = 8, the q-integrated moment E[num Z̃^k] diverges once
  θ²R_tt·max(cᵀK̃c)·2/d² ≥ 1, i.e. k ≳ 5. So the moment problem must be posed conditionally on q, and the bounds,
  clipped to [0, max R], integrated.

**Checks** (`floor.log`, 0 FAIL in the final run; see §5 for one rerun).
- Closed-form moments vs 10⁶-draw MC (one row; two rows; degree-4 numerator): max |z| 1.6. The control
  E e^X = e^{Var X} fires at |z| 1122 and 1620.
- Conditional bracket vs control-variate MC truth at |q|² = 8 (mean) and 26.1 (99.9 %):
  - all contain the truth;
  - the "zero remainder" control fires at z 250–680.
- **Bound / true remainder** (the strategist's MC check, now with closed-form moments):

  | | n = 2 | n = 4 | n = 6 |
  |---|---|---|---|
  | \|q\|² = 8 | 1.09–1.14 | 1.14–1.27 | 1.22–1.51 |
  | \|q\|² = 26.1 | 1.36–1.62 | 1.62–2.29 | 1.89–3.71 |

  - The ratio is flat in T. Last row, |q|² = 8, n = 2: 1.12 (T = 8), 1.10 (T = 32), 1.09 (T = 128).
  - At large |q|, n = 6 is *worse* than n = 4 (T = 128, t = 2: true remainder 7.0e-3 vs 6.6e-3). The Taylor series in
    1 − w has radius 1, and w > 2 occurs, so raising n stops helping in the tail of |q|.
- Full Ω: every entry's CV-MC estimate lies inside the bracket (36/36 at T = 8, 528/528 at T = 32). CV agrees with
  plain MC (max |z| 2.1, 2.5). Quadrature refinement changes brackets by ≤ 2.4e-7, under 1 % of the narrowest width.
- Two more controls fire:
  - Ω = n=2 main term: |z| 200;
  - cross rows with independent queries (dropping the Gram correlation) gives [0.31682, 0.31743], disjoint from
    [0.31986, 0.32053] (CV-MC 0.320431 ± 2.5e-6).

**Certified half-width** (best method per entry):

| T, θ | max / max\|Ω\| | Frobenius | op | / max\|Ω−Ω₀\| | diag K=4 Stieltjes, median / entry | off-diag median / entry |
|---|---|---|---|---|---|---|
| 8, 0.5 | 3.7e-5 | 4.6e-5 | 4.3e-5 | 1.2 % | — | — |
| 8, 1 | 7.0e-4 | 8.6e-4 | 8.0e-4 | 5.8 % | 2.9e-5 | 1.1e-3 |
| 8, 2 | 2.6e-2 | 3.4e-2 | 3.3e-2 | 54 % | — | — |
| 32, 1 | 7.1e-4 | 7.9e-4 | 7.8e-4 | 5.9 % | 8.6e-6 | 6.8e-4 |

- The binding entries are off-diagonal pairs with a short-prefix row (rows 1–2: 2–3 keys).
- There the n = 2 two-floor upper bound is 1.19× (max 1.23×) the true remainder. So the width *is* the n = 2 remainder,
  and the lower-bound choice barely matters: tangent 1.35e-3, CS 1.27e-3, exact product 1.25e-3 per entry max.
- Going lower needs n = 4 two-floor (moment degrees (3,3), clique p⁸) or a two-dimensional moment method.
- T = 128, 256 (selected entries, `cost_scale.log`; widths depend only on the prefix):

  | Prefix row t | 3 | 15 | 63 | 127 | 255 |
  |---|---|---|---|---|---|
  | same-row width/entry, n = 2 | 4.0e-3 | 2.2e-3 | 7.9e-4 | 4.1e-4 | 2.1e-4 |
  | same-row width/entry, Stieltjes K = 3 | 4.9e-4 | 3.0e-4 | 1.0e-4 | 5.2e-5 | — |

  - T = 128 pairs, half-width/entry: (127,126) 1.5e-4, (127,64) 2.0e-4, (64,63) 2.8e-4.
  - Widths shrink with the prefix (LLN over keys), so the short-prefix rows bound the max-entry norm at every T. The
    certified max-entry error of the full matrix is therefore T-independent (≈ 7e-4·max|Ω|), if it can be paid for.
  - The T = 256 pair was not run. One chunk needs a 64 × 65536 × 512 array (≈ 17 GB); the process was killed. Its cost
    is extrapolated from Part 1 instead.

**Degree-4 monomials (adjoint).**

| Quantity | Best method | Half-width / value |
|---|---|---|
| Ψ_tt, T = 8 (t = 1, 3, 7) | Stieltjes K = 4 | 5.1e-4, 4.4e-4, 2.5e-4 |
| Ψ_tt, T = 32, t = 15 | Stieltjes K = 4 | 1.1e-4 |
| Ψ_tt, T = 32, t = 31 | n = 2 (order 4 too slow, see §4) | 2.8e-3 |
| Ψ_ts, T = 8 (two floors, pw = 2 per row) | CS lower bound | 1.6e-3–4.2e-3 |

- All contain 4·10⁵–10⁶-head MC.
- Control Ψ_tt = Ω_tt² fires: z = −10.1 at T = 8, and at T = 32 with 10⁶ heads (§5).
- The pw = 4 constants c* are larger than pw = 2's, so degree-4 brackets are about 4× wider at equal n.

## 2. Idea 2: Stieltjes / Gauss–Radau brackets

- Given q, μ(dz) = E[num; Z̃ ∈ dz] lives on [1, ∞), and z^{−pw} is completely monotone. So the N-node Gauss rule
  (moments 0..2N−1) is a lower bound, and Gauss–Radau with the fixed node at the floor (moments 0..2N) an upper bound.
- Both orientations are checked:
  - all brackets contain the CV-MC truth;
  - "Gauss is an upper bound" and "Radau is a lower bound" are rejected at z 8–500.
- **Equal maximal moment order K** (half-widths / Ω_tt over rows, integrated over |q|; `stieltjes.log` Part 3):

  | K | Taylor+floor (n = K) T=8 max / T=32 median | Stieltjes T=8 max / T=32 median |
  |---|---|---|
  | 2 | 4.5e-3 / 2.2e-3 | 4.0e-3 / 2.1e-3 |
  | 3 | — | 5.2e-4 / 2.9e-4 |
  | 4 | 5.0e-4 / 4.6e-5 | 8.8e-5 / 1.7e-5 |
  | 5 | — | 2.1e-5 / 4.3e-6 |

  - At fixed |q| (Part 1), K = 6 Radau is 10–80× narrower than Taylor n = 6.
  - Radau is the optimal way to use the floor. Odd K is useful for Stieltjes (the lower bound improves), and is
    useless for the Taylor bracket.
- **Stall** (60-digit mpmath, p = 2 keys, Part 4):
  - At typical |q|² = 8, width/value falls from 2.9e-3 (K = 2) to 4e-20 (K = 30). The ratio per +2 moments creeps up
    0.008 → 0.18: the indeterminacy is visible but irrelevant.
  - At |q|² = 64 (χ²₈ tail ~1e-10) the ratio reaches 0.98 by K = 30, and the width stalls near 0.6 %.
  - At |q|² = 256 it stalls by K ≈ 8 at 61× (no information).
  - So the stall lives where the query law puts no mass.
- **Practical stall: float64.** Central moments come from raw moments with relative round-off ε2^K/σ_w^K.
  - A guard declines K ≥ 4 when |q|² ≲ 2 (σ_w tiny), and those nodes fall back to Taylor; their weight in χ²₈ is
    negligible.
  - Where accepted, float64 rules agree with the same rules in 50-digit arithmetic to ≤ 3e-15 (Part 5), against widths
    ≥ 1e-8.
- Cross rows are not covered: their measure is two-dimensional. The 1-D reduction V = Z_t Z_s ≥ 1, f = 1/V needs
  moments of degree (k, k).

## 3. Idea 3: factor-conditioned Gamma trick

**Block 0** (`block0/NOTES.md`, `block0_exact.log`: 30 PASS, 3 FAIL, all three are controls; below).

- One q/k vector per distinct token, so Ω_ts = Σ_c w_t(c)w_s(c)/(1+ε) with multiplicities. P120's Γ–Laplace trick
  (1/Z^m = Γ(m)⁻¹∫t^{m−1}e^{−tZ}) factorises over tokens. Integral dimensions:

  | Entry | Outer | Laplace | Per token |
  |---|---|---|---|
  | Same row | χ_d, 1-D | 1-D | 1-D |
  | Cross row, same token | χ_d, 1-D | 2-D | 1-D |
  | Cross row, different tokens | Gram, 3-D | 2-D | 2-D |

- Each entry depends only on (same token?, multiset of (m_t(c), m_s(c))), so classes are computed once. On the real
  batch (B = 4, T = 32) there are 6129 distinct classes among 8256 upper-triangle entries; on the shared-prefix stress
  batch, 425 of 666.
- **Exact vs 10⁶-head MC:**
  - constructed batch, full matrix: max |z| 3.15;
  - real batch: 2.70 on all diagonal entries, all same-token pairs and 80 sampled different-token pairs, with max |diff|
    1e-4;
  - deterministic entries agree to 8e-15;
  - quadrature doubling changes ≤ 2.5e-10.
- **Controls:**
  - repeats treated as independent: z 271 (fires);
  - shared query ignored: z 1095 (fires);
  - keys independent across sequences: z 703 (fires);
  - fixed |q| without the χ_d outer integral: z 17.6. Above 5, but below the agent's preset bar of 20, so logged FAIL;
    the bar was not moved.
- **RoPE (same-row, exact):** the outer variable becomes the 4 plane norms, **+3 dimensions**. Repeats of a token are
  correlated, not identical; each token is a rank-m Gaussian (m = occurrences in the prefix, here all full rank).
  - Inner dimension distribution, real batch: m = 1: 1727, 2: 158, 3: 23 (stress batch up to 4).
  - vs MC: max |z| 2.75 (real), 3.41 (stress). Rows without repeats reproduce NoPE to 3.6e-12, and zero frequencies to
    7e-8.
  - Control "NoPE identical-repeats formula under RoPE" fires (z 175 and 65).
  - Control "one total norm instead of 4 plane norms" does **not** fire (z 2.7, 3.4). The exact difference is
    5.7e-6 (1.3 se), so the 4-D outer integral is exact but numerically almost irrelevant here; detecting it needs
    about 10⁸ heads.
  - Cross-row RoPE is not computed. Different-token pairs would need a 12-D outer integral (+9: per plane, two norms and
    an angle).
- **Cost:**
  - NoPE: diagonal 0.1 s; same-token pairs 0.06 s/class; different-token pairs 0.27 s/class (full real matrix ≈ 27 min,
    not run).
  - RoPE same-row: 59 s (real), 247 s (stress). Exponential in the largest within-sequence multiplicity (16^m
    Gauss–Hermite).

**Deeper blocks** (`factor/NOTES.md`, 4·10⁵ heads per layer, two trajectories, tiny model B = 4, T = 32, depth 4).

- R⁰ is exactly low rank. The rank is the number of repeated classes (23 real, 15 Zipf); E is at 1e-15.
- For ℓ ≥ 1, R^ℓ is **not** diagonal + low rank + small at any r ≤ 40.
  - ‖E_r‖_op/‖R‖ decays smoothly with no gap: 0.88 (r = 0), 0.15 (r = 16), 7e-3 (r = 32), 1.3e-3 (r = 40), real ℓ = 1.
  - At r = 40 that is still 20–100× above the 5e-5 noise floor; r* is the same at 4·10⁴ and 4·10⁵ heads.
- No r gives a₁‖E‖_op < 1e-3.
- The softer head-law criterion, max|ΔΩ|/max|Ω| < 1e-3 through Ω₀ + Ω₂, needs:
  - r = 34–39+ of 128 (real; ℓ ≥ 2 sits at the r = 40 grid edge);
  - r = 26–31 (Zipf), growing with depth.
- Keeping the token-class block structure exact (R = D + γC⁰ + FFᵀ + E) removes the layer-0 rank but does not help
  for ℓ ≥ 1.
- A Haar-eigenvector matrix with the same spectrum gives the same ‖E_r‖ at small r and a 10× larger ‖E_r‖ at r = 32.
  So the structure helps only in the tail.
- The P126 toy C has the same problem: ‖R − ½I − rank-r‖ is 4.7 % at r = 16 (T = 32) and 63 % at r = 16 (T = 256).
- **Verdict:** the Gamma trick is exact and cheap at block 0 only. Beyond block 0 an r ≈ 30-dimensional factor integral
  is not computable.

## 4. Costs

- An exact moment E[num Z_t^i Z_s^j] is a complete-graph (clique) contraction over i + j + 2 indices. Multisets save
  i!j!; nothing smaller is exact for a dense K̃.
- The diagonal-plus-low-rank structure that would make it O(T·nodes^r) does not exist past block 0 (§3).
- Measured time per outer node (`cost_scale.log` Part 1; BLAS, one thread):

  | One row | Measured exponent | Predicted |
  |---|---|---|
  | k = 1 | 1.3 | 3 |
  | k = 2 | 3.0 | 4 |
  | k = 3 | 4.0 | 5 |
  | k = 4 | 5.4 | 6 |

  | Pair | Measured exponent | Predicted |
  |---|---|---|
  | (1,1) | 3.4 | 4 |
  | (2,0) | 2.7 | 4 |

  The measured exponents are below the clique exponent because BLAS efficiency is still rising at p ≤ 256. The
  asymptotic exponents are k + 2.
- Full matrix:
  - diagonal at order K: Σ_t t^{K+2} → T^{K+3};
  - cross pairs at n = 2: T^{6} × ~10³ Wishart nodes.
- T = 32 wall-clock: 14 s diagonal (K = 4) plus 307 s for 496 pairs (n = 2, tangent + CS), on 2 threads.
- Measured per-entry times:
  - T = 128, last row (n = 2, plus Stieltjes K = 3): 34 s;
  - T = 256, last row (n = 2 / K = 2): 4.4 s;
  - T = 128, one pair (864 Wishart nodes): 16–154 s.
- Extrapolated full matrix at n = 2 (Part 3; uses the *measured* sub-asymptotic exponents, so optimistic):

  | T | All rows (s) | All pairs (s) |
  |---|---|---|
  | 32 | 0.5 | 4.3e2 (measured: 307) |
  | 128 | 1.2e2 | 6.6e5 |
  | 256 | 1.8e3 | 2.6e7 (≈ 300 CPU-days) |

  The pairs are the wall. With the asymptotic exponent 6 (T⁴ per pair × T² pairs), T = 256 costs ×4 per doubling more.
- Per-entry cost is p^{n+2}/n! per outer node. The T = 256 diagonal at Stieltjes K = 4 (p⁶) is also out of reach on CPU.
  K = 2–3 (p⁴–p⁵) is fine, and gives width/entry ≤ 5e-4 for t ≥ 63.

## 5. What failed / caveats

- Off-diagonal entries stay at about 1e-3 per entry: the n = 2 two-floor remainder is the width. Stieltjes does not
  apply to two rows, and n = 4 two-floor is p⁸ per pair node.
- Not rigorous, only numerically converged:
  - the outer quadrature (refinement ≤ 2.4e-7, but no error bound);
  - Stieltjes in float64 (guarded, and cross-checked in 50 digits).
- The first run's control "Ψ_tt = Ω_tt²" at T = 32, t = 31 reached only z = −7.6 at 2·10⁵ heads. Var(p_tᵀRp_t) is
  small at long prefixes, so I reran with 10⁶ heads; the formula itself was inside its bracket.
- `block0_exact.log` ends with 3 FAILs. All three are controls that did not reach the agent's preset |z| > 20 bar:
  fixed-|q| fires at z 17.6; the RoPE total-norm twin is a real 5.7e-6 effect below MC resolution. No exact-vs-MC
  comparison failed.
- `factor/`: the fit is a local alternating minimiser, with one input draw per dataset.
- θ = 2: widths 2.6–3.4 % (the n = 2 bound/remainder rises to 2.4–3.0).
- Laub et al. 2016 (Laplace-transform approximation of correlated lognormal sums) was suggested as a fast cross-check.
  It is not used here (not a certificate).

## 6. What a math-model prompt should ask next

1. **Two-row Stieltjes.** Give a rigorous two-sided bound on E[num/(Z_t Z_s)] from the joint moments E[num Z_t^i Z_s^j],
   i + j ≤ K. The measure is positive on [1,∞)² and (z_t z_s)^{−1} is completely monotone in each variable, so a
   bivariate Gauss–Radau / Chebyshev–Markov–Krein bound applies. Then compare with the product form
   V = Z_t Z_s ≥ 1. This is the binding term (cross entries, 1e-3).
2. **Cheaper exact moments.** Contract E[Π_i e^{g̃_{u_i}}] over a k-clique with a structured K̃ = (I − 1aᵀ)R(I − a1ᵀ)
   in under p^{k+2}. Candidates: Toeplitz/semiseparable R (the toy), or R = class-block + low rank. Alternatively, prove
   that no sub-clique contraction exists for generic PSD R.
3. **Large-|q| tail.** A rigorous replacement for the Taylor bracket where w > 2 has non-negligible mass (Taylor's
   radius-1 failure), uniform in d_h, so that the |q| truncation constant is derived rather than chosen.
4. **Degree-4 two-floor constants.** Sharper c* for pw = 2 per row, and a Radau analogue for the 4-index adjoint
   monomials.
5. **Block 0 → block 1 handoff.** The exact block-0 Ω (Gamma trick) feeds C¹. Bound how the block-0 certificate
   propagates through the C ↦ R_of(C) normalisation and the next Taylor bracket (a₁-type constants with the
   measured, not worst-case, sensitivities).
