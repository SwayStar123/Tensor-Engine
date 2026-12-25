F200-T18 | DONE | polar's row-block share is exact (`|Q_i|² = Σ_k φ_k² w_ik`); the shipped quintic always lands on the gradient ratio, exact polar depends on the heavier blocks' rank and spectrum

Master bbf02df. No engine, test or doc edits: the refusal's replacement below is a proposal, not landed. The ~70
cells were not re-derived (no engine run); the refusal was read at `tensor_engine/parts.py:173-185`.

## Share law

G = [G_1; …; G_k] row blocks (m_i × n), G = U diag(s) Vᵀ, t_k = s_k / ‖G‖_F. A spectral step is
Q = G f(GᵀG) = U diag(φ_k) Vᵀ: φ = 1 (exact polar), φ_k = p^K(t_k) (Newton-Schulz quintic, K steps).
Because f acts on the right, Q_i = G_i f(GᵀG), so

    ‖Q_i‖_F² = Σ_k φ_k² w_ik,    w_ik = ‖G_i v_k‖² / s_k²,    Σ_i w_ik = 1.

Each right-singular direction carries one unit of step; block i takes its fraction of that direction's gradient
energy. Exact for any blocks (no commuting or independence premise).

Exact polar, A_i = G_iᵀG_i, A = Σ A_i:

- Tall (full column rank): Q_iᵀQ_i = A^-½ A_i A^-½, summing to I; ‖Q_i‖² = tr(A_i A⁻¹). Two blocks: Q_2's
  singular values are √(μ/(1+μ)), μ the generalised eigenvalues of (A_2, A_1) (the CS decomposition of polar(G)
  is the GSVD of the blocks).
- Wide (full row rank): Q Qᵀ = I, so every block has unit singular values at any ratio. Nothing starves in size.
  The weak block's direction changes: Q_2 → polar(G_2 P⊥), P⊥ off the heavier blocks' row space (error O(ρ)).

Regimes for block i, ρ = g_i / g_D, R = attained rank of the heavier blocks' stack:

| heavier blocks | exact polar ‖Q_i‖_F² | vs own step |
|---|---|---|
| leave free dimensions, R < n | min(m_i, n − R) + O(ρ²) | maximal when n − R ≍ min(m_i, n) |
| cover the input, gapped spectrum (σ_min ≍ σ_max) | ρ² tr(W_i W_D⁻¹) | starves as ρ (the bracket's lower end) |
| cover the input, hard edge (square iid) | ≍ nρ | starves as ρ^½ |
| isotropic weak block A_i = τI | n − d_eff(A_D, τ), d_eff = Σ λ_k/(λ_k+τ) | ridge effective dimension |

So the open bracket [g_i/g_D, own step] is exactly the question "how many directions does the heavier stack hold
above block i's scale": own step needs a rank *upper* bound on the heavier stack that leaves room, the ratio needs
a rank *lower* bound n plus a conditioning premise.

Quintic at fixed K: the directions exact polar hands the weak block have t_k ≈ ρ/√R, in p^K's linear branch once
a^K t_k ≪ 1, so φ_k = a^K t_k. For any ρ falling as a power of an axis, block i moves by its **gradient ratio** in
all three regimes (constant a^K/√R where it owns the direction). Fused QKV and stacked experts under the shipped
Muon: slices below the largest gradient starve by exactly their gradient ratio.

## Check

`python fleet/T18/check_polar_share.py` (numpy, ~4 s, float64, executed quintic K=5 and SVD polar; output in
`check_output.txt`): 20/20.

- C1 identity, both orthogonalisers, tall and wide, ratios to 1e-3: rel err 3e-15.
- C2 tall resolution of I, tr(A_i A⁻¹), GSVD singular values: 1e-15.
- C3 wide unit singular values for ρ ∈ [1e-4, 1]; Q_2 → polar(G_2 P⊥) with error exponent 1.00.
- C4 exponents: gapped 0.999 with the Wishart constant ρ² m_2 n/(m_1−n−1) within 0.05%; rank-deficient → n − R
  (0.15%); capped at m_2; hard edge 0.444 measured against ½ predicted (n = 512; band ±0.1 set before the run,
  finite-n drift not resolved).
- C5 effective-dimension form: 1e-12.
- C6 quintic: linear branch φ = a^K t within 0.02% and exponent 1.000 where polar gives m_2 exactly; in-band at
  ρ = 0.5; hard-edge exponent 0.997 (polar: 0.444).
- C7 unit-RMS scalar ‖Q‖² = rank (polar), Σ p^K(t_k)² (quintic).
- Negative controls, all rejected: an own-row step breaks the identity (err 6e3); blocks swapped in the law (3e4);
  "own step" on the starved block (3e4×); "gradient ratio" on the wide polar block (100×); ρ¹ on the hard edge
  (34×).

One correction during the work: C6a first failed by a constant 12% because the prediction applied the linear
branch to the heavier block's in-band directions too; the prediction was fixed (linear only where a^K t ≤ 0.05,
asserted to cover every direction the weak block owns), not the tolerance.

## Claim statement

`ROW_BLOCK_SHARE` (real matrices, finite dimension): for G with row blocks G_i, thin SVD U diag(s) Vᵀ and any
φ : ℝ≥0 → ℝ, Q = U diag(φ(s_k)) Vᵀ satisfies ‖Q_i‖_F² = Σ_k φ(s_k)² ‖G_i v_k‖² / s_k² over s_k > 0, and
Σ_i ‖G_i v_k‖² = s_k². Corollaries: (a) φ = 1, rank G = Σ m_i ⇒ Q_i Q_iᵀ = I; (b) φ = 1, rank G = n ⇒
Σ_i Q_iᵀQ_i = I and ‖Q_i‖² = tr(A_i A⁻¹); (c) with `claims/updates.py`'s "acts on singular values only" for the
quintic and `claims/calculus.py`'s min(g^k t, lo) ≤ p^k(t) ≤ min(a^k t, hi): where a^K t_k ≤ lo on block i's
directions, ‖Q_i‖_F is Θ(a^K ‖G_i‖_F / ‖G‖_F).

## Code location and what replaces the refusal

All in `tensor_engine/parts.py` `row_block_steps` / `_spanned` and the transforms' `row_blocks`:

1. `muon_rms` (`UnitRMS`, `update_norms.py:66`): declare `row_blocks` on `Wrapper` as the inner's when
   `scalar_multiple`. `by="shape"` multiplies by a shape constant, so the share is the inner's exactly;
   `by="actual"` divides every block by one ‖Q‖_F = (Σφ_k²)^½, which is rank^½ under exact polar (C7). Replaces
   "its transform declares no share" with `Orthogonal`'s branch (already todo line 1979).
2. `dual` (`dual.py:39`): `row_blocks` by resolved kind: `spectral` → `Orthogonal`'s with its orthogonaliser.
   `rows` → OWN, `columns` → POOLED, `sign` → EQUAL are read off the class comments only, not checked here.
3. `_spanned`'s bracket message → derived:
   - quintic, polar branch, heavier slice in band: accept `lower` (the gradient ratio) for every non-top slice,
     as `RowBlocks.RATIO` already does for the linear branch. No rank lower bound needed; premise is the existing
     saturated-branch one for the top slice.
   - exact polar: accept `upper` (own step) when the top slices' rank upper bound R leaves n − R ≥ the slice's own
     rank in exponent; accept `lower` under a new stated premise (heavier stack full column rank with a flat
     spectrum, `calculus.FLAT_SPECTRUM`'s kind); otherwise keep the bracket. The ρ^½ hard-edge value is a
     Gaussian-law result and should stay reported, not adopted.

Not done: no Lean proof, no engine conformance case, Dual's non-spectral kinds unverified, momentum (the law is
for one step's input; with momentum it applies to the filtered gradient), whole-matrix manifolds.
