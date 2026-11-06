"""Multi-stream depth claims (`Proofs/HyperDepth/`): the executed Sinkhorn mixer leaks mass, so the executed
`Ops.hyperUpdate` stack contracts in the sup norm; abstract doubly stochastic mixers bound disagreement and feedback."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "HyperDepth"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Ops.Sinkhorn", "TensorEngine.Proofs.HyperDepth.Stack")
# a depth-scaled lazy mixer, centred write and nonzero derivative instantiate the abstract bounds non-degenerately
EXTRA_THEOREMS: tuple[str, ...] = ("HyperDepth.depth_scaled_stack_witness",)

SINKHORN_LEAKAGE = Claim(
    name="sinkhorn_leakage",
    used_by=("the \"Sinkhorn leakage over depth\" assumption (primitives/sinkhorn.py `_leakage`, iters >= 2) and the "
             "hyper-residual depth rules"),
    statement=("For at least two iterations, every column retains at most n/(n+eps) of the constant stream, "
               "so each column leaks at least eps/(n+eps). Proved: this column-sum bound and, via "
               "SINKHORN_STACK_SUP, write-free collapse when eps L / n -> infinity. Open: POSITIVE_EPS_TRANSFER's "
               "eps L scaling and its sufficiency half (leak = O(eps))."),
    terms=(),
    lean_identity="""
(∀ {n iters : ℕ} {eps : ℝ}, 1 ≤ n → 0 < eps → 2 ≤ iters → ∀ (Z : Fin n → Fin n → ℝ) (j : Fin n),
    ∑ i, Ops.sinkhorn iters eps Z i j ≤ (n : ℝ) / (n + eps)) ∧
  (∀ {n iters : ℕ} {eps : ℝ}, 1 ≤ n → 0 < eps → 2 ≤ iters → ∀ (Z : Fin n → Fin n → ℝ),
    ∀ j, eps / (n + eps) ≤ 1 - ∑ i, Ops.sinkhorn iters eps Z i j)
""",
)

SINKHORN_STACK_SUP = Claim(
    name="sinkhorn_stack_sup",
    used_by=("the \"Sinkhorn leakage over depth\" assumption (primitives/sinkhorn.py `_leakage`) and "
             "POSITIVE_EPS_TRANSFER: with no writes the bound forces "
             "|X_L| <= q^L |X_0| -> 0, so a write-free stack collapses unless eps L / n = O(1) (fixed n, any logits)"),
    statement=("Executed stack: with mixers Ops.sinkhorn iters eps Z_l (eps > 0, iters >= 2, any logits) the "
               "sup norm of the streams obeys |X_l| <= q^l |X_0| + sum_{j<l} q^(l-1-j) |write_j|, "
               "q = n/(n+eps), from nonnegative entries and column sums at most q. An upper bound only: it does "
               "not show collapse when there are writes."),
    terms=(),
    lean_identity="""
∀ {n d iters : ℕ} {eps σ : ℝ}, 0 < eps → 2 ≤ iters → ∀ (Z : ℕ → Fin n → Fin n → ℝ)
    (X : ℕ → Fin n → Fin d → ℝ) (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ),
    (∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (Z l)) (c l) (b l)) →
    ∀ l, ‖X l‖ ≤ ((n : ℝ) / (n + eps)) ^ l * ‖X 0‖ +
      ∑ j ∈ Finset.range l, ((n : ℝ) / (n + eps)) ^ (l - 1 - j) * ‖fun k r => σ * (c j k * b j r)‖
""",
)

HYPER_CONSENSUS_FEEDBACK = Claim(
    name="hyper_consensus_feedback",
    used_by=("hyper_residual's `FIXED_MIXING` stated assumption (the mixing's dependence on the stream does not "
             "accumulate over depth in the R1 regime)"),
    statement=("Abstract-mixer lemma: exactly doubly stochastic mixers, assumed to contract zero-sum vectors, "
               "with centred writes give pointwise and accumulated disagreement bounds; an assumed "
               "zero-column-sum derivative bound then controls the accumulated feedback over depth. The executed "
               "Sinkhorn with eps > 0 is never exactly doubly stochastic (SINKHORN_LEAKAGE), so this is not a "
               "statement about the shipped mixer and does not discharge FIXED_MIXING."),
    terms=(),
    lean_identity="""
(∀ {n d : ℕ} (L : ℕ) (X : ℕ → Fin n → Fin d → ℝ) (M : ℕ → Fin n → Fin n → ℝ)
    (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (σ g hβ hγ W0 : ℝ) (hg : 0 < g) (hβpos : 0 < hβ)
    (hgβ : g * hβ ≤ 1) (hW0 : 0 ≤ W0) (hγ0 : 0 ≤ hγ)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l))
    (hrow : ∀ l j, ∑ k, M l j k = 1) (hcol : ∀ l k, ∑ j, M l j k = 1)
    (hcontr : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, M l j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2)
    (hw : ∀ l, |σ| * Real.sqrt (∑ k, (c l k - (n : ℝ)⁻¹ * ∑ j, c l j) ^ 2) *
      Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0),
    (∀ l ≤ L, HyperDepth.frob (HyperDepth.dev (X l)) ≤
        (1 - g * hβ) ^ l * HyperDepth.frob (HyperDepth.dev (X 0)) + (W0 / g) * (hγ / hβ)) ∧
      hβ * ∑ l ∈ Finset.range L, HyperDepth.frob (HyperDepth.dev (X l)) ≤
        (HyperDepth.frob (HyperDepth.dev (X 0)) + W0 * L * hγ) / g) ∧
  (∀ {n d : ℕ} (L : ℕ) (X : ℕ → Fin n → Fin d → ℝ) (M Dm : ℕ → Fin n → Fin n → ℝ)
    (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (σ g hβ hγ W0 DM α : ℝ) (hg : 0 < g) (hβpos : 0 < hβ)
    (hgβ : g * hβ ≤ 1) (hDM : 0 ≤ DM * α)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l))
    (hrow : ∀ l j, ∑ k, M l j k = 1) (hcol : ∀ l k, ∑ j, M l j k = 1)
    (hcontr : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, M l j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2)
    (hw : ∀ l, |σ| * Real.sqrt (∑ k, (c l k - (n : ℝ)⁻¹ * ∑ j, c l j) ^ 2) *
      Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0)
    (hzero : ∀ l k, ∑ j, Dm l j k = 0)
    (hop : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, Dm l j k * v j) ^ 2 ≤ (DM * α * hβ) ^ 2 * ∑ j, v j ^ 2),
    ∑ l ∈ Finset.range L, HyperDepth.frob (fun k r => ∑ j, Dm l j k * X l j r) ≤
      (DM * α / g) * (HyperDepth.frob (HyperDepth.dev (X 0)) + W0 * L * hγ)) ∧
  (∀ {n d : ℕ} (L : ℕ), 1 ≤ L → ∀ (X : ℕ → Fin n → Fin d → ℝ)
    (M Dm : ℕ → Fin n → Fin n → ℝ) (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ)
    (σ g W0 DM α β γ : ℝ), 0 < g → g * (1 / (L : ℝ)) ^ β ≤ 1 → 0 ≤ W0 → 0 ≤ DM * α →
    (∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l)) →
    (∀ l j, ∑ k, M l j k = 1) → (∀ l k, ∑ j, M l j k = 1) →
    (∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, M l j k * v j) ^ 2 ≤
        (1 - g * (1 / (L : ℝ)) ^ β) ^ 2 * ∑ j, v j ^ 2) →
    (∀ l, |σ| * Real.sqrt (∑ k, (c l k - (n : ℝ)⁻¹ * ∑ j, c l j) ^ 2) *
      Real.sqrt (∑ r, b l r ^ 2) ≤
      (1 / (L : ℝ)) ^ γ * W0) →
    (∀ l k, ∑ j, Dm l j k = 0) →
    (∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, Dm l j k * v j) ^ 2 ≤
        (DM * α * (1 / (L : ℝ)) ^ β) ^ 2 * ∑ j, v j ^ 2) →
    ((1 / (L : ℝ)) ^ β) * ∑ l ∈ Finset.range L, HyperDepth.frob (HyperDepth.dev (X l)) ≤
        (HyperDepth.frob (HyperDepth.dev (X 0)) + W0 * (L : ℝ) ^ (1 - γ)) / g ∧
      ∑ l ∈ Finset.range L, HyperDepth.frob (fun k r => ∑ j, Dm l j k * X l j r) ≤
        (DM * α / g) * (HyperDepth.frob (HyperDepth.dev (X 0)) + W0 * (L : ℝ) ^ (1 - γ)))
""",
)

CLAIMS = (SINKHORN_LEAKAGE, SINKHORN_STACK_SUP, HYPER_CONSENSUS_FEEDBACK)

__all__ = claim_exports(globals())
