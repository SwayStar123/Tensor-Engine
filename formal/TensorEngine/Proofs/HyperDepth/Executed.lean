import TensorEngine.Proofs.HyperDepth.Leakage
import TensorEngine.Proofs.HyperDepth.Stack

/-! The disagreement and feedback bounds on the executed stack: `Ops.sinkhorn` mixers under bounded logits have
column defect at most `4 exp(8 H) eps` (`sinkhorn_column_defect_le`), so a stream of sup norm at most `R` adds
`√n √d · 4 exp(8 H) eps R` per block (O(eps) only for an `R` independent of eps). The contraction of zero-sum
vectors stays a hypothesis. -/

open Finset

namespace TensorEngine.HyperDepth

variable {n d : ℕ}

private lemma sinkhorn_defect_mul_le {iters : ℕ} {eps H R : ℝ} (hn : 1 ≤ n) (hiters : 2 ≤ iters)
    (heps : 0 ≤ eps) (hsmall : 4 * Real.exp (8 * H) * eps ≤ 1) (Z : ℕ → Fin n → Fin n → ℝ)
    (hZ : ∀ l i j, |Z l i j| ≤ H) (X : ℕ → Fin n → Fin d → ℝ) (hR : ∀ l, ‖X l‖ ≤ R) :
    ∀ l k, |∑ j, Ops.sinkhorn iters eps (Z l) j k - 1| * ‖X l‖ ≤ 4 * Real.exp (8 * H) * eps * R :=
  fun l k => mul_le_mul (sinkhorn_column_defect_le hn hiters heps hsmall (Z l) (hZ l) k) (hR l)
    (norm_nonneg _) (by positivity)

/-- Disagreement on the executed Sinkhorn stack, given the mixers' contraction of zero-sum vectors. -/
theorem sinkhorn_stack_disagreement (L : ℕ) {iters : ℕ} {eps H : ℝ} (hn : 1 ≤ n) (hiters : 2 ≤ iters)
    (heps : 0 ≤ eps) (hsmall : 4 * Real.exp (8 * H) * eps ≤ 1) (Z : ℕ → Fin n → Fin n → ℝ)
    (X : ℕ → Fin n → Fin d → ℝ) (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (σ g hβ hγ W0 R : ℝ)
    (hZ : ∀ l i j, |Z l i j| ≤ H) (hg : 0 < g) (hβpos : 0 < hβ) (hgβ : g * hβ ≤ 1) (hW0 : 0 ≤ W0)
    (hγ0 : 0 ≤ hγ) (hR : ∀ l, ‖X l‖ ≤ R)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (Z l)) (c l) (b l))
    (hcontr : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, Ops.sinkhorn iters eps (Z l) j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2)
    (hw : ∀ l, |σ| * Real.sqrt (∑ k, (c l k - (n : ℝ)⁻¹ * ∑ j, c l j) ^ 2) *
      Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0) :
    (∀ l ≤ L, frob (dev (X l)) ≤ (1 - g * hβ) ^ l * frob (dev (X 0)) +
        (hγ * W0 + Real.sqrt n * Real.sqrt d * (4 * Real.exp (8 * H) * eps * R)) / (g * hβ)) ∧
      hβ * ∑ l ∈ range L, frob (dev (X l)) ≤
        (frob (dev (X 0)) + L * (hγ * W0 + Real.sqrt n * Real.sqrt d * (4 * Real.exp (8 * H) * eps * R))) / g :=
  stack_disagreement L X _ c b σ g hβ hγ W0 _ hg hβpos hgβ hW0 hγ0
    (by have := (norm_nonneg (X 0)).trans (hR 0); positivity) hX
    (sinkhorn_defect_mul_le hn hiters heps hsmall Z hZ X hR) hcontr hw

/-- Feedback through an arbitrary `Dm` satisfying `hop` (not derived from the Sinkhorn Jacobian), accumulated over
the executed Sinkhorn stack. -/
theorem sinkhorn_stack_feedback (L : ℕ) {iters : ℕ} {eps H : ℝ} (hn : 1 ≤ n) (hiters : 2 ≤ iters)
    (heps : 0 ≤ eps) (hsmall : 4 * Real.exp (8 * H) * eps ≤ 1) (Z : ℕ → Fin n → Fin n → ℝ)
    (X : ℕ → Fin n → Fin d → ℝ) (Dm : ℕ → Fin n → Fin n → ℝ) (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ)
    (σ g hβ hγ W0 R DM α : ℝ) (hZ : ∀ l i j, |Z l i j| ≤ H) (hg : 0 < g) (hβpos : 0 < hβ)
    (hgβ : g * hβ ≤ 1) (hDM : 0 ≤ DM * α) (hR : ∀ l, ‖X l‖ ≤ R)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (Z l)) (c l) (b l))
    (hcontr : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, Ops.sinkhorn iters eps (Z l) j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2)
    (hw : ∀ l, |σ| * Real.sqrt (∑ k, (c l k - (n : ℝ)⁻¹ * ∑ j, c l j) ^ 2) *
      Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0)
    (hzero : ∀ l k, ∑ j, Dm l j k = 0)
    (hop : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, Dm l j k * v j) ^ 2 ≤ (DM * α * hβ) ^ 2 * ∑ j, v j ^ 2) :
    ∑ l ∈ range L, frob (fun k r => ∑ j, Dm l j k * X l j r) ≤
      (DM * α / g) * (frob (dev (X 0)) +
        L * (hγ * W0 + Real.sqrt n * Real.sqrt d * (4 * Real.exp (8 * H) * eps * R))) :=
  stack_feedback L X _ Dm c b σ g hβ hγ W0 _ DM α hg hβpos hgβ
    (by have := (norm_nonneg (X 0)).trans (hR 0); positivity) hDM hX
    (sinkhorn_defect_mul_le hn hiters heps hsmall Z hZ X hR) hcontr hw hzero hop

end TensorEngine.HyperDepth
