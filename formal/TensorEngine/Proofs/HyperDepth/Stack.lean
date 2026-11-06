import TensorEngine.OpsReal.HyperResidual
import TensorEngine.Proofs.HyperDepth.Consensus

/-!
# R1 on the executed stack: disagreement contracts, mixer feedback stays bounded (p21 Theorem 7)

The executed multi-stream residual `X_{l+1} = Ops.hyperUpdate σ X_l M_l c_l b_l` with doubly
stochastic mixings that contract the streams' disagreement (`y = X − mean over streams`) by
`ρ = 1 − g h^β` and writes of size at most `w = h^γ W0` satisfies the scalar recurrence of
`Consensus.lean`, so its disagreement obeys (5.3)–(5.4), and a mixer derivative (abstracted as a
zero-column-sum matrix of operator norm `≤ δ`) acts on the stream only through the disagreement (5.6).
-/

namespace TensorEngine.HyperDepth

open Finset

variable {n d : ℕ}

/-- The streams' deviation from their mean over streams. -/
noncomputable def dev (X : Fin n → Fin d → ℝ) : Fin n → Fin d → ℝ :=
  fun k r => X k r - (n : ℝ)⁻¹ * ∑ j, X j r

/-- Frobenius norm of a stream array. -/
noncomputable def frob (Y : Fin n → Fin d → ℝ) : ℝ :=
  Real.sqrt (∑ k, ∑ r, Y k r ^ 2)

/-- One executed block: doubly stochastic mixing that contracts zero-sum vectors by `ρ` and a write of
Frobenius size at most `w` move the disagreement by at most `ρ · frob (dev X) + w`. -/
theorem dev_step_le (σ ρ w : ℝ) (X : Fin n → Fin d → ℝ) (M : Fin n → Fin n → ℝ) (c : Fin n → ℝ)
    (b : Fin d → ℝ) (hρ : 0 ≤ ρ) (hrow : ∀ j, ∑ k, M j k = 1) (hcol : ∀ k, ∑ j, M j k = 1)
    (hcontr : ∀ v : Fin n → ℝ, ∑ j, v j = 0 →
      ∑ k, (∑ j, M j k * v j) ^ 2 ≤ ρ ^ 2 * ∑ j, v j ^ 2)
    (hw : |σ| * Real.sqrt (∑ k, c k ^ 2) * Real.sqrt (∑ r, b r ^ 2) ≤ w) :
    frob (dev (Ops.hyperUpdate σ X M c b)) ≤ ρ * frob (dev X) + w := by
  sorry

/-- (5.3)–(5.4) on the executed stack. -/
theorem stack_disagreement (L : ℕ) (X : ℕ → Fin n → Fin d → ℝ) (M : ℕ → Fin n → Fin n → ℝ)
    (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (σ g hβ hγ W0 : ℝ) (hg : 0 < g) (hβpos : 0 < hβ)
    (hgβ : g * hβ ≤ 1) (hW0 : 0 ≤ W0) (hγ0 : 0 ≤ hγ)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l))
    (hrow : ∀ l j, ∑ k, M l j k = 1) (hcol : ∀ l k, ∑ j, M l j k = 1)
    (hcontr : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, M l j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2)
    (hw : ∀ l, |σ| * Real.sqrt (∑ k, c l k ^ 2) * Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0) :
    (∀ l ≤ L, frob (dev (X l)) ≤ (1 - g * hβ) ^ l * frob (dev (X 0)) + (W0 / g) * (hγ / hβ)) ∧
      hβ * ∑ l ∈ range L, frob (dev (X l)) ≤ (frob (dev (X 0)) + W0 * L * hγ) / g := by
  sorry

/-- (5.6): a zero-column-sum mixer derivative `Dm` (the derivative of a column-stochastic family)
acts on the stream only through its disagreement. -/
theorem feedback_le (X : Fin n → Fin d → ℝ) (Dm : Fin n → Fin n → ℝ) (δ : ℝ)
    (hzero : ∀ k, ∑ j, Dm j k = 0)
    (hop : ∀ v : Fin n → ℝ, ∑ k, (∑ j, Dm j k * v j) ^ 2 ≤ δ ^ 2 * ∑ j, v j ^ 2) (hδ : 0 ≤ δ) :
    frob (fun k r => ∑ j, Dm j k * X j r) ≤ δ * frob (dev X) := by
  sorry

/-- (5.6) summed over the stack: with `δ_l ≤ D_M α h^β`, the total feedback is at most
`(D_M α / g)(Y + W0 L h^γ)`; at `γ = 1` (`L h^γ = 1`) this is depth-free. -/
theorem stack_feedback (L : ℕ) (X : ℕ → Fin n → Fin d → ℝ) (M Dm : ℕ → Fin n → Fin n → ℝ)
    (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (σ g hβ hγ W0 DM α : ℝ) (hg : 0 < g) (hβpos : 0 < hβ)
    (hgβ : g * hβ ≤ 1) (hW0 : 0 ≤ W0) (hγ0 : 0 ≤ hγ) (hDM : 0 ≤ DM * α)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l))
    (hrow : ∀ l j, ∑ k, M l j k = 1) (hcol : ∀ l k, ∑ j, M l j k = 1)
    (hcontr : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, M l j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2)
    (hw : ∀ l, |σ| * Real.sqrt (∑ k, c l k ^ 2) * Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0)
    (hzero : ∀ l k, ∑ j, Dm l j k = 0)
    (hop : ∀ l (v : Fin n → ℝ), ∑ k, (∑ j, Dm l j k * v j) ^ 2 ≤ (DM * α * hβ) ^ 2 * ∑ j, v j ^ 2) :
    ∑ l ∈ range L, frob (fun k r => ∑ j, Dm l j k * X l j r) ≤
      (DM * α / g) * (frob (dev (X 0)) + W0 * L * hγ) := by
  sorry

/-- Witness: the uniform mixing `J` (all entries `1/n`) satisfies the hypotheses with `ρ = 0`
(`g h^β = 1`): it sends every zero-sum vector to zero. -/
theorem uniform_contracts (hn : 0 < n) (v : Fin n → ℝ) (hv : ∑ j, v j = 0) :
    ∑ k : Fin n, (∑ j, (1 / (n : ℝ)) * v j) ^ 2 ≤ 0 ^ 2 * ∑ j, v j ^ 2 := by
  sorry

end TensorEngine.HyperDepth
