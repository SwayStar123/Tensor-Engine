/- Abstract mean-value and oscillation lemmas used by the Sinkhorn sensitivity proof. -/
import TensorEngine.Proofs.SinkhornSensitivity.Defs
import Mathlib.Analysis.Calculus.MeanValue

namespace TensorEngine.SinkhornSensitivity

variable {n : ℕ}

/-- Pairwise increments are controlled by a uniform bound on derivative differences. -/
theorem pair_mvt {ι : Type*} (f f' : ι → ℝ → ℝ) (c : ℝ)
    (hd : ∀ r, ∀ s ∈ Set.Icc (0 : ℝ) 1, HasDerivAt (f r) (f' r s) s)
    (hc : ∀ s ∈ Set.Icc (0 : ℝ) 1, ∀ r r', |f' r s - f' r' s| ≤ c) :
    ∀ r r', |(f r 1 - f r 0) - (f r' 1 - f r' 0)| ≤ c := by
  intro r r'
  have hderiv : ∀ s ∈ Set.Icc (0 : ℝ) 1,
      HasDerivWithinAt (fun t => f r t - f r' t) (f' r s - f' r' s)
        (Set.Icc (0 : ℝ) 1) s := by
    intro s hs
    exact ((hd r s hs).sub (hd r' s hs)).hasDerivWithinAt
  have h := norm_image_sub_le_of_norm_deriv_le_segment_01' hderiv
    (fun s hs => by
      rw [Real.norm_eq_abs]
      exact hc s (Set.Ico_subset_Icc_self hs) r r')
  rw [Real.norm_eq_abs] at h
  convert h using 1
  ring_nf

/-- A scalar increment is controlled by a uniform bound on its derivative. -/
theorem coord_mvt (g g' : ℝ → ℝ) (c : ℝ)
    (hd : ∀ s ∈ Set.Icc (0 : ℝ) 1, HasDerivAt g (g' s) s)
    (hc : ∀ s ∈ Set.Icc (0 : ℝ) 1, |g' s| ≤ c) :
    |g 1 - g 0| ≤ c := by
  have h := norm_image_sub_le_of_norm_deriv_le_segment_01'
    (fun s hs => (hd s hs).hasDerivWithinAt)
    (fun s hs => by
      rw [Real.norm_eq_abs]
      exact hc s (Set.Ico_subset_Icc_self hs))
  simpa [Real.norm_eq_abs] using h

/-- The coordinate-pair formulation is equivalent to oscillation of a state difference. -/
theorem oscLe_of_pairs (z z' : State n) (d : ℝ) :
    (∀ r r' : Fin n ⊕ Fin n,
      |(Sum.elim z.1 z.2 r - Sum.elim z'.1 z'.2 r) -
        (Sum.elim z.1 z.2 r' - Sum.elim z'.1 z'.2 r')| ≤ d) ↔
      OscLe (z - z') d := by
  have helim (r : Fin n ⊕ Fin n) :
      Sum.elim (z - z').1 (z - z').2 r =
        Sum.elim z.1 z.2 r - Sum.elim z'.1 z'.2 r := by
    rcases r with r | r <;> rfl
  constructor
  · intro h a b
    rw [helim, helim]
    exact h a b
  · intro h a b
    rw [← helim, ← helim]
    exact h a b

#print axioms pair_mvt
#print axioms coord_mvt
#print axioms oscLe_of_pairs

end TensorEngine.SinkhornSensitivity
