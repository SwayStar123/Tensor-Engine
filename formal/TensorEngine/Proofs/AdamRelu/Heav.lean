/- Mean-square closeness through a unit step (relu') for the closeness vectors of the Adam programs.

   `close_heav`: if X, X' are close and the tent averages of X' converge to constants that are small for small δ
   (the limit law of X' has no atom at 0, `exists_tent_small`), then heav ∘ X and heav ∘ X' are close
   (`ms_heav_le`, `Programs/NonSmooth/Tent.lean`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.InProb.Vec
import TensorEngine.Proofs.Programs.NonSmooth.Tent

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open Stab InProb GenX.NonSmooth

variable {M : ℕ}

/-- **Closeness through a step**: if X, X' are close in mean square and the tent averages of X' converge to
    constants that are small for small δ, then heav ∘ X and heav ∘ X' are close in mean square. -/
lemma close_heav {X X' : RVec M} (hc : Close X X')
    (hT : ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∃ cδ : ℝ, cδ ≤ ε ∧
      ToConst (M := M) (fun n Ws => (∑ i, tent δ (X' n Ws i)) / n) cδ) :
    Close (fun n Ws i => heav (X n Ws i)) (fun n Ws i => heav (X' n Ws i)) := by
  rw [Close, msToZero_iff]
  intro ε hε
  obtain ⟨δ, hδ, cδ, hcδ, hTc⟩ := hT (ε / 4) (by positivity)
  have hA := hTc (ε / 4) (by positivity)
  have hB := (msToZero_iff.1 hc) (ε * δ ^ 2 / 2) (by positivity)
  refine tendsto_measure_zero_of_subset (fun n Ws hW => ?_) hA hB
  by_contra hcon
  simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hcon
  obtain ⟨h1, h2⟩ := hcon
  have hW' : ε ≤ ms (fun i => heav (X n Ws i) - heav (X' n Ws i)) := by
    have := hW
    simp only [Set.mem_setOf_eq] at this
    rwa [abs_of_nonneg (ms_nonneg _)] at this
  have hk := ms_heav_le (n := n) hδ (X n Ws) (X' n Ws)
  have h3 : (∑ i, tent δ (X' n Ws i)) / n < ε / 4 + cδ := by
    have := (abs_lt.1 h1).2
    linarith
  have h4 : ms (fun i => X n Ws i - X' n Ws i) / δ ^ 2 < ε / 2 := by
    rw [div_lt_iff₀ (by positivity)]
    rw [abs_of_nonneg (ms_nonneg _)] at h2
    linarith
  linarith

end TensorEngine.Programs.AdamRelu
