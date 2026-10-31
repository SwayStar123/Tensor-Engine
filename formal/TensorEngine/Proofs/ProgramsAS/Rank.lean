/- Rank stability with rate: `RankStableI ProbRate` is `RankStableG`; non-degeneracy
   and degenerate-use moment-freeness give `RankStableI I` for every rate ideal (the pivot events are empty, hence
   in I by `RateIdeal.zero`), and `RankStableI I` gives `RankStableG` (rate ideals are null). -/
import TensorEngine.Proofs.Programs.Degenerate.Rank
import TensorEngine.Proofs.ProgramsAS.Ideal

open MeasureTheory

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs Programs.GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  {I : (ℕ → ENNReal) → Prop}

lemma rankStableI_of_nonDegenerate {K : ℕ} (h : NonDegenerateG mat tr σ φ ψ K) : RankStableI I mat tr σ φ ψ K :=
  fun u j huj hjK hm h0 => absurd h0 (h u j huj hjK hm)

lemma rankStableI_of_degMomentFree (hI : RateIdeal I) (hφ : JointPL φ) (hψ : JointPL ψ) {K : ℕ}
    (hMF : DegMomentFree mat tr σ φ ψ K) : RankStableI I mat tr σ φ ψ K := by
  intro u j huj hjK _ h0
  obtain ⟨β, hβ⟩ := exact_of_momentFree mat tr σ hφ hψ hMF u (huj.trans hjK) h0
  refine hI.measure_zero fun n => ?_
  have he : {Ws : Idx M n → ℝ | empPivot mat tr σ φ ψ n u Ws ≠ 0} = ∅ := by
    ext Ws
    simp only [Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_not]
    exact empPivot_eq_zero_of_rel mat tr σ φ ψ Ws β (hβ n Ws)
  rw [he, measure_empty]

lemma rankStableG_of_rankStableI (hI : RateIdeal I) {K : ℕ} (h : RankStableI I mat tr σ φ ψ K) :
    RankStableG mat tr σ φ ψ K :=
  fun u j huj hjK hm h0 => hI.null (h u j huj hjK hm h0)

end TensorEngine.ProgramsAS
