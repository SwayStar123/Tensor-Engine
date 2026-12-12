/- Yang rank stability for jointly pseudo-Lipschitz programs. -/
import TensorEngine.Proofs.ParamControlled.ModesRank

open MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (Idx cls cholRec matsLaw stdPi LocPL)
open Programs.GenX

open Programs.GenX.ParamControlled

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
variable {mat tr σ}

theorem rankStableG_of_yang (hφ : JointPL φ) (hψ : JointPL ψ) {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] (W : ∀ n, Ω → Idx M n → ℝ) (hW : ∀ n, Measurable (W n))
    (hlaw : ∀ n, P.map (W n) = matsLaw M n) {K : ℕ} (hY : YangRankStable mat tr σ φ ψ P W K) :
    RankStableG mat tr σ φ ψ K := by
  let p : Spec M := ⟨mat, tr, σ, φ, ψ, K⟩
  exact rank_of_yang_A p ⟨W, hW, hlaw⟩ (global_to_local p (classA_of_jointPL p hφ hψ)) hY

theorem rankStableI_summable_of_yang (hφ : JointPL φ) (hψ : JointPL ψ) {K : ℕ}
    (hY : YangRankStable mat tr σ φ ψ (Measure.infinitePi fun n => matsLaw M n) (fun n ω => ω n) K) :
    Rate.RankStableI Rate.SummableRate mat tr σ φ ψ K := by
  let p : Spec M := ⟨mat, tr, σ, φ, ψ, K⟩
  exact rank_summable_of_yang_A p (global_to_local p (classA_of_jointPL p hφ hψ)) hY

variable (mat tr σ)

theorem rankStableI_summable_of_yangCond (hφ : JointPL φ) (hψ : JointPL ψ) {K : ℕ}
    (hY : YangRankStableCond mat tr σ φ ψ (Measure.infinitePi fun n => matsLaw M n) (fun n ω => ω n) K) :
    Rate.RankStableI Rate.SummableRate mat tr σ φ ψ K := by
  let p : Spec M := ⟨mat, tr, σ, φ, ψ, K⟩
  exact rank_summable_of_yangCond_A p (global_to_local p (classA_of_jointPL p hφ hψ)) hY

end TensorEngine.ProgramsAS
