-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.StageAverages
import TensorEngine.Proofs.Programs.NonSmooth.Reg

open Filter MeasureTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {M : ℕ} {p : Spec M} {I : (ℕ → ℝ≥0∞) → Prop}

/-- Assemble convergence stage by stage from the independent new-row slots. -/
lemma thetaHatA_cvI (hI : RateIdeal I 2) (hA : p.Global) {k : ℕ} (hk : k ≤ p.K)
    (hP : p.pivots I k) :
    ∀ k' ≤ k, StageCvI p I k' := by
  intro k' hk'
  induction k' with
  | zero => intro s; exact s.elim0
  | succ a ih =>
    have ha : a < p.K := hk'.trans hk
    have h := ih (Nat.le_of_succ_le hk')
    have hOK : p.pivots I (a+1) :=
      fun u j hu hj hua hm => hP u j hu hj (hua.trans_le hk') hm
    refine stageCvI_grow p I hI h fun q => ?_
    fin_cases q
    · exact stageSlot_zero p hI hA ha hOK h
    · exact stageSlot_noise p hI hA ha h
    · exact stageSlot_transpose p hI hA ha h (stageGram_cholesky p hI hA ha hOK h)
    · exact stageSlot_inverse p hI hA ha hOK h
    · exact stageSlot_moment p hI hA ha h

/-- Stagewise moment readout from convergence of its resampled parameter array. -/
lemma moment_cvI_of_theta (hI : RateIdeal I 2) (hA : p.Global) {k : ℕ} (hk : k ≤ p.K)
    (hθ : ∀ s t q, CvI I (fun n => Limits.weightLaw n k)
      (fun _ E => thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k E s t q) (p.star k s t q)) :
    ∀ b ≤ k, CvI I (matsLaw M) (p.moment k b) (p.mstar b) := by
  sorry

/-- Row readout by transport of the regular LLN. -/
lemma row_cvI_of_theta (hI : RateIdeal I 2) (hA : p.Global) {k : ℕ} (hk : k ≤ p.K)
    (hθ : ∀ s t q, CvI I (fun n => Limits.weightLaw n k)
      (fun _ E => thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k E s t q) (p.star k s t q))
    (f : (Fin k → ℝ) → ℝ) (hm : Measurable f) (hr : RegAt f (p.row k)) :
    CvI I (matsLaw M) (fun n W => (∑ i, f (p.rows k n W i)) / n)
      (∫ ξ, f (p.row k ξ) ∂(stdPi k)) := by
  sorry

/-- The moment-reading readout uses ParG K × ℝ, adding the final moment to the stored ones. -/
lemma readout_cvI_of_theta (hI : RateIdeal I 2) (hA : p.Global)
    (hθ : ∀ s t q, CvI I (fun n => Limits.weightLaw n p.K)
      (fun _ E => thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K p.K E s t q) (p.star p.K s t q))
    (f : p.Test) (hf : p.GlobalTest f) :
    CvI I (matsLaw M) (p.average f) (p.expect f) := by
  sorry

/-- P447b Thm 2.2a, packaged as GlobalStage plus convergence of the resampled parameters. -/
theorem global_stage_rate (hI : RateIdeal I 2) :
    GlobalStage I ∧ (∀ {M : ℕ} (p : Spec M), p.Global → ∀ k ≤ p.K, p.pivots I k →
      ∀ k' ≤ k, ∀ s t q, CvI I (fun n => Limits.weightLaw n k')
        (fun _ E => thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k' E s t q) (p.star k' s t q)) := by
  refine ⟨?_, fun _ hA _ hk hP => thetaHatA_cvI hI hA hk hP⟩
  intro M p hA k hk hP
  have hθ := thetaHatA_cvI hI hA hk hP k le_rfl
  refine ⟨moment_cvI_of_theta hI hA hk hθ, row_cvI_of_theta hI hA hk hθ, ?_⟩
  rintro rfl
  exact readout_cvI_of_theta hI hA hθ

/-- P447b Thm 1.4, the probability instance (including the m_K-reading tests). -/
theorem global_stage_prob :
    GlobalStage ProbRate ∧ (∀ {M : ℕ} (p : Spec M), p.Global → ∀ k ≤ p.K, p.pivots ProbRate k →
      ∀ k' ≤ k, ∀ s t q, CvI ProbRate (fun n => Limits.weightLaw n k')
        (fun _ E => thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k' E s t q) (p.star k' s t q)) :=
  global_stage_rate rateIdeal_probRate

#print axioms global_stage_rate
#print axioms global_stage_prob

end TensorEngine.Programs.GenX.ParamControlled
