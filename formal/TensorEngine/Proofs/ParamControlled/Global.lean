import TensorEngine.Proofs.ParamControlled.Defs
import TensorEngine.Proofs.Programs.NonSmooth.Reg

open Filter MeasureTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {M : ℕ} {p : Spec M} {I : (ℕ → ℝ≥0∞) → Prop}

/-- P447b Lemma 2.1, explicit fourth-moment numerator for any admissible envelope index. -/
lemma lln_param_reg_rate {Θ : Type*} [SeminormedAddCommGroup Θ] {k : ℕ}
    {F : Θ → (Fin k → ℝ) → ℝ} {θ₀ : Θ}
    (hF : Measurable (F θ₀)) (D : (Fin k → ℝ) → ℝ) (hD : Measurable D)
    (hF4 : MemLp (F θ₀) 4 (stdPi k)) (hD4 : MemLp D 4 (stdPi k))
    (j : ℕ) (hdom : ∀ θ e, ‖θ - θ₀‖ ≤ 1 / ((j : ℝ) + 1) → |F θ e - F θ₀ e| ≤ D e)
    (ε : ℝ) (hε : 0 < ε) (hsmall : (∫ e, |D e| ∂(stdPi k)) ≤ ε / 3)
    (θ : ∀ n, (Fin n → Fin k → ℝ) → Θ) (R : ∀ n, Set (Fin n → Fin k → ℝ))
    (n : ℕ) (hn : 1 ≤ n) :
    Limits.weightLaw n k ({E | ε ≤ |(∑ i, F (θ n E) (E i)) / n -
      ∫ ξ, F θ₀ ξ ∂(stdPi k)|} \ R n) ≤
    Limits.weightLaw n k ({E | 1 / ((j : ℝ) + 1) ≤ ‖θ n E - θ₀‖} \ R n) +
      ENNReal.ofReal ((1539 * (∫ e, (F θ₀ e)^4 ∂(stdPi k)) + 405 * (∫ e, (D e)^4 ∂(stdPi k))) /
        (ε^4 * (n : ℝ)^2)) := by
  sorry

/-- P447b Lemma 2.1: the regular LLN with a common exceptional event removed. -/
lemma lln_param_reg_off_rank {Θ : Type*} [SeminormedAddCommGroup Θ] {k : ℕ}
    {F : Θ → (Fin k → ℝ) → ℝ} {θ₀ : Θ} (hF : LocReg F θ₀)
    (θ : ∀ n, (Fin n → Fin k → ℝ) → Θ) (R : ∀ n, Set (Fin n → Fin k → ℝ))
    (ε : ℝ) (hε : 0 < ε) :
    ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n ≥ 1,
      Limits.weightLaw n k ({E | ε ≤ |(∑ i, F (θ n E) (E i)) / n -
        ∫ ξ, F θ₀ ξ ∂(stdPi k)|} \ R n) ≤
      Limits.weightLaw n k ({E | δ ≤ ‖θ n E - θ₀‖} \ R n) + C / (n : ℝ≥0∞)^2 := by
  sorry

/-- The fourth-moment regular LLN in a rate ideal. -/
lemma lln_param_reg_I {Θ : Type*} [SeminormedAddCommGroup Θ] {k : ℕ} (hI : RateIdeal I 2)
    {F : Θ → (Fin k → ℝ) → ℝ} {θ₀ : Θ} (hF : LocReg F θ₀)
    (θ : ∀ n, (Fin n → Fin k → ℝ) → Θ)
    (hθ : ∀ δ > 0, I fun n => Limits.weightLaw n k {E | δ ≤ ‖θ n E - θ₀‖}) :
    CvI I (fun n => Limits.weightLaw n k) (fun n E => (∑ i, F (θ n E) (E i)) / n)
      (∫ ξ, F θ₀ ξ ∂(stdPi k)) := by
  sorry

/-- Interface for the shared rate-stage calculus specialised to LocReg. -/
lemma thetaHatA_cvI (hI : RateIdeal I 2) (hA : p.Global) {k : ℕ} (hk : k ≤ p.K)
    (hP : p.pivots I k) :
    ∀ k' ≤ k, ∀ s t q, CvI I (fun n => Limits.weightLaw n k')
      (fun _ E => thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k' E s t q) (p.star k' s t q) := by
  sorry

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
