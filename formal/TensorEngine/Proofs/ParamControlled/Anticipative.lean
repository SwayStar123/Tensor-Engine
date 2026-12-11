-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.DrivenStep

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {M l : ℕ} (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

lemma driven_stage (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center)
    (S : Set ℕ) (hS : DrivenOpp e W Θ S)
    (hf : PrefixFree e S)
    (hi : ∀ a < e.K, Admissible S 2 (e.φ a) ((fun b => e.limit.mstar b), e.center) (e.limit.row a))
    (hm : ∀ b ≤ e.K, Admissible S 1 (e.ψ b) ((fun c => e.limit.mstar c), e.center) (e.limit.row b)) :
    ∀ a ≤ e.K, DrivenStage e W Θ S a := by
  intro a ha
  induction a with
  | zero => exact driven_stage_zero e W Θ he hΘ S
  | succ a ih =>
    exact driven_stage_succ e W Θ he hΘ S hS hf hi hm ha (ih (Nat.le_of_succ_le ha))

lemma driven_test_readout (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center)
    (S : Set ℕ) (h : DrivenStage e W Θ S e.K) (f : e.Test)
    (hf : Admissible S 1 f ((fun b => e.limit.mstar b), e.center) (e.limit.row e.K)) :
    CvI ProbRate (fun _ => P) (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f) := by
  sorry

/-- P447b R3, F7(a)–(b): anticipative Θ only for a Θ-free executed prefix; rank only in condition (ii). -/
theorem driven_mixed_master (he : ExtLocal e)
    (hΘ : ParamCvI ProbRate P Θ e.center) (S : Set ℕ) (hS : DrivenOpp e W Θ S)
    (hf : PrefixFree e S)
    (hi : ∀ a < e.K, Admissible S 2 (e.φ a) ((fun b => e.limit.mstar b), e.center) (e.limit.row a))
    (hm : ∀ b ≤ e.K, Admissible S 1 (e.ψ b) ((fun c => e.limit.mstar c), e.center) (e.limit.row b)) :
    DrivenStage e W Θ S e.K ∧ ∀ f : e.Test,
      Admissible S 1 f ((fun b => e.limit.mstar b), e.center) (e.limit.row e.K) →
      CvI ProbRate (fun _ => P) (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f) :=
  let h := driven_stage e W Θ he hΘ S hS hf hi hm e.K le_rfl
  ⟨h, driven_test_readout e W Θ he hΘ S h⟩

/-- P447b standalone empty-S R3 (also Prop 1.9(3)); no independence or rank assumption. -/
theorem linQuad_master (he : ExtLocal e)
    (hΘ : ParamCvI ProbRate P Θ e.center)
    (hi : ∀ a < e.K, DegreeAtMost 1 (e.φ a) ((fun b => e.limit.mstar b), e.center))
    (hm : ∀ b ≤ e.K, DegreeAtMost 2 (e.ψ b) ((fun c => e.limit.mstar c), e.center)) :
    DrivenStage e W Θ ∅ e.K ∧ ∀ f : e.Test, e.LocalTest f →
      DegreeAtMost 2 f ((fun b => e.limit.mstar b), e.center) →
      CvI ProbRate (fun _ => P) (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f) := by
  have h := driven_mixed_master e W Θ he hΘ ∅
    (fun _ _ hc => False.elim hc) (fun _ _ hc => False.elim hc)
    (fun a ha => empty_admissible (he.inputs a ha) (hi a ha) (Or.inr rfl) rfl)
    (fun b hb => empty_admissible (he.moments b hb) (hm b hb) (Or.inl rfl) rfl)
  exact ⟨h.1, fun f hf hd => h.2 f (empty_admissible hf hd (Or.inl rfl) rfl)⟩

#print axioms linQuad_master
#print axioms driven_mixed_master

end TensorEngine.Programs.GenX.ParamControlled
