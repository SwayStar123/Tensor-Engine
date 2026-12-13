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
  let c : (Fin (e.K + 1) → ℝ) × (Fin l → ℝ) := ((fun b => e.limit.mstar b), e.center)
  let m (n : ℕ) (ω : Ω) : (Fin (e.K + 1) → ℝ) × (Fin l → ℝ) :=
    ((fun b => (e.atParam (Θ n ω)).moment e.K b n (W.weights n ω)), Θ n ω)
  let g := f c
  have hg : NonSmooth.PB g := by
    obtain ⟨δ, hδ, C, q, hC, hb⟩ := hf.1.growth
    refine ⟨hf.1.measurable.comp (measurable_const.prodMk measurable_id), C, q, hC, fun u => hb c u ?_⟩
    change ‖c - c‖ ≤ δ
    simpa only [sub_self, norm_zero] using hδ.le
  have hm := CvI.norm_pi rateClosed_probRate fun b : Fin (e.K+1) => h.1 b (Nat.lt_succ_iff.mp b.isLt)
  have hnear : ParamClose (fun _ => P) m c := by
    intro ε hε
    refine rateClosed_probRate.mono (fun n => (measure_mono fun ω hω => ?_).trans (measure_union_le _ _))
      (rateClosed_probRate.add (hm ε hε) (hΘ ε hε))
    have heω : ε ≤ ‖m n ω - c‖ := hω
    rw [Prod.norm_def, le_max_iff] at heω
    simpa only [m, c, Prod.fst_sub, Prod.snd_sub, Set.mem_union, Set.mem_ofPred_eq, sub_zero,
      abs_of_nonneg (norm_nonneg _)] using heω
  have hA := extLocal_freeze e he
  have hF := coupled_frozen_readout e W hA (frozen_readout e.limit hA le_rfl)
  have hsplit := goodBad_split_mixed (Or.inl rfl) hf hF (limit_row_integrable e le_rfl hA) hnear h.2.1 h.2.2
  let B (n : ℕ) (ω : Ω) := (∑ i, g (drivenFrozen e W e.K n ω i)) / n
  have hB : CvI ProbRate (fun _ => P) B (e.expect f) := hF g hg
  have hdiff : CvI ProbRate (fun _ => P)
      (fun n ω => e.average f (Θ n ω) n (W.weights n ω) - B n ω) 0 := by
    refine CvI.zero_of_abs_le rateClosed_probRate hsplit fun n ω => ?_
    change |(∑ i, f (m n ω) (drivenRows e W Θ e.K n ω i)) / n -
      (∑ i, g (drivenFrozen e W e.K n ω i)) / n| ≤ _
    have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    rw [← sub_div, abs_div, abs_of_nonneg hn, ← Finset.sum_sub_distrib]
    simp only [readError, pow_one]
    let D (i : Fin n) := f (m n ω) (drivenRows e W Θ e.K n ω i) - g (drivenFrozen e W e.K n ω i)
    change |∑ i, D i| / n ≤ (∑ i, |D i|) / n
    exact div_le_div_of_nonneg_right (Finset.abs_sum_le_sum_abs D Finset.univ) hn
  have hsum := hdiff.add rateClosed_probRate hB
  rw [zero_add] at hsum
  exact hsum.congr fun n ω => sub_add_cancel _ _

/-- Anticipative parameters preserve the mixed readout under a parameter-free selected prefix and opposite-class pivot control. -/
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

/-- Linear-growth inputs and quadratic-growth readouts without rank or independence assumptions. -/
theorem linQuad_master (he : ExtLocal e)
    (hΘ : ParamCvI ProbRate P Θ e.center)
    (hi : ∀ a < e.K, DegreeAtMost 1 (e.φ a) ((fun b => e.limit.mstar b), e.center))
    (hm : ∀ b ≤ e.K, DegreeAtMost 2 (e.ψ b) ((fun c => e.limit.mstar c), e.center)) :
    DrivenStage e W Θ ∅ e.K ∧ ∀ f : e.Test, e.LocalTest f →
      DegreeAtMost 2 f ((fun b => e.limit.mstar b), e.center) →
      CvI ProbRate (fun _ => P) (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f) := by
  have h := driven_mixed_master e W Θ he hΘ ∅
    (fun _ _ hc => False.elim hc) (fun _ _ hc => False.elim hc)
    (fun a ha => degree_admissible ∅ (Or.inr rfl) rfl (he.inputs a ha) (hi a ha))
    (fun b hb => degree_admissible ∅ (Or.inl rfl) rfl (he.moments b hb) (hm b hb))
  exact ⟨h.1, fun f hf hd => h.2 f (degree_admissible ∅ (Or.inl rfl) rfl hf hd)⟩

#print axioms linQuad_master
#print axioms driven_mixed_master

end TensorEngine.Programs.GenX.ParamControlled
