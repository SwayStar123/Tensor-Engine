import TensorEngine.Proofs.VardimRate.BorelTails.Typical

open MeasureTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {H : TailScale} {k : ℕ}

/-- A fixed size cutoff is cheap even when the design filter does not force the minimum width to grow. -/
lemma Typical.large (A : Design mat tr σ φ θ) (k : ℕ) (hH : H.Valid) {L : ℝ} (hL : 0 ≤ L) :
    Typical A H k fun z _ => L ≤ (A.m z : ℝ) := by
  refine ⟨Real.exp (H.eval L),Real.exp_pos _,1,one_pos,Eventually.of_forall fun z => ?_⟩
  have : IsProbabilityMeasure (Limits.weightLaw (A.N z) k) := by
    unfold Limits.weightLaw
    infer_instance
  by_cases h : L ≤ (A.m z : ℝ)
  · simp [h]
  refine prob_le_one.trans ?_
  rw [← ENNReal.ofReal_one,← Real.exp_add,one_mul]
  exact ENNReal.ofReal_le_ofReal (Real.one_le_exp_iff.2
    (by linarith [H.eval_mono hH (Nat.cast_nonneg _) (not_le.1 h).le]))

/-- An exponential bound in active width dominates both seed scales. -/
lemma Cheap.exponential (A : Design mat tr σ φ θ) (hH : H.Valid) {b : ℝ} (hb : 0 < b) :
    Cheap A H (fun z => ENNReal.ofReal (2*Real.exp (-(b*A.m z)))) := by
  obtain ⟨B,hB,hs⟩ := H.slope hH
  let L := B * H.eval 1 + 1
  have hL : 0 < L := add_pos_of_nonneg_of_pos (mul_nonneg hB.le (H.nonneg zero_le_one)) one_pos
  refine ⟨2,zero_lt_two,b/L,div_pos hb hL,Eventually.of_forall fun z => ?_⟩
  have hm : (1:ℝ) ≤ A.m z := by exact_mod_cast A.m_pos z
  have h : H.eval (A.m z) ≤ L * A.m z := by
    unfold L
    linarith [hs _ hm 1 zero_le_one hm]
  refine ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2
    (neg_le_neg ?_)) zero_le_two)
  exact (mul_le_mul_of_nonneg_left h (div_pos hb hL).le).trans_eq
    (by rw [← mul_assoc,div_mul_cancel₀ _ hL.ne'])

/-- Condition only on the prefix, so its bad probability is paid once. -/
lemma cheap_sections (hH : H.Valid) {b : ℝ} (hb : 0 < b)
    (T : ∀ z, Set (Fin (A.N z) → Fin (k+1) → ℝ)) (hm : ∀ z, MeasurableSet (T z))
    (ht : Typical A H k fun z e => stdPi (A.N z) {w | snocCol (e,w) ∈ T z} ≤
      ENNReal.ofReal (2*Real.exp (-(b*A.m z)))) :
    Cheap A H fun z => Limits.weightLaw (A.N z) (k+1) (T z) := by
  obtain ⟨S,hs,hc,he⟩ := ht.measurable
  refine (hc.add (Cheap.exponential A hH hb)).mono fun z => ?_
  let V := initCol ⁻¹' S z
  have hV : MeasurableSet V := measurable_initCol _ _ (hs z)
  refine le_trans (measure_mono (t := Vᶜ ∪ V ∩ T z) (fun x hx => by
    by_cases h : x ∈ V
    · exact Or.inr ⟨h,hx⟩
    exact Or.inl h)) ((measure_union_le _ _).trans (add_le_add ?_ ?_))
  · exact (weightLaw_initCol_compl (hs z)).le
  have hT := hV.inter (hm z)
  rw [weightLaw_eq_snocCol, Measure.map_apply (measurable_snocCol _ _) hT,
    Measure.prod_apply ((measurable_snocCol _ _) hT)]
  have : IsProbabilityMeasure (Limits.weightLaw (A.N z) k) := by
    unfold Limits.weightLaw
    infer_instance
  refine le_trans (b := ∫⁻ _ : Fin (A.N z) → Fin k → ℝ,
      ENNReal.ofReal (2*Real.exp (-(b*A.m z))) ∂Limits.weightLaw (A.N z) k)
    (lintegral_mono fun e => ?_) (by simp)
  by_cases h : e ∈ S z
  · exact (measure_mono fun w hw => hw.2).trans (he z e h)
  · refine le_trans (measure_mono (t := ∅) ?_) (by simp)
    intro w hw
    exact h (by simpa only [V,Set.mem_preimage,initCol_snocCol] using hw.1)

end TensorEngine.Programs.Measurable
