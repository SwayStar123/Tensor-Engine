import TensorEngine.Proofs.VardimRate.BorelTails.Typical

open MeasureTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {H : TailScale}

/-- A fixed size cutoff is cheap even when the design filter does not force the minimum width to grow. -/
lemma Typical.large (A : Design mat tr σ φ θ) (k : ℕ) (hH : H.Valid) (L : ℝ) :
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

end TensorEngine.Programs.Measurable
