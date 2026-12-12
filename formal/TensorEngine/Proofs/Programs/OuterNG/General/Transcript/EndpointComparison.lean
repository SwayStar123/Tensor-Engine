import TensorEngine.Proofs.Programs.OuterNG.General.Reduce
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.History

/-! Trace-cost bounds for removing the Gaussian part at the angular cutoff. -/

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

lemma matMul_trace_le_rows (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (K : ℕ)
    (x y : PrimitiveDraw M V n) :
    traceDistance (matMulOutputs P K c x) (matMulOutputs P K c y) ≤
      traceDistance (P.rows K c x) (P.rows K c y) := by
  unfold traceDistance
  refine Real.sqrt_le_sqrt ?_
  calc
    _ ≤ ∑ k : Fin K, Stab.ms (fun i => P.rows K c x i (Fin.castAdd K k) - P.rows K c y i (Fin.castAdd K k)) := by
      refine Finset.sum_le_sum fun k _ => ?_
      cases h : P.step k <;> simp [matMulOutputs,h,Stab.ms] <;> positivity
    _ ≤ _ := by
      rw [Fin.sum_univ_add]
      exact le_add_of_nonneg_right (Finset.sum_nonneg fun i _ => by unfold Stab.ms; positivity)

lemma opNorm_le_entry_sum (A : Fin n → Fin n → ℝ) : Univ.opNorm A ≤ ∑ i, ∑ j, |A i j| := by
  let L := Matrix.toEuclideanCLM (𝕜 := ℝ) (Matrix.of A)
  change ‖L‖ ≤ _
  have hA : 0 ≤ ∑ i, ∑ j, |A i j| :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => abs_nonneg _
  refine ContinuousLinearMap.opNorm_le_bound L hA fun v => ?_
  have hv (i : Fin n) : |L v i| ≤ (∑ j, |A i j|) * ‖v‖ := by
    change |((Matrix.of A).mulVec (WithLp.ofLp v)) i| ≤ _
    rw [Matrix.mulVec,dotProduct,Finset.sum_mul]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left (PiLp.norm_apply_le v j) (abs_nonneg _)
  rw [EuclideanSpace.norm_eq]
  refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
  calc
    _ = ∑ i, |L v i|^2 := by simp [Real.norm_eq_abs]
    _ ≤ ∑ i, ((∑ j, |A i j|)*‖v‖)^2 :=
      Finset.sum_le_sum fun i _ => pow_le_pow_left₀ (abs_nonneg _) (hv i) _
    _ ≤ _ := by
      rw [Finset.sum_mul]
      exact Finset.sum_sq_le_sq_sum_of_nonneg fun i _ => by positivity

lemma maxOpNormDiff_le_entry_sum (hn : 1 ≤ n) (x y : PrimitiveDraw M V n) :
    maxOpNormDiff x y ≤ ∑ e : Idx M n, |x.2 e-y.2 e| := by
  unfold maxOpNormDiff
  refine (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _)).2 fun w => ?_
  rw [Real.norm_of_nonneg (matOpNormDiff_nonneg x y w)]
  refine (opNorm_le_entry_sum _).trans ?_
  have hs : 1 ≤ Real.sqrt (n : ℝ) := Real.one_le_sqrt.mpr (by exact_mod_cast hn)
  rw [Fintype.sum_prod_type]
  refine le_trans ?_ (Finset.single_le_sum (f := fun w : Fin M => ∑ p : Fin n × Fin n, |x.2 (w,p)-y.2 (w,p)|)
    (fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _) (Finset.mem_univ w))
  rw [Fintype.sum_prod_type]
  refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
  rw [abs_div,abs_of_nonneg (Real.sqrt_nonneg _)]
  exact div_le_self (abs_nonneg _) hs

lemma measurable_maxOpNormDiff (M V n : ℕ) :
    Measurable fun z : PrimitiveDraw M V n × PrimitiveDraw M V n => maxOpNormDiff z.1 z.2 := by
  unfold maxOpNormDiff matOpNormDiff
  refine (measurable_pi_iff.2 fun w => Univ.continuous_opNorm.measurable.comp
    (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_)).norm
  change Measurable fun z : PrimitiveDraw M V n × PrimitiveDraw M V n =>
    (z.1.2 (w,i,j)-z.2.2 (w,i,j))/Real.sqrt n
  exact (((measurable_pi_apply _).comp (measurable_snd.comp measurable_fst)).sub
    ((measurable_pi_apply _).comp (measurable_snd.comp measurable_snd))).div_const _

lemma lambda_rate (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (E₀ : EntryLaws M) : OTilde (fun n => drawLaw E₀ V n) 0 fun _ x => Lambda P K c x := by
  refine (lambda_pow_otilde hs hs E₀ c 1).mono (fun n => (measurable_Lambda P K c n).aestronglyMeasurable) ?_
  intro n x
  have hl := one_le_Lambda P K c x
  rw [abs_of_nonneg (zero_le_one.trans hl),pow_one]
  linarith [norm_nonneg c]

/-- Endpoint perturbation transfers a matrix operator-norm rate to the marked transcript. -/
lemma endpoint_rate (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K) (c : Fin d → ℝ)
    (E E' : EntryLaws M) {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
    {F G : ∀ n, Ω n → PrimitiveDraw M V n}
    (hF : ∀ n, MeasurePreserving (F n) (μ n) (drawLaw E V n))
    (hG : ∀ n, MeasurePreserving (G n) (μ n) (drawLaw E' V n))
    (hm : ∀ n ω, (F n ω).1 = (G n ω).1) {a : ℝ}
    (hD : OTilde μ a fun n ω => maxOpNormDiff (F n ω) (G n ω)) :
    OTilde μ a fun n ω => traceDistance (matMulOutputs P K c (F n ω)) (matMulOutputs P K c (G n ω)) := by
  obtain ⟨C,d,hC,hpert⟩ := lemma_trunc_a P K
  let L := fun n ω => 1+‖c‖+Lambda P K c (F n ω)+Lambda P K c (G n ω)
  have hFm (n : ℕ) := (measurable_Lambda P K c n).comp (hF n).measurable
  have hGm (n : ℕ) := (measurable_Lambda P K c n).comp (hG n).measurable
  have hLm (n : ℕ) : Measurable (L n) := ((measurable_const.add (hFm n)).add (hGm n))
  have hL0 (n : ℕ) (ω : Ω n) : 0 ≤ L n ω := by
    dsimp [L]
    linarith [one_le_Lambda P K c (F n ω),one_le_Lambda P K c (G n ω),norm_nonneg c]
  have hL : OTilde μ 0 L :=
    ((OTilde.const (ν := μ) (1+‖c‖)).add
      (OTilde.comp hF (fun n => (measurable_Lambda P K c n).aestronglyMeasurable) (lambda_rate P hs c E))).add
      (OTilde.comp hG (fun n => (measurable_Lambda P K c n).aestronglyMeasurable) (lambda_rate P hs c E'))
  have hPow : OTilde μ 0 fun n ω => L n ω ^ d := by
    by_cases hd : d = 0
    · subst d; simpa using OTilde.const (ν := μ) 1
    · simpa [mul_zero,abs_of_nonneg (hL0 _ _)] using hL.pow (fun n => (hLm n).aestronglyMeasurable) d (Nat.pos_of_ne_zero hd)
  have hProd := (OTilde.const (ν := μ) C).mul hPow (fun _ => aestronglyMeasurable_const)
    (fun n => ((hLm n).pow_const d).aestronglyMeasurable)
  have hh := hProd.mul hD (fun n => (((hLm n).pow_const d).const_mul C).aestronglyMeasurable)
    (fun n => ((measurable_maxOpNormDiff M V n).comp ((hF n).measurable.prodMk (hG n).measurable)).aestronglyMeasurable)
  have hdist (n : ℕ) : Measurable fun ω => traceDistance (matMulOutputs P K c (F n ω)) (matMulOutputs P K c (G n ω)) :=
    measurable_traceDistance_comp ((measurable_matMulOutputs P K c n).comp (hF n).measurable)
      ((measurable_matMulOutputs P K c n).comp (hG n).measurable)
  refine (by simpa only [zero_add] using hh : OTilde μ a
    (fun n ω => C * L n ω^d * maxOpNormDiff (F n ω) (G n ω))).mono
    (fun n => (hdist n).aestronglyMeasurable) fun n ω => ?_
  have hpos : 0 ≤ traceDistance (matMulOutputs P K c (F n ω)) (matMulOutputs P K c (G n ω)) := Real.sqrt_nonneg _
  rw [abs_of_nonneg hpos]
  exact (matMul_trace_le_rows P c K _ _).trans (hpert c _ _ (hm n ω))

end TensorEngine.Programs.OuterNG.Transcript
