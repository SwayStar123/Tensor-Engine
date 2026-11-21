import TensorEngine.Proofs.Programs.Degenerate.RankAny
import TensorEngine.Proofs.Programs.Degenerate.Special
import TensorEngine.Proofs.VardimRate.Resampling
import TensorEngine.Proofs.VardimReal.Exchange
import TensorEngine.Proofs.VardimReal.RealRowLip

open MeasureTheory

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs

variable {C : Type} [Fintype C] [DecidableEq C] (S : Spec C) {T : ℕ} {L : ℝ} {p : ℕ}

/-- Deterministic weights for realizing the given history in the ordinary rowwise square program. -/
def liftWeights (n : C → ℕ) (W : WIdx S n → ℝ) (a : Idx S.M (outerWidth n)) : ℝ :=
  if hi : a.2.1.val < n (S.target a.1) then
    if hj : a.2.2.val < n (S.source a.1) then
      Real.sqrt (outerWidth n) * factor S n a.1 * W ⟨a.1, ⟨a.2.1.val, hi⟩, ⟨a.2.2.val, hj⟩⟩
    else 0
  else 0

/-- Zero extension realizes a rectangular execution at square width even off its output rows. -/
theorem lift_execution (P : PLProgram S T L p) (hf : S.Forward T) {k : ℕ} (hk : k ≤ T)
    (n : C → ℕ) (hn : ∀ c, 0 < n c) (W : WIdx S n → ℝ) (i : Fin (outerWidth n)) (t : Fin k) :
    gvarsR S.mat (fun _ => 1) (rowGate S T) (outerWidth n) k (liftWeights S n W) i t =
      execute S n W k t i := by
  sorry

/-- P72 Lemma 7, the class histories of every execution lie in the reference Gaussian support. -/
theorem executed_row_mem_range (P : PLProgram S T L p) (hf : S.Forward T) {k : ℕ} (hk : k ≤ T)
    (n : C → ℕ) (hn : ∀ c, 0 < n c) (W : WIdx S n → ℝ) (c : C) (i : Fin (n c)) :
    ∃ ξ : Fin k → ℝ, history S c (execute S n W k) i =
      fun t : Fin k => if S.outputClass t = c then mv (refFactor S T k) ξ t else 0 := by
  sorry

/-- P72 Lemma 7, (23)–(24), with the same deterministic coefficients at every width. -/
theorem forward_zero_pivot_identity (P : PLProgram S T L p) (hf : S.Forward T) {k : ℕ} (hk : k < T)
    (hz : cholRec S.mat (refGram S T k) k k = 0) :
    ∃ b : Fin k → ℝ,
      (∀ t : Fin k, S.mat t ≠ S.mat k ∨ cholRec S.mat (refGram S T k) t t = 0 → b t = 0) ∧
      ∀ (n : C → ℕ), (∀ c, 0 < n c) → ∀ W : WIdx S n → ℝ,
        (∀ i : Fin (n (S.inputClass k)), input S n (execute S n W k) i =
          ∑ t : Fin k, b t * input S n (execute S n W t) i) ∧
        (∀ i : Fin (n (S.outputClass k)), next S n W (execute S n W k) i =
          ∑ t : Fin k, b t * next S n W (execute S n W t) i) := by
  sorry

private theorem ae_crop_mem_execute_range (P : PLProgram S T L p) (hf : S.Forward T) {k : ℕ}
    (hk : k ≤ T) (n : C → ℕ) (hn : ∀ c, 0 < n c) (hgate : ∀ a, Continuous (rowGate S T a)) :
    ∀ᵐ E ∂Limits.weightLaw (outerWidth n) T, cropHistory S n (resampled S n T k E) ∈
      Set.range (fun W => execute S n W k) := by
  have hX : GenX.Meas (paddedInput S T n) := by
    intro q a
    refine measurable_pi_iff.2 fun i => ?_
    by_cases hi : i.val < n (S.inputClass a)
    · simp only [paddedInput, if_pos hi]
      exact measurable_const.mul ((hgate a).measurable.comp (measurable_pi_apply i))
    · simp only [paddedInput, if_neg hi]
      exact measurable_const
  have hpre : Measurable (prefixRows (T := T) (n := n) k) :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun t =>
      (continuous_eg (k := T) t).measurable.comp (measurable_pi_apply i)
  have hres : Measurable (resampled S n T k) :=
    (GenX.measurable_resGen S.mat (fun _ => false) (paddedInput S T n) hX k).comp hpre
  have hcrop : Measurable (cropHistory S n (k := k)) := by
    refine measurable_pi_iff.2 fun t => measurable_pi_iff.2 fun i => ?_
    by_cases hi : i < n (S.outputClass t)
    · simp only [cropHistory, dif_pos hi]
      exact (measurable_pi_apply t).comp (measurable_pi_apply _)
    · simp only [cropHistory, dif_neg hi]
      exact measurable_const
  -- The continuous image of the finite-dimensional weight space is a countable union of compact sets.
  have he : Continuous (fun W => execute S n W k) :=
    continuous_pi fun t => continuous_pi fun i =>
      continuous_execute S n P.momentFree (fun a ha => (P.pl a ha).continuous) k hk t i
  have hr : MeasurableSet (Set.range (fun W => execute S n W k)) := by
    obtain ⟨K, hK, hcover⟩ := isSigmaCompact_range he
    rw [← hcover]
    exact MeasurableSet.iUnion fun j => (hK j).measurableSet
  -- Equality of the history laws now gives an executing weight array for almost every crop.
  have hmem := ae_map_mem_range (μ := law S n) hr he.measurable.aemeasurable
  rw [resampled_law S P hf hk n hn] at hmem
  exact ae_of_ae_map (hcrop.comp hres).aemeasurable hmem

private theorem xin_of_crop_eq_execute (P : PLProgram S T L p) {a k : ℕ} (ha : a < k)
    (hk : k ≤ T) {n : C → ℕ} (G : Seeds n k) (W : WIdx S n → ℝ)
    (hG : execute S n W k = cropHistory S n G) (i : Fin (outerWidth n)) :
    GenX.xin (paddedInput S T n) G a i =
      (if i.val < n (S.inputClass a) then Real.sqrt (outerWidth n) / Real.sqrt (n (S.inputClass a))
       else 0) * input S n (execute S n W a) i := by
  have haT : a < T := ha.trans_le hk
  by_cases hi : i.val < n (S.inputClass a)
  · simp only [GenX.xin, dif_pos ha.le, paddedInput, if_pos hi, rowGate, if_pos haT]
    apply congrArg (fun x : ℝ => (Real.sqrt (outerWidth n) / Real.sqrt (n (S.inputClass a))) * x)
    unfold Spec.rowInput input
    rw [P.momentFree a haT (fun b => moments S n (execute S n W a) b) 0 _]
    apply congrArg (fun v : Fin a → ℝ => S.σ a * S.φ a 0 v)
    funext t
    simp only [dif_pos t.isLt, history]
    -- On the input class the crop retains this row, and an executed column is prefix-independent.
    by_cases ht : S.outputClass t = S.inputClass a
    · simp only [if_pos ht]
      have hit : i.val < n (S.outputClass (Fin.castLE ha.le t)) := by
        change i.val < n (S.outputClass t)
        rwa [ht]
      have he := congrFun (congrFun hG (Fin.castLE ha.le t)) i.val
      rw [execute_at S n W (Fin.castLE ha.le t), cropHistory, dif_pos hit] at he
      rw [execute_at S n W t]
      exact he.symm
    · simp only [if_neg ht]
  · simp only [GenX.xin, dif_pos ha.le, paddedInput, if_neg hi, zero_mul]

/-- The resampler inherits exact zero pivots even when a positive reference pivot collapses. -/
theorem ae_sample_zero_pivot (P : PLProgram S T L p) (hf : S.Forward T)
    {u k : ℕ} (hu : u < k) (hk : k ≤ T) (hz : cholRec S.mat (refGram S T k) u u = 0)
    (n : C → ℕ) (hn : ∀ c, 0 < n c) :
    ∀ᵐ E ∂Limits.weightLaw (outerWidth n) T, cholRec S.mat (sampleGram S n T k E) u u = 0 := by
  classical
  have hgate (a : ℕ) : Continuous (rowGate S T a) := by
    change Continuous (fun z : Fin a → ℝ => if a < T then S.rowInput z a else 0)
    by_cases ha : a < T
    · simpa only [if_pos ha] using (S.rowInput_pseudoLipschitz P ha a).continuous
    · simp only [if_neg ha]
      exact continuous_const
  -- The reference pivot only reads Gram entries through stage u.
  have hstage : cholRec S.mat (refGram S T k) u u = cholRec S.mat (refGram S T u) u u :=
    cholRec_congr S.mat u (fun _ _ ha hb => limGram_stage S.mat (fun _ => 1) (rowGate S T)
      hgate hu.le ha hb) u
  have huT := hu.trans_le hk
  obtain ⟨b, hb, hcomb⟩ := forward_zero_pivot_identity S P hf huT (hstage.symm.trans hz)
  filter_upwards [ae_crop_mem_execute_range S P hf hk n hn hgate] with E hE
  obtain ⟨W, hW⟩ := hE
  let X := GenX.xin (paddedInput S T n) (resampled S n T k E)
  let β (a : ℕ) : ℝ := if h : a < u then b ⟨a, h⟩ else 0
  -- It suffices to exhibit the same-matrix span relation for the empirical inner product.
  change cholRec S.mat (gramB (GenX.ipForm (outerWidth n)) X) u u = 0
  apply pivot_zero_of_span (GenX.ipForm (outerWidth n)) S.mat X
    (GenX.ipForm_symm _) (GenX.ipForm_pos _) β
  funext i
  let d (c : C) : ℝ := if i.val < n c then Real.sqrt (outerWidth n) / Real.sqrt (n c) else 0
  have hX (a : ℕ) (ha : a < k) :
      X a i = d (S.inputClass a) * input S n (execute S n W a) i :=
    xin_of_crop_eq_execute S P ha hk _ W hW i
  -- A padded row outside the source contributes zero on both sides.
  have hsum : d (S.inputClass u) * input S n (execute S n W u) i =
      d (S.inputClass u) * ∑ t : Fin u, b t * input S n (execute S n W t) i := by
    by_cases hi : i.val < n (S.inputClass u)
    · exact congrArg (fun x : ℝ => d (S.inputClass u) * x) ((hcomb n hn W).1 ⟨i.val, hi⟩)
    · simp only [d, if_neg hi, zero_mul]
  rw [hX u hu, hsum, Finset.mul_sum, Finset.sum_apply]
  refine Finset.sum_congr rfl fun t _ => ?_
  -- Earlier forward uses of the same matrix have the same source and hence the same multiplier.
  by_cases ht : S.mat t = S.mat u
  · have hc : S.inputClass t = S.inputClass u := by
      simp only [Spec.inputClass, hf t (t.isLt.trans huT), hf u huT, ht]
    simp only [if_pos ht, Pi.smul_apply, smul_eq_mul, β, dif_pos t.isLt, hX t (t.isLt.trans hu), hc]
    exact mul_left_comm _ _ _
  · simp only [if_neg ht, hb t (Or.inl ht), zero_mul, mul_zero, Pi.zero_apply]

end TensorEngine.VardimReal.Forward
