import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Assembly
import Mathlib.Probability.Kernel.Disintegration.Integral
import Mathlib.Probability.Kernel.Composition.Lemmas
import Mathlib.Probability.Kernel.CompProdEqIff

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

def outputKernel (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (ν : Measure (Entries M n)) :
    Kernel (Inputs V n) (Rows n K) :=
  (Kernel.id ×ₖ Kernel.const _ ν).map (matMulOutputs P K c)

lemma outputKernel_apply (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (ν : Measure (Entries M n)) [IsProbabilityMeasure ν] (x₀ : Inputs V n) :
    outputKernel P K c ν x₀ = ν.map fun W => matMulOutputs P K c (x₀, W) := by
  rw [outputKernel, Kernel.map_apply _ (measurable_matMulOutputs P K c n), Kernel.prod_apply,
    Kernel.id_apply, Kernel.const_apply, Measure.dirac_prod,
    Measure.map_map (measurable_matMulOutputs P K c n) measurable_prodMk_left]
  rfl

private lemma initialMarginal (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (E : EntryLaws M) {ν : Measure (Inputs V n × Rows n K)}
    (π : MarkedPlan (markedOutputs P K c (drawLaw E V n)) ν) :
    π.law.fst = Measure.pi (fun _ : Fin n => stdPi V) := by
  have h := congrArg Measure.fst π.left
  change (π.law.map fun z => (z.1, z.2.1)).fst =
    ((drawLaw E V n).map fun x => (x.1, matMulOutputs P K c x)).fst at h
  rw [Measure.fst_map_prodMk measurable_fst measurable_snd.fst,
    Measure.fst_map_prodMk measurable_fst (measurable_matMulOutputs P K c n)] at h
  haveI : IsProbabilityMeasure (Univ.prodLaw (E.law n)) := by
    unfold Univ.prodLaw
    infer_instance
  exact h.trans (measurePreserving_fst (μ := Measure.pi fun _ : Fin n => stdPi V)
    (ν := Univ.prodLaw (E.law n))).map_eq

/-- Kernel uniqueness identifies both marginal kernels off one measurable null set. -/
lemma marked_marginals_ae (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (E : EntryLaws M)
    (π : MarkedPlan (markedOutputs P K c (drawLaw E V n))
      (markedOutputs P K c (primitiveLaw M V n))) :
    ∃ N : Set (Inputs V n), MeasurableSet N ∧ (Measure.pi fun _ : Fin n => stdPi V) N = 0 ∧
      ∀ x₀ ∉ N, ((π.law.condKernel x₀).map Prod.fst = outputKernel P K c (Univ.prodLaw (E.law n)) x₀) ∧
        ((π.law.condKernel x₀).map Prod.snd = outputKernel P K c (matsLaw M n) x₀) := by
  classical
  let μ := Measure.pi fun _ : Fin n => stdPi V
  have hm := measurable_matMulOutputs P K c n
  have hjoint (ν : Measure (Entries M n)) [IsProbabilityMeasure ν] :
      markedOutputs P K c (μ.prod ν) = μ ⊗ₘ outputKernel P K c ν := by
    rw [markedOutputs, markedLaw, ← Measure.compProd_const, joint_mapParam μ (Kernel.const _ ν) hm]
    rfl
  haveI : IsProbabilityMeasure (Univ.prodLaw (E.law n)) := by
    unfold Univ.prodLaw
    infer_instance
  have hleft : π.law.map (Prod.map id Prod.fst) =
      μ ⊗ₘ outputKernel P K c (Univ.prodLaw (E.law n)) := π.left.trans (hjoint _)
  have hright : π.law.map (Prod.map id Prod.snd) =
      μ ⊗ₘ outputKernel P K c (matsLaw M n) := π.right.trans (hjoint _)
  have hfst : π.law.fst = μ := initialMarginal P K c E π
  have hdis := π.law.disintegrate π.law.condKernel
  rw [hfst] at hdis
  have hcompare (f : Rows n K × Rows n K → Rows n K) (hf : Measurable f)
      (ν : Measure (Entries M n)) [IsProbabilityMeasure ν]
      (h : π.law.map (Prod.map id f) = μ ⊗ₘ outputKernel P K c ν) :
      ∀ᵐ x₀ ∂μ, (π.law.condKernel x₀).map f = outputKernel P K c ν x₀ := by
    haveI : IsMarkovKernel (outputKernel P K c ν) := mapParam_markov (Kernel.const _ ν) hm
    have heq : μ ⊗ₘ (π.law.condKernel.map f) = μ ⊗ₘ outputKernel P K c ν := by
      rwa [Measure.compProd_map hf, hdis]
    filter_upwards [Kernel.ae_eq_of_compProd_eq heq] with x₀ hx₀
    rwa [Kernel.map_apply _ hf] at hx₀
  have hae : ∀ᵐ x₀ ∂μ, ((π.law.condKernel x₀).map Prod.fst = outputKernel P K c (Univ.prodLaw (E.law n)) x₀) ∧
      ((π.law.condKernel x₀).map Prod.snd = outputKernel P K c (matsLaw M n) x₀) :=
    (hcompare _ measurable_fst _ hleft).and (hcompare _ measurable_snd _ hright)
  obtain ⟨N, hsub, hN, hnull⟩ := exists_measurable_superset_of_null (ae_iff.1 hae)
  refine ⟨N, hN, hnull, fun x₀ hx₀ => ?_⟩
  by_contra h
  exact hx₀ (hsub h)

/-- Conditional p-th cost is small outside a measurable Markov event, then decrease the order to q. -/
lemma conditional_cost_exception (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (E : EntryLaws M)
    (π : ∀ n, MarkedPlan (markedOutputs P K c (drawLaw E V n)) (markedOutputs P K c (primitiveLaw M V n)))
    {p q δ C : ℝ} (hq : 1 ≤ q) (hp : q ≤ p) (hδ : 0 < δ) (m : ℕ) (hm : 2 * (m : ℝ) ≤ p * δ)
    (hcost : ∀ᶠ n : ℕ in atTop, Cost (π n) p ≤ ENNReal.ofReal (C * (n : ℝ)^(-(1 / 2 : ℝ) + δ / 2))) :
    ∃ (B : ∀ n, Set (Inputs V n)) (C_B : ℝ),
      (∀ n, MeasurableSet (B n)) ∧
      (∀ᶠ n : ℕ in atTop, (Measure.pi fun _ : Fin n => stdPi V) (B n) ≤
        ENNReal.ofReal (C_B * (n : ℝ)^(-(m : ℝ)))) ∧
      ∀ᶠ n : ℕ in atTop, ∀ x₀ ∉ B n,
        eLpNorm (fun z : Rows n K × Rows n K => traceDistance z.1 z.2) (ENNReal.ofReal q)
          ((π n).law.condKernel x₀) ≤ ENNReal.ofReal ((n : ℝ)^(-(1 / 2 : ℝ) + δ)) := by
  let μ (n : ℕ) : Measure (Inputs V n) := Measure.pi fun _ : Fin n => stdPi V
  let f (n : ℕ) (z : Rows n K × Rows n K) := traceDistance z.1 z.2
  have hf (n : ℕ) : Measurable (f n) := measurable_traceDistance
  have hp₀ : 0 < p := (zero_lt_one.trans_le hq).trans_le hp
  let F (n : ℕ) (z : Rows n K × Rows n K) := ‖f n z‖ₑ ^ p
  have hF (n : ℕ) : Measurable (F n) := (hf n).enorm.pow_const _
  let H (n : ℕ) (x₀ : Inputs V n) := ∫⁻ z, F n z ∂((π n).law.condKernel x₀)
  have hH (n : ℕ) : Measurable (H n) := (hF n).lintegral_kernel
  let a (n : ℕ) : ℝ := (n : ℝ)^(-(1 / 2 : ℝ) + δ)
  let B (n : ℕ) : Set (Inputs V n) := {x₀ | ENNReal.ofReal (a n) ^ p ≤ H n x₀}
  refine ⟨B, (max C 0)^p, fun n => measurableSet_le measurable_const (hH n), ?_, ?_⟩
  · filter_upwards [hcost, eventually_ge_atTop (1 : ℕ)] with n hcn hn
    have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
    have hn₀ : (0 : ℝ) < n := zero_lt_one.trans_le hn'
    have ha : 0 < a n := Real.rpow_pos_of_pos hn₀ _
    have hfst : (π n).law.fst = μ n := initialMarginal P K c E (π n)
    have hi : (∫⁻ x₀, H n x₀ ∂μ n) = Cost (π n) p ^ p := by
      change (∫⁻ x₀, ∫⁻ z, (F n ∘ Prod.snd) (x₀, z) ∂((π n).law.condKernel x₀) ∂μ n) = _
      rw [← hfst, Measure.lintegral_condKernel ((hF n).comp measurable_snd)]
      change _ = eLpNorm (f n ∘ Prod.snd) (ENNReal.ofReal p) (π n).law ^ p
      rw [eLpNorm_eq_eLpNorm' (ENNReal.ofReal_pos.2 hp₀).ne' ENNReal.ofReal_ne_top
        ((hf n).comp measurable_snd).aestronglyMeasurable, ENNReal.toReal_ofReal hp₀.le]
      exact lintegral_rpow_enorm_eq_rpow_eLpNorm' hp₀
    have hmark := mul_meas_ge_le_lintegral (μ := μ n) (hH n) (ENNReal.ofReal (a n)^p)
    change ENNReal.ofReal (a n)^p * μ n (B n) ≤ _ at hmark
    rw [hi] at hmark
    have hbound : Cost (π n) p ^ p ≤
        ENNReal.ofReal (a n)^p * ENNReal.ofReal ((max C 0)^p * (n : ℝ)^(-(m : ℝ))) := by
      refine (ENNReal.rpow_le_rpow hcn hp₀.le).trans ?_
      let s : ℝ := -(1 / 2 : ℝ) + δ / 2
      have hC : 0 ≤ max C 0 := le_max_right _ _
      have hs : 0 ≤ (n : ℝ)^s := Real.rpow_nonneg hn₀.le _
      have ha' : (n : ℝ)^((-(1 / 2 : ℝ) + δ) * p + -(m : ℝ)) =
          (a n)^p * (n : ℝ)^(-(m : ℝ)) := by
        rw [Real.rpow_add hn₀, Real.rpow_mul hn₀.le]
      refine (ENNReal.rpow_le_rpow (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (le_max_left C 0) hs))
        hp₀.le).trans ?_
      rw [ENNReal.ofReal_rpow_of_nonneg (mul_nonneg hC hs) hp₀.le,
        ENNReal.ofReal_rpow_of_nonneg ha.le hp₀.le,
        ← ENNReal.ofReal_mul (Real.rpow_nonneg ha.le _)]
      apply ENNReal.ofReal_le_ofReal
      rw [Real.mul_rpow hC hs, ← Real.rpow_mul hn₀.le,
        show (a n)^p * ((max C 0)^p * (n : ℝ)^(-(m : ℝ))) =
          (max C 0)^p * ((a n)^p * (n : ℝ)^(-(m : ℝ))) from mul_left_comm _ _ _, ← ha']
      exact mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hn' (by dsimp [s]; nlinarith))
        (Real.rpow_nonneg hC _)
    exact (ENNReal.mul_le_mul_iff_right
      (ENNReal.rpow_pos (ENNReal.ofReal_pos.2 ha) ENNReal.ofReal_ne_top).ne'
      (ENNReal.rpow_ne_top_of_nonneg hp₀.le ENNReal.ofReal_ne_top)).1 (hmark.trans hbound)
  · refine Eventually.of_forall fun n x₀ hx₀ => ?_
    refine (eLpNorm_le_eLpNorm_of_exponent_le (ENNReal.ofReal_le_ofReal hp)).trans ?_
    rw [eLpNorm_eq_lintegral_rpow_enorm_toReal (by simp [hp₀]) ENNReal.ofReal_ne_top
      (hf n).aestronglyMeasurable, ENNReal.toReal_ofReal hp₀.le]
    have hx : H n x₀ ≤ ENNReal.ofReal (a n)^p := (lt_of_not_ge hx₀).le
    calc H n x₀ ^ (1 / p) ≤ (ENNReal.ofReal (a n)^p) ^ (1 / p) :=
          ENNReal.rpow_le_rpow hx (by positivity)
      _ = ENNReal.ofReal (a n) := by
        rw [← ENNReal.rpow_mul, mul_one_div_cancel hp₀.ne', ENNReal.rpow_one]

end TensorEngine.Programs.OuterNG.Transcript
