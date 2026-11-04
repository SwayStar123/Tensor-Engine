/- Literal product law for the active coordinate histories in a CDC's Gaussian block limit. -/
import TensorEngine.Proofs.Blocks.CDCFactorMoments
import Mathlib.MeasureTheory.Measure.CharacteristicFunction.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

lemma integral_complex_prod_of_real {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    {ι κ : Type*} [Fintype ι] [Fintype κ]
    (F G : ι → κ → Ω → ℝ) (c : ι → κ → ℂ)
    (hFp : ∀ q : ι → κ, Integrable (fun x => ∏ i, F i (q i) x) μ)
    (hGi : ∀ i j, Integrable (G i j) μ)
    (h : ∀ q : ι → κ, (∫ x, ∏ i, F i (q i) x ∂μ) = ∏ i, ∫ x, G i (q i) x ∂μ) :
    (∫ x, ∏ i, ∑ j, c i j * (F i j x : ℂ) ∂μ) =
      ∏ i, ∫ x, ∑ j, c i j * (G i j x : ℂ) ∂μ := by
  classical
  have he : ∀ x, (∏ i, ∑ j, c i j * (F i j x : ℂ)) =
      ∑ q : ι → κ, (∏ i, c i (q i)) * ((∏ i, F i (q i) x : ℝ) : ℂ) := by
    intro x
    rw [Fintype.prod_sum]
    apply sum_congr rfl
    intro q _
    rw [prod_mul_distrib]
    simp
  simp_rw [he]
  rw [integral_finsetSum _ (fun q _ => (hFp q).ofReal.const_mul _)]
  simp_rw [integral_const_mul, integral_complex_ofReal, h]
  have heG : ∀ i, (∫ x, ∑ j, c i j * (G i j x : ℂ) ∂μ) =
      ∑ j, c i j * ((∫ x, G i j x ∂μ : ℝ) : ℂ) := by
    intro i
    rw [integral_finsetSum _ (fun j _ => (hGi i j).ofReal.const_mul _)]
    simp_rw [integral_const_mul, integral_complex_ofReal]
  simp_rw [heG]
  rw [Fintype.prod_sum]
  apply sum_congr rfl
  intro q _
  rw [prod_mul_distrib]
  simp

variable {C : Type} [DecidableEq C] {D : ℕ} {S : Spec C D}

/-- Scalar histories at all the active channels of a class in the embedded limit. -/
def classZ (S : Spec C D) (K : ℕ) (c : C) (ξ : Fin (K * (D * D)) → ℝ) :
    Fin (S.size c) → (Fin K → ℝ) :=
  fun a => S.history c (blockZ S.blocks K ξ) (Fin.castLE (S.size_le c) a)

lemma measurable_classZ (hPL : BlockPL S.blocks) (K : ℕ) (c : C) : Measurable (classZ S K c) := by
  refine measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun t => ?_
  obtain ⟨L, p, h⟩ := blockTest_pl_limit hPL (channelTest_pl c a (PLx.coord t))
  exact h.continuous.measurable

lemma pl_sin_linear {K : ℕ} (L : (Fin K → ℝ) →L[ℝ] ℝ) : PLx (fun x => Real.sin (L x)) := by
  refine ⟨‖L‖, 0, fun x y => ?_⟩
  simp only [pow_zero, mul_one]
  exact (Real.abs_sin_sub_sin_le _ _).trans (by simpa only [map_sub, Real.norm_eq_abs] using L.le_opNorm (x - y))

lemma pl_cos_linear {K : ℕ} (L : (Fin K → ℝ) →L[ℝ] ℝ) : PLx (fun x => Real.cos (L x)) := by
  refine ⟨‖L‖, 0, fun x y => ?_⟩
  simp only [pow_zero, mul_one]
  exact (Real.abs_cos_sub_cos_le _ _).trans (by simpa only [map_sub, Real.norm_eq_abs] using L.le_opNorm (x - y))

lemma classZ_characteristic_prod (hPL : BlockPL S.blocks) (K : ℕ)
    (hRS : RankStableG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
      (eφ S.blocks) (eψ S.blocks) (K * (D * D))) (c : C)
    (L : Fin (S.size c) → ((Fin K → ℝ) →L[ℝ] ℝ)) (b : Fin (S.size c)) :
    (∫ ξ, ∏ a, Complex.exp ((L a (classZ S K c ξ a) : ℂ) * Complex.I) ∂(stdPi (K * (D * D)))) =
      ∏ a, ∫ ξ, Complex.exp ((L a (classZ S K c ξ b) : ℂ) * Complex.I) ∂(stdPi (K * (D * D))) := by
  let f : Fin (S.size c) → Fin 2 → (Fin K → ℝ) → ℝ := fun a j x =>
    if j = 0 then Real.cos (L a x) else Real.sin (L a x)
  have hf : ∀ a j, PLx (f a j) := fun a j => by
    dsimp [f]
    split_ifs
    · exact pl_cos_linear _
    · exact pl_sin_linear _
  have hFp : ∀ q : Fin (S.size c) → Fin 2,
      Integrable (fun ξ => ∏ a, f a (q a) (classZ S K c ξ a)) (stdPi (K * (D * D))) := fun q =>
    integrable_blockTest_limit hPL (classProductTest_pl c (fun a => hf a (q a)))
  have hGi : ∀ a j, Integrable (fun ξ => f a j (classZ S K c ξ b)) (stdPi (K * (D * D))) := fun a j =>
    integrable_blockTest_limit hPL (channelTest_pl c b (hf a j))
  have hfact : ∀ q : Fin (S.size c) → Fin 2,
      (∫ ξ, ∏ a, f a (q a) (classZ S K c ξ a) ∂(stdPi (K * (D * D)))) =
        ∏ a, ∫ ξ, f a (q a) (classZ S K c ξ b) ∂(stdPi (K * (D * D))) := by
    intro q
    have h := classLimit_factorization_all_stable hPL K hRS c (fun a => f a (q a)) (fun a => hf a (q a))
    have hc : ∀ a, classLimit S K c (f a (q a)) =
        ∫ ξ, f a (q a) (classZ S K c ξ b) ∂(stdPi (K * (D * D))) := fun a =>
      classLimit_of_channel_stable hPL K hRS c b _ (hf a (q a))
    simp_rw [hc] at h
    exact h
  have h := integral_complex_prod_of_real (stdPi (K * (D * D)))
    (fun a j ξ => f a j (classZ S K c ξ a)) (fun a j ξ => f a j (classZ S K c ξ b))
    (fun _ j => if j = 0 then 1 else Complex.I) hFp hGi hfact
  have he : ∀ a x, (∑ j : Fin 2, (if j = 0 then (1 : ℂ) else Complex.I) * (f a j x : ℂ)) =
      Complex.exp ((L a x : ℂ) * Complex.I) := by
    intro a x
    rw [Complex.exp_mul_I]
    simp [Fin.sum_univ_two, f, mul_comm]
  simp_rw [he] at h
  exact h

/-- The complete joint law of the active CDC histories is the product of one channel law. -/
theorem classZ_iid_stable (hPL : BlockPL S.blocks) (K : ℕ)
    (hRS : RankStableG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
      (eφ S.blocks) (eψ S.blocks) (K * (D * D))) (c : C) (b : Fin (S.size c)) :
    (stdPi (K * (D * D))).map (classZ S K c) =
      Measure.pi (fun _ : Fin (S.size c) => (stdPi (K * (D * D))).map (fun ξ => classZ S K c ξ b)) := by
  apply charFunDual_eq_pi_iff.mp
  intro L
  have h := classZ_characteristic_prod hPL K hRS c
    (fun a => L.comp (ContinuousLinearMap.single ℝ (fun _ : Fin (S.size c) => Fin K → ℝ) a)) b
  have hmap (T : (Fin K → ℝ) →L[ℝ] ℝ) :
      charFunDual ((stdPi (K * (D * D))).map (fun ξ => classZ S K c ξ b)) T =
        ∫ ξ, Complex.exp ((T (classZ S K c ξ b) : ℂ) * Complex.I) ∂(stdPi (K * (D * D))) := by
    rw [charFunDual_apply]
    have hm : Measurable (fun ξ => classZ S K c ξ b) :=
      (measurable_pi_apply b).comp (measurable_classZ hPL K c)
    exact integral_map hm.aemeasurable
      (show AEStronglyMeasurable (fun v => Complex.exp ((T v : ℂ) * Complex.I)) _ from
        (Complex.continuous_exp.comp
          ((Complex.continuous_ofReal.comp T.continuous).mul_const Complex.I)).aestronglyMeasurable)
  simp_rw [hmap]
  rw [charFunDual_apply]
  have hint := integral_map (μ := stdPi (K * (D * D))) (measurable_classZ hPL K c).aemeasurable
    (show AEStronglyMeasurable (fun v => Complex.exp ((L v : ℂ) * Complex.I)) _ from
      (Complex.continuous_exp.comp
        ((Complex.continuous_ofReal.comp L.continuous).mul_const Complex.I)).aestronglyMeasurable)
  rw [hint]
  simp_rw [← ContinuousLinearMap.sum_comp_single ℝ (fun _ : Fin (S.size c) => Fin K → ℝ) L]
  simp_rw [Complex.ofReal_sum, Finset.sum_mul, Complex.exp_sum]
  exact h

/-- Moment-free CDC programs have iid channel histories in their limit without rank assumptions. -/
theorem classZ_iid (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    (K : ℕ) (c : C) (b : Fin (S.size c)) :
    (stdPi (K * (D * D))).map (classZ S K c) =
      Measure.pi (fun _ : Fin (S.size c) => (stdPi (K * (D * D))).map (fun ξ => classZ S K c ξ b)) :=
  classZ_iid_stable hPL K
    (rankStableG_of_momentFree (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
      (jointPL_eφ S.blocks hPL) (jointPL_eψ S.blocks hPL) (momentFree_eφ S.blocks hMF) _) c b

/-- Each active history has the same distribution under the limiting Gaussian stream. -/
lemma classZ_marginal_eq_stable (hPL : BlockPL S.blocks) (K : ℕ)
    (hRS : RankStableG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
      (eφ S.blocks) (eψ S.blocks) (K * (D * D))) (c : C) (a b : Fin (S.size c)) :
    (stdPi (K * (D * D))).map (fun ξ => classZ S K c ξ a) =
      (stdPi (K * (D * D))).map (fun ξ => classZ S K c ξ b) := by
  have h := congrArg (fun μ => μ.map (Function.eval a)) (classZ_iid_stable hPL K hRS c b)
  rw [Measure.map_map (measurable_pi_apply a) (measurable_classZ hPL K c),
    (measurePreserving_eval _ a).map_eq] at h
  exact h

/-- The active histories are independent, including all coordinates up to `K` jointly. -/
theorem classZ_independent_stable (hPL : BlockPL S.blocks) (K : ℕ)
    (hRS : RankStableG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
      (eφ S.blocks) (eψ S.blocks) (K * (D * D))) (c : C) :
    iIndepFun (fun a ξ => classZ S K c ξ a) (stdPi (K * (D * D))) := by
  apply (iIndepFun_iff_map_fun_eq_pi_map (fun a =>
    ((measurable_pi_apply a).comp (measurable_classZ hPL K c)).aemeasurable)).2
  change (stdPi (K * (D * D))).map (classZ S K c) =
    Measure.pi (fun a => (stdPi (K * (D * D))).map (fun ξ => classZ S K c ξ a))
  let b : Fin (S.size c) := ⟨0, S.size_pos c⟩
  simp_rw [classZ_marginal_eq_stable hPL K hRS c _ b]
  exact classZ_iid_stable hPL K hRS c b

#print axioms classZ_iid_stable
#print axioms classZ_iid
#print axioms classZ_independent_stable

end TensorEngine.Blocks.CDC
