/- Factorization extends from bounded tests to every pseudo-Lipschitz degree by clipping
   the test outputs under the fixed Gaussian limit law. -/
import TensorEngine.Proofs.Blocks.CDCFactor
import TensorEngine.Proofs.Blocks.CDCMarginal
import TensorEngine.Proofs.StableDegree.Clip

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX
open Programs.StableDeg

variable {C : Type} [DecidableEq C] {D : ℕ} {S : Spec C D}

lemma classLimit_div {K : ℕ} (c : C) (f : (Fin K → ℝ) → ℝ) (B : ℝ) :
    classLimit S K c (fun x => f x / B) = classLimit S K c f / B := by
  unfold classLimit blockLimit classTest
  rw [← integral_div]
  congr 1
  funext ξ
  have hd : (∑ b : Fin D, if b.val < S.size c then
      f (S.history c (blockZ S.blocks K ξ) b) / B else 0) =
        (∑ b : Fin D, if b.val < S.size c then f (S.history c (blockZ S.blocks K ξ) b) else 0) / B := by
    rw [Finset.sum_div]
    apply sum_congr rfl
    intro b _
    split_ifs <;> simp
  rw [hd, div_div, div_div, mul_comm B (S.size c : ℝ)]

lemma classProductLimit_div {K : ℕ} (c : C)
    (f : Fin (S.size c) → (Fin K → ℝ) → ℝ) (B : ℝ) :
    blockLimit S.blocks K (classProductTest S c (fun a x => f a x / B)) =
      blockLimit S.blocks K (classProductTest S c f) / B ^ S.size c := by
  unfold blockLimit classProductTest
  simp_rw [Finset.prod_div_distrib]
  simp only [prod_const, card_univ, Fintype.card_fin]
  exact integral_div _ _

lemma classLimit_factorization_bounded (hPL : BlockPL S.blocks) (K : ℕ)
    (hRS : RankStableG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
      (eφ S.blocks) (eψ S.blocks) (K * (D * D))) (c : C)
    (f : Fin (S.size c) → (Fin K → ℝ) → ℝ) (hf : ∀ a, PLx (f a))
    {B : ℝ} (hB : 0 < B) (hb : ∀ a x, |f a x| ≤ B) :
    blockLimit S.blocks K (classProductTest S c f) = ∏ a, classLimit S K c (f a) := by
  have hf' : ∀ a, PLx (fun x => f a x / B) := fun a => by
    simpa only [div_eq_mul_inv] using (hf a).mul_const B⁻¹
  have hb' : ∀ a x, |f a x / B| ≤ 1 := fun a x => by
    rw [abs_div, abs_of_pos hB, div_le_one hB]
    exact hb a x
  have h := classLimit_factorization_stable hPL K hRS c _ hf' hb'
  simp_rw [classProductLimit_div, classLimit_div] at h
  rw [Finset.prod_div_distrib] at h
  simp only [prod_const, card_univ, Fintype.card_fin] at h
  exact (div_left_inj' (pow_ne_zero _ hB.ne')).1 h

lemma pl_output_clip {K : ℕ} {f : (Fin K → ℝ) → ℝ} (hf : PLx f) (R : ℝ) :
    PLx (fun x => max (-R) (min R (f x))) := by
  obtain ⟨L, p, h⟩ := hf
  exact ⟨L, p, fun x y => (Limits.clip_lipschitz R (f x) (f y)).trans (h x y)⟩

lemma blockTest_pl_limit (hPL : BlockPL S.blocks) {K : ℕ}
    {F : (Fin K → Fin D → ℝ) → ℝ} (hF : PLx (blockFlat F)) :
    PLx (fun ξ => F (blockZ S.blocks K ξ)) := by
  obtain ⟨L, p, h⟩ := pl_test S.hD hF
  exact (locPL_comp_zGM (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks)
    (jointPL_eφ S.blocks hPL)
    (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
      (K * (D * D)) (K * (D * D))) h).pl_at

lemma integrable_blockTest_limit (hPL : BlockPL S.blocks) {K : ℕ}
    {F : (Fin K → Fin D → ℝ) → ℝ} (hF : PLx (blockFlat F)) :
    Integrable (fun ξ => F (blockZ S.blocks K ξ)) (stdPi (K * (D * D))) := by
  obtain ⟨L, p, h⟩ := blockTest_pl_limit hPL hF
  exact Limits.integrable_pi_gaussian h (fun _ => 1)

lemma tendsto_output_clip (x : ℝ) :
    Tendsto (fun n : ℕ => max (-(n + 1 : ℝ)) (min (n + 1 : ℝ) x)) atTop (𝓝 x) := by
  apply tendsto_const_nhds.congr'
  have h : ∀ᶠ n : ℕ in atTop, |x| ≤ (n + 1 : ℝ) := by
    filter_upwards [eventually_ge_atTop ⌈|x|⌉₊] with n hn
    have hn' : (⌈|x|⌉₊ : ℝ) ≤ n := by exact_mod_cast hn
    linarith [Nat.le_ceil |x|]
  filter_upwards [h] with n hn
  exact (Limits.clip_of_abs_le hn).symm

/-- Dominated clipping removes a bound from factorization of product moments. -/
lemma integral_factorization_of_clips {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    {ι : Type*} [Fintype ι] (F : ι → Ω → ℝ) (hm : ∀ i, Measurable (F i))
    (hi : ∀ i, Integrable (F i) μ) (hp : Integrable (fun x => ∏ i, F i x) μ)
    (hclip : ∀ n : ℕ,
      (∫ x, ∏ i, max (-(n + 1 : ℝ)) (min (n + 1 : ℝ) (F i x)) ∂μ) =
        ∏ i, ∫ x, max (-(n + 1 : ℝ)) (min (n + 1 : ℝ) (F i x)) ∂μ) :
    (∫ x, ∏ i, F i x ∂μ) = ∏ i, ∫ x, F i x ∂μ := by
  classical
  have hsingle : ∀ i, Tendsto
      (fun n : ℕ => ∫ x, max (-(n + 1 : ℝ)) (min (n + 1 : ℝ) (F i x)) ∂μ)
      atTop (𝓝 (∫ x, F i x ∂μ)) := by
    intro i
    refine tendsto_integral_of_dominated_convergence (fun x => |F i x|) ?_ (hi i).abs ?_ ?_
    · intro n
      exact (measurable_const.max (measurable_const.min (hm i))).aestronglyMeasurable
    · intro n
      exact Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs]
        exact Limits.abs_clip_le_abs (by positivity) _
    · exact Eventually.of_forall fun x => tendsto_output_clip (F i x)
  have hprod : Tendsto
      (fun n : ℕ => ∫ x, ∏ i, max (-(n + 1 : ℝ)) (min (n + 1 : ℝ) (F i x)) ∂μ)
      atTop (𝓝 (∫ x, ∏ i, F i x ∂μ)) := by
    refine tendsto_integral_of_dominated_convergence (fun x => |∏ i, F i x|) ?_ hp.abs ?_ ?_
    · intro n
      exact (Finset.measurable_prod _ fun i _ =>
        measurable_const.max (measurable_const.min (hm i))).aestronglyMeasurable
    · intro n
      exact Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, Finset.abs_prod, Finset.abs_prod]
        exact Finset.prod_le_prod₀ (fun i _ => abs_nonneg _)
          (fun i _ => Limits.abs_clip_le_abs (by positivity) _)
    · exact Eventually.of_forall fun x => tendsto_finsetProd univ (fun i _ => tendsto_output_clip (F i x))
  have hright := tendsto_finsetProd univ (fun i _ => hsingle i)
  exact tendsto_nhds_unique (hprod.congr (fun n => hclip n)) hright

/-- Every pseudo-Lipschitz product moment of a rank-stable CDC limit factorizes;
    tests may be unbounded and of any degree. -/
theorem classLimit_factorization_all_stable (hPL : BlockPL S.blocks) (K : ℕ)
    (hRS : RankStableG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
      (eφ S.blocks) (eψ S.blocks) (K * (D * D))) (c : C)
    (f : Fin (S.size c) → (Fin K → ℝ) → ℝ) (hf : ∀ a, PLx (f a)) :
    blockLimit S.blocks K (classProductTest S c f) = ∏ a, classLimit S K c (f a) := by
  let F : Fin (S.size c) → (Fin (K * (D * D)) → ℝ) → ℝ := fun a ξ =>
    channelTest S c a (f a) (blockZ S.blocks K ξ)
  have hm : ∀ a, Measurable (F a) := by
    intro a
    obtain ⟨L, p, h⟩ := blockTest_pl_limit hPL (channelTest_pl c a (hf a))
    exact h.continuous.measurable
  have hi : ∀ a, Integrable (F a) (stdPi (K * (D * D))) := fun a =>
    integrable_blockTest_limit hPL (channelTest_pl c a (hf a))
  have hp : Integrable (fun ξ => ∏ a, F a ξ) (stdPi (K * (D * D))) :=
    integrable_blockTest_limit hPL (classProductTest_pl c hf)
  have hc : ∀ n : ℕ,
      (∫ ξ, ∏ a, max (-(n + 1 : ℝ)) (min (n + 1 : ℝ) (F a ξ)) ∂(stdPi (K * (D * D)))) =
        ∏ a, ∫ ξ, max (-(n + 1 : ℝ)) (min (n + 1 : ℝ) (F a ξ)) ∂(stdPi (K * (D * D))) := by
    intro n
    have h := classLimit_factorization_bounded hPL K hRS c
      (fun a x => max (-(n + 1 : ℝ)) (min (n + 1 : ℝ) (f a x)))
      (fun a => pl_output_clip (hf a) _) (B := n + 1) (by positivity)
      (fun a x => Limits.abs_clip_le (by positivity) _)
    have hchan : ∀ a, classLimit S K c
        (fun x => max (-(n + 1 : ℝ)) (min (n + 1 : ℝ) (f a x))) =
          ∫ ξ, max (-(n + 1 : ℝ)) (min (n + 1 : ℝ) (F a ξ)) ∂(stdPi (K * (D * D))) := by
      intro a
      exact classLimit_of_channel_stable hPL K hRS c a _ (pl_output_clip (hf a) _)
    simp_rw [hchan] at h
    exact h
  have h := integral_factorization_of_clips (stdPi (K * (D * D))) F hm hi hp hc
  calc blockLimit S.blocks K (classProductTest S c f) = ∏ a, ∫ ξ, F a ξ ∂(stdPi (K * (D * D))) := h
    _ = ∏ a, classLimit S K c (f a) := by
      apply Finset.prod_congr rfl
      intro a _
      exact (classLimit_of_channel_stable hPL K hRS c a _ (hf a)).symm

/-- Moment-free CDC programs have factorization at every degree without rank assumptions. -/
theorem classLimit_factorization_all (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    (K : ℕ) (c : C) (f : Fin (S.size c) → (Fin K → ℝ) → ℝ) (hf : ∀ a, PLx (f a)) :
    blockLimit S.blocks K (classProductTest S c f) = ∏ a, classLimit S K c (f a) :=
  classLimit_factorization_all_stable hPL K
    (rankStableG_of_momentFree (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
      (jointPL_eφ S.blocks hPL) (jointPL_eψ S.blocks hPL) (momentFree_eφ S.blocks hMF) _) c f hf

#print axioms classLimit_factorization_all_stable
#print axioms classLimit_factorization_all

end TensorEngine.Blocks.CDC
