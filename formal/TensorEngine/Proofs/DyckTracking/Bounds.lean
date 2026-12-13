/- Uniform pivot and relative Stein bounds from the cancellation estimate on the preceding prefix. -/
import TensorEngine.Proofs.DyckTracking.Cancellation
import TensorEngine.Proofs.DyckTracking.Regression

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} (U : Usage C M)

abbrev Region (K : ℕ) (R : ℝ) := ↥(DyckRegion U K R)

abbrev laws (K : ℕ) (R : ℝ) (k : ℕ) := fun i : Region U K R => lawAt U i.val k

/-- The gate is null at all widths, or its second moment is uniformly positive. -/
def PivotBounds (K : ℕ) (R : ℝ) (k : ℕ) : Prop :=
  ∃ l S : ℝ, 0 < l ∧ 0 < S ∧ (∀ i : Region U K R, pivot U i.val k ≤ S) ∧
    ((∀ i : Region U K R, l ≤ pivot U i.val k) ∨ ∀ i : Region U K R, pivot U i.val k = 0)

/-- Relative, not merely absolute, control of the coefficient at a return. -/
def SteinBound (K : ℕ) (R : ℝ) (k t : ℕ) : Prop :=
  ∃ B : ℝ, 0 ≤ B ∧ ∀ i : Region U K R, |stein U i.val k t| ≤ B * U.refocusSum i.val k t

variable {U} (h : Admissible U K) (hk : k < K)
include h hk

lemma pivot_bounds (hu : RegularLaws (laws U K R k)) : PivotBounds U K R k := by
  obtain ⟨A,p,_,hg⟩ := h.gate_osc hk
  let f := fun u => gate U k u ^ 2
  have hm : Measurable f := hg.meas.pow_const _
  have hn : 0 ≤ f := fun _ => sq_nonneg _
  have hf (u) : |f u| ≤ A^2 * (1 + ‖u‖)^(p*2) := by
    rw [show f u = gate U k u ^ 2 from rfl, abs_pow, pow_mul, ← mul_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) (hg.growth u) _
  obtain ⟨B,hB,hb⟩ := hu.moments (p*2)
  have he (i : Region U K R) : pivot U i.val k = ∫ u, f u ∂laws U K R k i := h.pivot_eq i.val hk
  suffices H : (∃ l : ℝ, 0 < l ∧ ∀ i : Region U K R, l ≤ pivot U i.val k) ∨
      ∀ i : Region U K R, pivot U i.val k = 0 by
    have hh (i : Region U K R) : pivot U i.val k ≤ A^2 * B + 1 := by
      rw [he]
      refine le_trans ?_ ((mul_le_mul_of_nonneg_left (hb i) (sq_nonneg A)).trans (le_add_of_nonneg_right zero_le_one))
      rw [← integral_const_mul]
      exact integral_mono_of_nonneg (ae_of_all _ hn) (((hu.poly i) (p*2)).const_mul _)
        (ae_of_all _ fun u => (le_abs_self _).trans (hf u))
    rcases H with ⟨l,hl,hq⟩ | hq
    · exact ⟨l,_,hl,by positivity,hh,.inl hq⟩
    · exact ⟨1,_,one_pos,by positivity,hh,.inr hq⟩
  simp_rw [he]
  by_cases hp : ∃ i, 0 < ∫ u, f u ∂laws U K R k i
  · exact .inl (hu.lower f hm ⟨_,_,hf⟩ hn hp)
  · push Not at hp
    exact .inr fun i => le_antisymm (hp i) (integral_nonneg hn)

variable (ht : U.Opp t k)
include ht

omit h hk [Fintype C] [Nonempty C] [DecidableEq C] in
lemma budget_close (n : PosProfile C) :
  U.edgeRatio k n * budget U n k t (touched U k) = U.refocusSum n k t := by
  rw [Usage.refocusSum, ← refocusing_path_sum U ht, budget]
  apply congrArg (U.edgeRatio k n * ·)
  have hs : U.reads k ⊆ range k := fun j hj => mem_range.mpr (U.causal _ _ hj).1
  rw [← sum_subset hs]
  · exact sum_congr rfl fun j hj => by simp [touched, hj]
  · exact fun j _ hj => by simp [touched, hj]

lemma relative_bound (hu : Cancellation U (fun i : Region U K R => i.val) (laws U K R k))
    (hq : PivotBounds U K R t) : SteinBound U K R k t := by
  obtain ⟨A,p,_,hg⟩ := h.gate_osc hk
  obtain ⟨l,_,hl,_,_,hp⟩ := hq
  obtain ⟨B,hB,hb⟩ := hu p
  have ha := hg.nonneg
  refine ⟨B * A / l, by positivity, fun i => ?_⟩
  let n := i.val
  have H := h.regression n hk ht
  have hm := refocus_nonneg U n k t
  rcases le_or_gt (pivot U n t) 0 with hz | hz
  · rw [H.1 hz, abs_zero]
    exact mul_nonneg (by positivity) hm
  have hlow : l ≤ pivot U n t := (hp.resolve_right fun he => hz.ne' (he i)) i
  have he := budget_close ht n
  have hγ : 0 ≤ U.edgeRatio k n := sqrt_nonneg _
  have hc := hb i t ht.1 (partner_first U h.simple hk ht) _ _ _ hg
  rw [div_mul_eq_mul_div, le_div_iff₀ hl, mul_comm]
  refine (mul_le_mul_of_nonneg_right hlow (abs_nonneg _)).trans ?_
  rw [← abs_of_pos hz, ← abs_mul, H.2 hz, abs_mul, abs_of_nonneg hγ]
  exact (mul_le_mul_of_nonneg_left hc hγ).trans_eq (by rw [mul_left_comm, he])

lemma zero_stein (n : PosProfile C) (hz : pivot U n k = 0) : stein U n k t = 0 := by
  obtain ⟨h0,h1⟩ := h.regression n hk ht
  rcases le_or_gt (pivot U n t) 0 with hp | hp
  · exact h0 hp
  have he : ∀ᵐ u ∂lawAt U n k, gate U k u = 0 := by
    have hi := population_resStar_integrable h.borel (h.growth n) hk
    filter_upwards [resStar_ae_zero hi hz] with u hu
    exact (h.residual n hk u).symm.trans hu
  apply mul_left_cancel₀ hp.ne'
  rw [h1 hp, mul_zero, integral_congr_ae (g := fun _ => 0) (he.mono fun u hu => by rw [hu, mul_zero])]
  simp

omit h hk ht [Fintype C] [Nonempty C] [DecidableEq C] in
lemma refocus_upper (n : Region U K R) (hk : k < K) (t : ℕ) :
    U.refocusSum n.val k t ≤ Fintype.card (Refocusing U k t) * max R 0 := by
  exact (sum_le_sum fun T _ => (n.property k hk t T).trans (le_max_left R 0)).trans_eq (by simp)

omit h hk ht [Fintype C] [Nonempty C] [DecidableEq C] in
lemma transfer_single (n : PosProfile C) (ht : U.partners k = {t}) (j) :
    transfer U n k j = U.refocusSum n k t * touched U t j := by
  simp [transfer, ht, touched]

omit h hk ht [Fintype C] [Nonempty C] in
lemma osc_restrict {A : ℝ} {d : ℕ} (htk : t ≤ k)
    (hg : Osc A d (touched U t) (gate U t)) :
    Osc A d (touched U t) (fun u : Row k => gate U t (GenX.restrRow htk u)) := by
  have hn (u : Row k) : ‖GenX.restrRow htk u‖ ≤ ‖u‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr fun j => norm_le_pi_norm u (Fin.castLE htk j)
  refine ⟨hg.meas.comp (GenX.measurable_restrRow _), hg.nonneg,hg.weights,fun u => ?_,fun j _ u v huv => ?_⟩
  · exact (hg.growth _).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl (hn _)) _) hg.nonneg)
  by_cases hj : j < t
  · refine (hg.osc j hj _ _ (fun i hi => huv (Fin.castLE htk i) hi)).trans ?_
    rw [Prod.norm_def, Prod.norm_def]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (add_le_add le_rfl (max_le_max (hn u) (hn v))) _) (mul_nonneg hg.nonneg (hg.weights _))
  · have he : GenX.restrRow htk u = GenX.restrRow htk v := funext fun i =>
      huv (Fin.castLE htk i) (show i.val ≠ j by omega)
    rw [he, sub_self, abs_zero]
    exact mul_nonneg (mul_nonneg hg.nonneg (hg.weights _)) (by positivity)

lemma return_osc (hD : SteinBound U K R k t) :
    ∃ V d, 1 ≤ d ∧ ∀ i : Region U K R,
      Osc V d (transfer U i.val k) (meanAt U i.val k) := by
  obtain ⟨A,d,hd,hg⟩ := h.gate_osc (ht.1.trans hk)
  have hg' := osc_restrict ht.1.le hg
  obtain ⟨B,hB,hb⟩ := hD
  have ha := hg.nonneg
  let T := (Fintype.card (Refocusing U k t) : ℝ) * max R 0
  have hn : 0 ≤ T := by
    unfold T
    positivity
  refine ⟨B * (T+1) * A, d,hd,fun i => ?_⟩
  have he := h.return_mean i.val hk ht
  have hm := refocus_nonneg U i.val k t
  have hs := transfer_single i.val (partner_unique U h.simple hk ht)
  refine ⟨?_,by positivity,fun j => ?_,fun u => ?_,fun j hj u v huv => ?_⟩
  · simp_rw [funext he]
    exact measurable_const.mul hg'.meas
  · rw [hs]
    exact mul_nonneg hm (hg.weights _)
  · rw [he, abs_mul, mul_assoc (B * _)]
    refine mul_le_mul ((hb i).trans ?_) (hg'.growth u) (abs_nonneg _) (by positivity)
    exact mul_le_mul_of_nonneg_left ((refocus_upper i hk t).trans (le_add_of_nonneg_right zero_le_one)) hB
  · rw [he, he, ← mul_sub, abs_mul, hs]
    refine (mul_le_mul (hb i) (hg'.osc j hj u v huv) (abs_nonneg _) (mul_nonneg hB hm)).trans ?_
    have hw := hg.weights j
    have H := mul_le_mul_of_nonneg_right (show B ≤ B * (T+1) by nlinarith)
      (show 0 ≤ A * (U.refocusSum i.val k t * touched U t j) * (1 + ‖(u,v)‖)^d by positivity)
    convert H using 1 <;> ring

end TensorEngine.DyckTracking
