import TensorEngine.Proofs.VardimRate.BorelTails.WeightedKernel
import TensorEngine.Proofs.Programs.Measurable.ParamEvent

open MeasureTheory ProbabilityTheory Filter
open scoped RealInnerProductSpace Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {k : ℕ} {ι : Type} [Fintype ι] {M η : ℝ} {f : (Fin (k+1) → ℝ) → ℝ}

/-- The fixed-scale kernel applied at each unprojected row mean. -/
def rowSmooth (f : (Fin (k+1) → ℝ) → ℝ) (u : Fin k → ℝ) (m s : ℝ) : ℝ :=
  ∫ z, f (Fin.snoc (α := fun _ => ℝ) u (m+s*z)) ∂gaussianReal 0 1

lemma rowSmooth_bound (hb : ∀ u, |f u| ≤ M) (u : Fin k → ℝ) (m s : ℝ) :
    |rowSmooth f u m s| ≤ M := by
  rw [rowSmooth, ← Real.norm_eq_abs]
  exact (norm_integral_le_of_norm_le (integrable_const M) (ae_of_all _ fun z => by
    rw [Real.norm_eq_abs]
    exact hb _)).trans_eq (by simp)

lemma measurable_section (hf : Measurable f) (u : Fin k → ℝ) :
    Measurable fun y => f (Fin.snoc (α := fun _ => ℝ) u y) :=
  hf.comp ((measurable_snoc k).comp measurable_prodMk_left)

/-- On a bounded regressor set, one tolerance works for all bounded Borel sections. -/
private lemma rowSmooth_continuity (hf : Measurable f) (hb : ∀ u, |f u| ≤ M)
    (hM : 0 < M) (a : EuclideanSpace ℝ ι) {s L : ℝ} (hs : 0 < s) (hL : 0 ≤ L)
    (hη : 0 < η) :
    ∃ δ > (0:ℝ), ∀ b : EuclideanSpace ℝ ι, ∀ t, ‖b-a‖ < δ → |t-s| < δ →
      ∀ u (v : EuclideanSpace ℝ ι), ‖v‖ ≤ L →
      |rowSmooth f u ⟪b,v⟫ t - rowSmooth f u ⟪a,v⟫ s| ≤ η := by
  let R := (‖a‖+1)*L + s+1
  have hr : s+1 ≤ R := by
    unfold R
    linarith [mul_nonneg (by positivity : 0 ≤ ‖a‖+1) hL]
  obtain ⟨K,hK,hh⟩ := weighted_kernel_min 0 1 M (s/2) R le_rfl le_rfl hM
    (by positivity) (by linarith)
  let δ := min (min 1 (s/2)) (η/K/(L+1))
  have hd : 0 < δ := lt_min (lt_min one_pos (by positivity)) (by positivity)
  have hd₁ : δ ≤ 1 := (min_le_left _ _).trans (min_le_left _ _)
  have hds : δ ≤ s/2 := (min_le_left _ _).trans (min_le_right _ _)
  have hdη : δ*(L+1) ≤ η/K := (le_div_iff₀ (by positivity)).1 (min_le_right _ _)
  refine ⟨δ,hd,fun b t ha ht u v hv => ?_⟩
  have hb' : ‖b‖ ≤ ‖a‖+1 := by linarith [norm_le_norm_add_norm_sub' b a]
  have hbound (w : EuclideanSpace ℝ ι) (hw : ‖w‖ ≤ ‖a‖+1) : |⟪w,v⟫| ≤ R * 1^(1:ℝ) := by
    rw [Real.one_rpow, mul_one]
    exact (abs_real_inner_le_norm _ _).trans ((mul_le_mul hw hv (norm_nonneg _) (by positivity)).trans
      (by
        unfold R
        linarith))
  have ht' := abs_lt.1 ht
  have h := hh 1 le_rfl (η/K) (by positivity) _ (measurable_section hf u)
    (fun y => by
      simpa only [Real.rpow_zero, mul_one] using hb (Fin.snoc (α := fun _ => ℝ) u y)) _ _ t s
    (hbound b hb') (hbound a (by linarith)) ⟨by linarith, by linarith⟩
    ⟨by linarith,by linarith⟩ (by
      rw [Real.one_rpow,mul_one,← inner_sub_left]
      have he := (abs_real_inner_le_norm (b-a) v).trans
        (mul_le_mul ha.le hv (norm_nonneg _) hd.le)
      linarith)
  refine h.trans ((mul_le_mul_of_nonneg_left (min_le_right _ _) hK.le).trans_eq ?_)
  rw [Real.one_rpow,mul_one,mul_div_cancel₀ _ hK.ne']

/-- The nonuniform part of the comparison can be paid by a bounded prefix test of small mean. -/
lemma smoothing_exception (ν : Measure (Fin k → ℝ)) [IsProbabilityMeasure ν]
    (hf : Measurable f) (hb : ∀ u, |f u| ≤ M) (hM : 0 < M)
    (a : EuclideanSpace ℝ ι) {s : ℝ} (hs : 0 < s) (hη : 0 < η)
    (v : (Fin k → ℝ) → EuclideanSpace ℝ ι) (hv : Measurable v) :
    ∃ δ > (0:ℝ), ∃ g : (Fin k → ℝ) → ℝ, Measurable g ∧ (∀ u, |g u| ≤ 2*M) ∧
      (∀ u w, v u = v w → g u = g w) ∧ (∫ u, g u ∂ν) < η ∧
      ∀ b : EuclideanSpace ℝ ι, ∀ t, ‖b-a‖ < δ → |t-s| < δ → ∀ u,
        |rowSmooth f u ⟪b,v u⟫ t - rowSmooth f u ⟪a,v u⟫ s| ≤ g u + η := by
  let g := fun n : ℕ => {u | (n:ℝ) < ‖v u‖}.indicator (fun _ => 2*M)
  have hm (n) : Measurable (g n) := measurable_const.indicator
    (measurableSet_lt measurable_const hv.norm)
  have hg (n u) : g n u = if (n:ℝ) < ‖v u‖ then 2*M else 0 := by
    simp [g,Set.indicator]
  have hbd (n u) : |g n u| ≤ 2*M := by
    rw [hg]
    split_ifs
    · exact (abs_of_pos (by positivity)).le
    rw [abs_zero]
    positivity
  have ht : Tendsto (fun n => ∫ u, g n u ∂ν) atTop (𝓝 0) := by
    rw [← integral_zero _ _ (μ := ν)]
    refine tendsto_integral_of_dominated_convergence (fun _ => 2*M)
      (fun n => (hm n).aestronglyMeasurable) (integrable_const _)
      (fun n => ae_of_all _ fun u => by
        rw [Real.norm_eq_abs]
        exact hbd n u)
      (ae_of_all _ fun u => tendsto_const_nhds.congr' ?_)
    filter_upwards [tendsto_natCast_atTop_atTop.eventually_ge_atTop ‖v u‖] with n hn
    rw [hg,ite_eq_right (not_lt.mpr hn)]
  obtain ⟨n,hn⟩ := (ht.eventually_lt_const hη).exists
  obtain ⟨δ,hd,hh⟩ := rowSmooth_continuity hf hb hM a hs (Nat.cast_nonneg n) hη
  refine ⟨δ,hd,g n,hm n,hbd n,fun u w he => by simp only [hg,he],hn,fun b t ha ht u => ?_⟩
  rw [hg]
  split_ifs with h
  · exact (abs_sub _ _).trans ((add_le_add (rowSmooth_bound hb _ _ _) (rowSmooth_bound hb _ _ _)).trans
      (by linarith))
  · rw [zero_add]
    exact hh b t ha ht u _ (not_lt.1 h)

end TensorEngine.Programs.Measurable
