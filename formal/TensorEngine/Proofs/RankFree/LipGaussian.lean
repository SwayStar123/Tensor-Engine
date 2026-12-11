import TensorEngine.Proofs.RankFree.LipVector
import TensorEngine.Proofs.Poincare.Concentration
import TensorEngine.Proofs.Poincare.StdGaussian

open MeasureTheory ProbabilityTheory
open scoped NNReal ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

variable {ι : Type*} [Fintype ι]

abbrev RawGaussian (ι : Type*) [Fintype ι] : Measure (ι → ℝ) :=
  Measure.pi fun _ => gaussianReal 0 1

abbrev Eucl (ι : Type*) [Fintype ι] := EuclideanSpace ℝ ι

/-- McShane extension from any set of Gaussian seed arrays. -/
lemma raw_lip_extension {S : Set (ι → ℝ)} {f : (ι → ℝ) → ℝ} {D : ℝ}
    (hD : 0 ≤ D) (h : ∀ x ∈ S, ∀ y ∈ S, |f x - f y| ≤ D * euclid (x - y)) :
    ∃ F : Eucl ι → ℝ, LipschitzWith ⟨D, hD⟩ F ∧
      Set.EqOn (fun W => F (WithLp.toLp 2 W)) f S := by
  let e := MeasurableEquiv.toLp 2 (ι → ℝ)
  have hl : LipschitzOnWith ⟨D, hD⟩ (f ∘ e.symm) (e.symm ⁻¹' S) :=
    LipschitzOnWith.of_dist_le_mul fun x hx y hy => by
      have hd : dist x y = euclid (e.symm x - e.symm y) := by
        simp [euclid, EuclideanSpace.dist_eq, Real.dist_eq, e]
      rw [Real.dist_eq, hd]
      exact h _ hx _ hy
  obtain ⟨F, hF, he⟩ := hl.extend_real
  refine ⟨F, hF, fun W hW => ?_⟩
  exact (he (x := e W) (by simpa using hW)).symm.trans (by simp)

lemma raw_integrable_abs_pow {F : Eucl ι → ℝ} {D : ℝ≥0} (hF : LipschitzWith D F)
    (b : ℝ) (q : ℕ) :
    Integrable (fun W => |F (WithLp.toLp 2 W) - b| ^ q) (RawGaussian ι) := by
  let e := MeasurableEquiv.toLp 2 (ι → ℝ)
  have he : (RawGaussian ι).map e = stdGaussian (Eucl ι) := map_pi_eq_stdGaussian
  have hi := Poincare.integrable_abs_pow hF b q
  rw [← he] at hi
  exact (integrable_map_measure ((hF.continuous.sub continuous_const).abs.pow q).aestronglyMeasurable
    e.measurable.aemeasurable).1 hi

lemma raw_gaussian_tail {F : Eucl ι → ℝ} {D : ℝ≥0} (hF : LipschitzWith D F)
    (hD : 0 < D) {u : ℝ} (hu : 0 ≤ u) :
    RawGaussian ι {W | u ≤ |F (WithLp.toLp 2 W) - ∫ x, F x ∂stdGaussian (Eucl ι)|} ≤
      ENNReal.ofReal (2 * Real.exp (-(2 * u ^ 2 / (Real.pi ^ 2 * (D : ℝ) ^ 2)))) := by
  let e := MeasurableEquiv.toLp 2 (ι → ℝ)
  have he : (RawGaussian ι).map e = stdGaussian (Eucl ι) := map_pi_eq_stdGaussian
  have hh := Poincare.lipschitzWith_tail hF hD hu
  rw [← he, MeasurableEquiv.map_apply, he] at hh
  exact hh

lemma raw_mean_le_of_typical {F : Eucl ι → ℝ} {D : ℝ≥0} (hF : LipschitzWith D F)
    (hD : 0 < D) {A : Set (ι → ℝ)} {U : ℝ} (hA : 1 / 4 ≤ RawGaussian ι A)
    (hU : ∀ W ∈ A, |F (WithLp.toLp 2 W)| ≤ U) :
    |∫ x, F x ∂stdGaussian (Eucl ι)| ≤ U + 2 * Real.pi * (D : ℝ) := by
  let m := ∫ x, F x ∂stdGaussian (Eucl ι)
  let a := 2 * Real.pi * (D : ℝ)
  have hD' : (0 : ℝ) < D := NNReal.coe_pos.mpr hD
  have ha0 : 0 ≤ a := by dsimp [a]; positivity
  have ht := raw_gaussian_tail hF hD ha0
  have he : 2 * a ^ 2 / (Real.pi ^ 2 * (D : ℝ) ^ 2) = 8 := by
    dsimp [a]
    field_simp
    ring
  rw [he] at ht
  have hex : ENNReal.ofReal (2 * Real.exp (-(8 : ℝ))) < (1 : ℝ≥0∞) / 4 := by
    have hu : (2 : ℝ) * Real.exp (-8) ≤ 2 / 9 := by
      rw [Real.exp_neg]
      have h := Real.add_one_le_exp (8 : ℝ)
      exact mul_le_mul_of_nonneg_left (inv_anti₀ (by norm_num) (by linarith only [h])) (by norm_num)
    have hh : (2 : ℝ) * Real.exp (-8) < 1 / 4 := hu.trans_lt (by norm_num)
    simpa [ENNReal.ofReal_div_of_pos (by norm_num : (0 : ℝ) < 4)] using
      (ENNReal.ofReal_lt_ofReal_iff (by norm_num : (0 : ℝ) < 1 / 4)).2 hh
  by_contra! hb
  change U + a < |m| at hb
  have hsb : A ⊆ {W | a ≤ |F (WithLp.toLp 2 W) - m|} := by
    intro W hW
    have he' : (F (WithLp.toLp 2 W) - m) + (-F (WithLp.toLp 2 W)) = -m := by ring
    have htri := abs_add_le (F (WithLp.toLp 2 W) - m) (-F (WithLp.toLp 2 W))
    simp only [he', abs_neg] at htri
    change a ≤ |F (WithLp.toLp 2 W) - m|
    exact le_of_lt (by linarith only [hb, htri, hU W hW])
  exact (not_lt_of_ge (hA.trans ((measure_mono hsb).trans ht))) hex

lemma raw_even_moment_of_typical {F : Eucl ι → ℝ} {D : ℝ≥0} (hF : LipschitzWith D F)
    (hD : 0 < D) {A : Set (ι → ℝ)} {U : ℝ} (hU₀ : 0 ≤ U)
    (hA : 1 / 4 ≤ RawGaussian ι A) (hU : ∀ W ∈ A, |F (WithLp.toLp 2 W)| ≤ U)
    (r : ℕ) (hr : 0 < r) :
    ∫ W, |F (WithLp.toLp 2 W)| ^ (2 * r) ∂RawGaussian ι ≤
      ((r : ℝ) * D + U + 2 * Real.pi * (D : ℝ)) ^ (2 * r) := by
  let e := MeasurableEquiv.toLp 2 (ι → ℝ)
  let μ := stdGaussian (Eucl ι)
  let a := ∫ x, F x ∂μ
  let C := U + 2 * Real.pi * (D : ℝ)
  have he : (RawGaussian ι).map e = μ := map_pi_eq_stdGaussian
  have ha : |a| ≤ C := raw_mean_le_of_typical hF hD hA hU
  have hD' : (0 : ℝ) < D := NNReal.coe_pos.mpr hD
  have hm : (∫ W, |F (WithLp.toLp 2 W)| ^ (2 * r) ∂RawGaussian ι) =
      ∫ x, |F x| ^ (2 * r) ∂μ := by
    rw [← he, integral_map_equiv] <;> rfl
  rw [hm]
  have hb := Poincare.integral_le_add_pow (μ := μ) (Y := fun x => F x - a) (A := (r : ℝ) * D)
    (c := C) (by dsimp [C]; positivity) (fun _ => by positivity) r hr
    (Poincare.integrable_abs_pow hF a _) (by
      simpa only [(even_two_mul r).pow_abs] using Poincare.integral_centered_pow_le_of_lipschitzWith hF r hr)
    (g := fun x => |F x| ^ (2 * r)) (fun _ => by positivity) (fun x => by
      apply pow_le_pow_left₀ (abs_nonneg _)
      have hh := abs_add_le (F x - a) a
      rw [sub_add_cancel] at hh
      exact hh.trans (add_le_add le_rfl ha))
  simpa only [C, add_assoc] using hb

/-- Markov's inequality leaves mass 1/4 of a half-mass event below four times an integral bound. -/
lemma typical_of_integral {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {S : Set Ω} (hS : (1 : ℝ≥0∞) / 2 ≤ μ S) {g : Ω → ℝ}
    (hg : Measurable g) (hi : Integrable g μ) (h0 : ∀ x, 0 ≤ g x)
    {C : ℝ} (hC : 0 < C) (hb : ∫ x, g x ∂μ ≤ C) :
    (1 : ℝ≥0∞) / 4 ≤ μ {x | x ∈ S ∧ g x ≤ 4 * C} := by
  let E : Set Ω := {x | x ∈ S ∧ g x ≤ 4 * C}
  let A : Set Ω := {x | ENNReal.ofReal (4 * C) ≤ ENNReal.ofReal (g x)}
  have hAc : μ A ≤ (1 : ℝ≥0∞) / 4 := by
    have h := mul_meas_ge_le_lintegral hg.ennreal_ofReal (μ := μ) (ENNReal.ofReal (4 * C))
    have he : ENNReal.ofReal (4 * C) * μ A ≤ ENNReal.ofReal C := h.trans
      ((ofReal_integral_eq_lintegral_ofReal hi (Filter.Eventually.of_forall h0)).ge.trans
        (ENNReal.ofReal_le_ofReal hb))
    have hpos : ENNReal.ofReal (4 * C) ≠ 0 := (ENNReal.ofReal_pos.2 (by positivity)).ne'
    have hh : μ A ≤ ENNReal.ofReal C / ENNReal.ofReal (4 * C) :=
      (ENNReal.le_div_iff_mul_le (Or.inl hpos) (Or.inl ENNReal.ofReal_ne_top)).2
        ((mul_comm _ _).trans_le he)
    have heq : ENNReal.ofReal C / ENNReal.ofReal (4 * C) = (1 : ℝ≥0∞) / 4 := by
      rw [← ENNReal.ofReal_div_of_pos (by positivity : 0 < 4 * C)]
      rw [show C / (4 * C) = 1 / 4 by field_simp, ENNReal.ofReal_div_of_pos (by norm_num)]
      norm_num
    exact hh.trans_eq heq
  have hsub : S ⊆ A ∪ E := by
    intro x hx
    by_cases h : g x ≤ 4 * C
    · exact Or.inr ⟨hx, h⟩
    · exact Or.inl (ENNReal.ofReal_le_ofReal (le_of_not_ge h))
  have hs := hS.trans (((measure_mono hsub).trans (measure_union_le _ _)).trans (add_le_add hAc le_rfl))
  have hs' := ENNReal.toReal_mono (by finiteness : (1 : ℝ≥0∞) / 4 + μ E ≠ ∞) hs
  rw [ENNReal.toReal_add (by finiteness) (measure_ne_top μ E)] at hs'
  have hh : (1 / 4 : ℝ) ≤ (μ E).toReal := by norm_num at hs' ⊢; linarith
  simpa [ENNReal.ofReal_div_of_pos (by norm_num : (0 : ℝ) < 4), ENNReal.ofReal_toReal (measure_ne_top μ E)]
    using ENNReal.ofReal_le_ofReal hh

end TensorEngine.Programs.RankFree
