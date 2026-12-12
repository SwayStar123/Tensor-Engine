import TensorEngine.Proofs.GaussPi
import TensorEngine.Proofs.Programs.Measurable.CondLaw
import TensorEngine.Proofs.Programs.Measurable.RowConcentration
import TensorEngine.Proofs.Programs.Measurable.GaussShift

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable

/-- The two Gaussian scores share one quadratic envelope at any scale bounded below. -/
lemma gaussian_score_le {σ v : ℝ} (hσ : 0 < σ) (hv : σ ≤ v) (dm ds x : ℝ) :
    |x*dm+(x^2-1)*ds| / v ≤ (|dm| + |ds|) / σ * (1+x^2) := by
  let C := (|dm| + |ds|) / σ
  have hx : |x| ≤ 1+x^2 := abs_le.2 ⟨by nlinarith [sq_nonneg (x+1/2)], by nlinarith [sq_nonneg (x-1/2)]⟩
  have hxx : |x^2-1| ≤ 1+x^2 := by
    exact abs_le.2 ⟨by linarith [sq_nonneg x], by linarith⟩
  calc |x*dm+(x^2-1)*ds| / (v) ≤ |x*dm+(x^2-1)*ds| / σ :=
        div_le_div_of_nonneg_left (abs_nonneg _) hσ hv
    _ ≤ (|x| * |dm| + |x^2-1| * |ds|) / σ := by
        apply div_le_div_of_nonneg_right _ hσ.le
        calc
          _ ≤ |x*dm| + |((x^2-1)*ds)| := abs_add_le _ _
          _ = _ := by rw [abs_mul, abs_mul]
    _ ≤ C * (1+x^2) := by
      dsimp [C]
      apply (div_le_iff₀ hσ).2
      have h := add_le_add (mul_le_mul_of_nonneg_right hx (abs_nonneg dm))
        (mul_le_mul_of_nonneg_right hxx (abs_nonneg ds))
      calc _ ≤ _ := h
           _ = _ := by field_simp

/-- Gaussian marginal comparison in L¹, uniform in the means. -/
lemma gaussian_kernel_l1 (a a' s s' σ : ℝ) (hσ : 0 < σ) (hs : σ ≤ s) (hs' : σ ≤ s') :
    (∫ y, |gaussianPDFReal a (s^2).toNNReal y - gaussianPDFReal a' (s'^2).toNNReal y|) ≤
      (2 / σ) * (|a - a'| + |s - s'|) := by
  let dm := a' - a
  let ds := s' - s
  let C := (|dm| + |ds|) / σ
  let μ := gaussianReal 0 1
  let g (y : ℝ) := if gaussDens a' s' y < gaussDens a s y then (-1 : ℝ) else 1
  have hg : Measurable g :=
    Measurable.ite (measurableSet_lt (measurable_gaussDens a' s') (measurable_gaussDens a s))
      measurable_const measurable_const
  have hg₁ (y : ℝ) : |g y| = 1 := by
    unfold g
    split_ifs <;> norm_num
  have hi (m b : ℝ) : Integrable (fun x => g (m+b*x)) μ :=
    (integrable_const (1 : ℝ)).mono' (hg.comp (by fun_prop)).aestronglyMeasurable
      (ae_of_all _ fun x => by simp [Real.norm_eq_abs, hg₁])
  have hC : 0 ≤ C := div_nonneg (add_nonneg (abs_nonneg _) (abs_nonneg _)) hσ.le
  have hs₀ : 0 < s := hσ.trans_le hs
  have hs₁ : 0 < s' := hσ.trans_le hs'
  have ha' : a + dm = a' := by
    dsimp [dm]
    ring
  have hb' : s + ds = s' := by
    dsimp [ds]
    ring
  have hm₂ := memLp_id_gaussianReal (μ := (0 : ℝ)) (v := 1) 2
  have hi₂ : Integrable (fun x : ℝ => x^2) μ := by
    simpa only [μ, id_eq, Real.norm_eq_abs, sq_abs] using hm₂.integrable_norm_pow'
  have hmoment : (∫ x : ℝ, x^2 ∂μ) = 1 := by
    have h := variance_id_gaussianReal (μ := 0) (v := 1)
    rw [variance_eq_integral aemeasurable_id] at h
    simpa only [μ, id_eq, integral_id_gaussianReal, sub_zero, NNReal.coe_one] using h
  have henv : Integrable (fun x : ℝ => C * (1+x^2)) μ := ((integrable_const _).add hi₂).const_mul _
  have hInt : (∫⁻ x : ℝ, ENNReal.ofReal (C * (1+x^2)) ∂μ) = ENNReal.ofReal (2*C) := by
    rw [← ofReal_integral_eq_lintegral_ofReal henv (ae_of_all _ fun _ => by positivity),
      integral_const_mul, integral_add (integrable_const _) hi₂, hmoment, integral_const]
    norm_num [mul_comm]
  have hm := abs_gauss_affine_sub_le hg (dm := dm) (ds := ds) hs₀ (by rwa [hb'])
    (mul_nonneg zero_le_two hC) (hi a s) (hi (a+dm) (s+ds)) (fun t ht => ?_)
  · rw [ha', hb', integral_affine_gaussianReal hs₁ _ hg, integral_affine_gaussianReal hs₀ _ hg,
      ← integral_sub (integrable_gaussDens_mul hs₁ _ hg (hi a' s'))
        (integrable_gaussDens_mul hs₀ _ hg (hi a s))] at hm
    have he (y : ℝ) :
        gaussDens a' s' y * g y - gaussDens a s y * g y =
          |gaussDens a s y - gaussDens a' s' y| := by
      dsimp [g]
      split_ifs with h
      · rw [abs_of_nonneg (sub_nonneg.2 h.le)]
        ring
      · rw [abs_of_nonpos (sub_nonpos.2 (le_of_not_gt h))]
        ring
    simp_rw [he] at hm
    rw [gaussianPDFReal_eq_gaussDens hs₀, gaussianPDFReal_eq_gaussDens hs₁]
    have heq : 2*C = (2/σ)*(|a-a'| + |s-s'|) := by
      dsimp [C, dm, ds]
      rw [abs_sub_comm a' a, abs_sub_comm s' s]
      ring
    exact heq ▸ (le_abs_self _).trans hm
  · have hst : σ ≤ s + t * ds := by
      dsimp [ds]
      nlinarith [mul_nonneg ht.1 (sub_nonneg.2 hs'),
        mul_nonneg (sub_nonneg.2 ht.2) (sub_nonneg.2 hs)]
    refine (lintegral_mono fun x => ?_).trans_eq hInt
    rw [← ofReal_norm, Real.norm_eq_abs, abs_mul, hg₁, one_mul,
      abs_div, abs_of_pos (hσ.trans_le hst)]
    apply ENNReal.ofReal_le_ofReal
    exact gaussian_score_le hσ hst dm ds x

open Matrix in
/-- Bounded Borel projected-column concentration about the independent centre, up to the trace bias. -/
lemma projected_bounded_tail {m : ℕ} (hm : 0 < m) (P : Matrix (Fin m) (Fin m) ℝ)
    (hP : P.transpose = P) (hP₂ : P * P = P) (hdiag : ∀ i, P i i ≤ 1/4)
    (a : Fin m → ℝ) (s M t : ℝ) (hs : 0 < s) (hM : 0 < M) (ht : 0 < t)
    (f : Fin m → ℝ → ℝ) (hf : ∀ i, Measurable (f i)) (hb : ∀ i x, |f i x| ≤ M) :
    stdPi m {e | t + 4 * M * P.trace / m ≤
      |((∑ i, f i (a i + s * (((1 : Matrix (Fin m) (Fin m) ℝ) - P).mulVec e) i)) -
        ∑ i, ∫ z, f i (a i + s*z) ∂gaussianReal 0 1) / m|} ≤
      ENNReal.ofReal (2 * Real.exp (-((m : ℝ) * t^2 / (4 * M^2)))) := by
  have hs₀ : ∀ i, P i i ≤ 1/2 := fun i => (hdiag i).trans (by norm_num)
  have hs₁ : ∀ i, P i i < 1 := fun i => (hs₀ i).trans_lt (by norm_num)
  have hs₂ : ∀ i, 0 ≤ P i i := fun i => by
    have hdiag' : P i i = ∑ j, P i j ^ 2 := by
      calc
        P i i = (P * P) i i := congrArg (fun Q : Matrix (Fin m) (Fin m) ℝ => Q i i) hP₂.symm
        _ = _ := by
          rw [Matrix.mul_apply]
          refine Finset.sum_congr rfl fun j _ => ?_
          have he : P j i = P i j := congrArg (fun Q : Matrix (Fin m) (Fin m) ℝ => Q i j) hP
          rw [he, pow_two]
    rw [hdiag']
    positivity
  let v (i : Fin m) := s * Real.sqrt (1-P i i)
  let g (i : Fin m) (x : ℝ) := f i (a i + v i*x)
  let μ := multivariateGaussian 0 (projCorr P)
  let γ := gaussianReal 0 1
  let z₀ (i : Fin m) := ∫ x, g i x ∂γ
  let z₁ (i : Fin m) := ∫ x, f i (a i+s*x) ∂γ
  let Z (T : EuclideanSpace ℝ (Fin m)) := (m : ℝ)⁻¹ * ∑ i, (g i (T i) - z₀ i)
  have hg (i) : Measurable (g i) := (hf i).comp (measurable_const.add (measurable_const.mul measurable_id))
  have hbias (i : Fin m) : |z₀ i-z₁ i| ≤ 4*M*P i i := by
    have hsqrt := Real.sq_sqrt (by linarith [hdiag i] : 0 ≤ 1-P i i)
    have hroot := Real.sqrt_nonneg (1-P i i)
    have hlow : s/2 ≤ v i := by
      have h : (1/2 : ℝ) ≤ Real.sqrt (1-P i i) := by
        exact (Real.le_sqrt (by norm_num) (by linarith [hdiag i])).2 (by linarith [hdiag i])
      dsimp [v]
      nlinarith [mul_le_mul_of_nonneg_left h hs.le]
    have hu : Real.sqrt (1-P i i) ≤ 1 := Real.sqrt_le_one.2 (by linarith [hs₂ i])
    have hgap : 1 - Real.sqrt (1-P i i) ≤ P i i := by nlinarith [mul_le_mul_of_nonneg_left hu hroot]
    have hv : 0 < v i := (half_pos hs).trans_le hlow
    have hi (b : ℝ) : Integrable (fun x => f i (a i+b*x)) γ :=
      (integrable_const M).mono' ((hf i).comp (measurable_const.add (measurable_const.mul measurable_id))).aestronglyMeasurable
        (ae_of_all _ fun x => by simpa [Real.norm_eq_abs] using hb i (a i+b*x))
    have hid (b : ℝ) (hb' : 0 < b) : Integrable (fun y => gaussDens (a i) b y * f i y) :=
      integrable_gaussDens_mul hb' _ (hf i) (hi b)
    dsimp [z₀,z₁,g,γ]
    rw [integral_affine_gaussianReal hv _ (hf i), integral_affine_gaussianReal hs _ (hf i),
      ← integral_sub (hid _ hv) (hid _ hs)]
    have hD (b : ℝ) (hb' : 0 < b) : Integrable (fun y => gaussDens (a i) b y) := by
      simpa only [mul_one] using integrable_gaussDens_mul hb' (a i)
        (g := fun _ => 1) measurable_const (integrable_const _)
    have hL := gaussian_kernel_l1 (a i) (a i) (v i) s (s/2) (half_pos hs) hlow (by linarith)
    rw [gaussianPDFReal_eq_gaussDens hv, gaussianPDFReal_eq_gaussDens hs, sub_self, abs_zero, zero_add] at hL
    have hV : |v i-s| ≤ s * P i i := by
      have hn : v i - s ≤ 0 := by
        dsimp [v]
        nlinarith [mul_le_mul_of_nonneg_left hu hs.le]
      rw [abs_of_nonpos hn]
      dsimp [v]
      nlinarith [mul_le_mul_of_nonneg_left hgap hs.le]
    calc
      _ ≤ ∫ y, M * |gaussDens (a i) (v i) y - gaussDens (a i) s y| := by
        rw [← Real.norm_eq_abs]
        refine (norm_integral_le_integral_norm _).trans (integral_mono
          ((hid _ hv).sub (hid _ hs)).norm (((hD _ hv).sub (hD _ hs)).abs.const_mul M) ?_)
        intro y
        dsimp only
        rw [Real.norm_eq_abs, ← sub_mul, abs_mul, mul_comm M]
        exact mul_le_mul_of_nonneg_left (hb i y) (abs_nonneg _)
      _ ≤ M * ((2 / (s/2)) * |v i-s|) := by
        rw [integral_const_mul]
        exact mul_le_mul_of_nonneg_left hL hM.le
      _ ≤ M * ((2/(s/2)) * (s*P i i)) := by gcongr
      _ = 4*M*P i i := by
        field_simp
        ring
  have hμ := prodIneq_multivariateGaussian (projCorr_posSemidef hP hP₂)
    (fun i => projCorr_diag (hs₁ i)) (projCorr_le_two hP hP₂ hs₀)
  have hG := hasSubgaussianMGF_avg hμ hm hM.le hg (fun i x => hb i _)
  let L := toEuclideanCLM (𝕜 := ℝ) (projStd P) ∘ WithLp.toLp 2
  have hLm : Measurable L := (toEuclideanCLM (𝕜 := ℝ) (projStd P)).continuous.measurable.comp
    (WithLp.measurable_toLp 2 _)
  have hlaw : (stdPi m).map L = μ := by
    unfold L μ
    rw [← Measure.map_map (toEuclideanCLM (𝕜 := ℝ) (projStd P)).continuous.measurable
      (WithLp.measurable_toLp 2 _), stdPi, map_pi_eq_stdGaussian, map_stdGaussian_projStd hP hP₂]
  let B : Set (EuclideanSpace ℝ (Fin m)) := {T | t ≤ |Z T|}
  have hZm : Measurable Z := measurable_const.mul (Finset.measurable_sum _ fun i _ =>
    ((hg i).comp (measurable_coord i)).sub_const _)
  have hBm : MeasurableSet B := measurableSet_le measurable_const hZm.abs
  have hsub : {e | t + 4*M*P.trace/m ≤
      |((∑ i, f i (a i + s*(((1 : Matrix (Fin m) (Fin m) ℝ)-P).mulVec e) i)) -
        ∑ i, z₁ i) / m|} ⊆ L ⁻¹' B := by
    intro e he
    change _ ≤ |(_ - _) / (m : ℝ)| at he
    rw [abs_div, Nat.abs_cast] at he
    have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
    have he' := (le_div_iff₀ hm').1 he
    have hb₀ : |∑ i, (z₀ i-z₁ i)| ≤ 4*M*P.trace :=
      (Finset.abs_sum_le_sum_abs _ _).trans (by
        rw [Matrix.trace, Finset.mul_sum]
        exact Finset.sum_le_sum fun i _ => hbias i)
    have heval (i) : f i (a i+s*(((1 : Matrix (Fin m) (Fin m) ℝ)-P).mulVec e) i) = g i (L e i) := by
      rw [projStd_row_scale (hs₁ i)]
      rw [← mul_assoc]
      rfl
    simp_rw [heval] at he'
    change t ≤ |Z (L e)|
    unfold Z
    rw [abs_mul, abs_inv, Nat.abs_cast, le_inv_mul_iff₀ hm', Finset.sum_sub_distrib]
    rw [Finset.sum_sub_distrib] at hb₀
    have htri := abs_sub_le (∑ i, g i (L e i)) (∑ i, z₀ i) (∑ i, z₁ i)
    rw [add_mul, div_mul_cancel₀ _ hm'.ne'] at he'
    linarith
  refine (measure_mono hsub).trans ?_
  rw [← Measure.map_apply hLm hBm, hlaw, ← ENNReal.ofReal_toReal (measure_ne_top _ _)]
  apply ENNReal.ofReal_le_ofReal
  have hsub' : B ⊆ {T | t ≤ Z T} ∪ {T | t ≤ -Z T} := by
    intro T h
    change t ≤ Z T ∨ t ≤ -Z T
    exact le_abs.1 (show t ≤ |Z T| from h)
  have heq : -t^2 / (2 * (2*M^2/(m : ℝ))) = -((m : ℝ)*t^2/(4*M^2)) := by
    field_simp
    <;> ring
  refine (measureReal_mono (μ := μ) hsub').trans ((measureReal_union_le _ _).trans ?_)
  rw [two_mul, ← heq]
  exact add_le_add (hG.measure_ge_le ht.le) (hG.neg.measure_ge_le ht.le)

end TensorEngine.VardimReal.BorelTails
