import TensorEngine.Proofs.VardimRate.BorelTails.Model
import TensorEngine.Proofs.Programs.Measurable.GaussShift

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable

/-- The two scales for unconditional i.i.d. truncation. -/
inductive TailScale
  | power (β : ℝ)
  | logarithmic (γ : ℝ)

/-- Real exponent scale, evaluated on nonnegative arguments. -/
def TailScale.eval : TailScale → ℝ → ℝ
  | .power β => fun x => x ^ β
  | .logarithmic γ => logScale γ

/-- Allowed range before applying dominated truncation. -/
def TailScale.Valid : TailScale → Prop
  | .power β => 0 < β ∧ β ≤ 1
  | .logarithmic γ => 1 < γ

/-- Both admissible scales increase with nonnegative width. -/
theorem TailScale.eval_mono (H : TailScale) (hH : H.Valid) {x y : ℝ}
    (hx : 0 ≤ x) (hxy : x ≤ y) : H.eval x ≤ H.eval y := by
  cases H with
  | power β =>
    exact Real.rpow_le_rpow hx hxy hH.1.le
  | logarithmic γ =>
    have hγ : 0 ≤ γ := zero_le_one.trans hH.le
    exact Real.rpow_le_rpow (Real.log_nonneg (by linarith))
      (Real.log_le_log (by linarith) (by linarith)) hγ

private theorem terminalExponent_pos {b r : ℝ} (hb : 0 ≤ b) (hr : 0 < r) :
    0 < (if b = 0 then 1 else 2 / (b*r)) := by
  split_ifs with h
  · exact one_pos
  · exact div_pos (by norm_num) (mul_pos (lt_of_le_of_ne hb (Ne.symm h)) hr)

theorem polynomial_exponent_valid (D : ℕ) {q b : ℝ} (hq : 1 ≤ q) (hb : 0 ≤ b) :
    (TailScale.power (exponent D q b)).Valid := by
  have hq₀ := zero_lt_one.trans_le hq
  refine ⟨?_, min_le_left _ _⟩
  unfold exponent
  exact lt_min one_pos (lt_min (by positivity) (terminalExponent_pos hb (pow_pos hq₀ _)))

theorem forward_exponent_valid (D : ℕ) {q b : ℝ} (hq : 1 ≤ q) (hb : 0 ≤ b) :
    (TailScale.power (forwardExponent D q b)).Valid := by
  have hq₀ := zero_lt_one.trans_le hq
  have hp : 0 < (if b = 0 then 1 else 2 / b) := by simpa only [mul_one] using terminalExponent_pos hb one_pos
  by_cases h : D ≤ 1
  · change 0 < forwardExponent D q b ∧ forwardExponent D q b ≤ 1
    rw [forwardExponent, ite_eq_left h]
    exact ⟨lt_min one_pos hp, min_le_left _ _⟩
  · change 0 < forwardExponent D q b ∧ forwardExponent D q b ≤ 1
    rw [forwardExponent, ite_eq_right h]
    exact ⟨lt_min (lt_min one_pos (by positivity)) hp, (min_le_left _ _).trans (min_le_left _ _)⟩

/-- Dominated one-sided concentration with constants uniform in the dominated observable. -/
lemma dominated_iid_tail {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (H : TailScale) (hH : H.Valid) (Y : Ω → ℝ) (hY : Measurable Y) (hY₀ : ∀ x, 0 ≤ Y x)
    (K a : ℝ) (hK : 0 < K) (ha : 0 < a)
    (hdom : ∀ t ≥ 0, μ {x | t < Y x} ≤ ENNReal.ofReal (K * Real.exp (-(a * H.eval t)))) :
    ∃ C > (0 : ℝ), ∃ c > (0 : ℝ), ∀ (X : Ω → ℝ), Measurable X →
      (∀ x, 0 ≤ X x ∧ X x ≤ Y x) → ∀ (m : ℕ), 0 < m → ∀ δ : ℝ, 0 < δ → δ ≤ 1 →
        Measure.pi (fun _ : Fin m => μ)
          {x | (∫ z, X z ∂μ) + δ < (∑ i, X (x i)) / m} ≤
            ENNReal.ofReal (C * Real.exp (-(c * δ^2 * H.eval m))) := by
  sorry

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
  have hg₁ (y : ℝ) : |g y| = 1 := by unfold g; split_ifs <;> norm_num
  have hi (m b : ℝ) : Integrable (fun x => g (m+b*x)) μ :=
    (integrable_const (1 : ℝ)).mono' (hg.comp (by fun_prop)).aestronglyMeasurable
      (ae_of_all _ fun x => by simp [Real.norm_eq_abs, hg₁])
  have hC : 0 ≤ C := div_nonneg (add_nonneg (abs_nonneg _) (abs_nonneg _)) hσ.le
  have hs₀ : 0 < s := hσ.trans_le hs
  have hs₁ : 0 < s' := hσ.trans_le hs'
  have ha' : a + dm = a' := by dsimp [dm]; ring
  have hb' : s + ds = s' := by dsimp [ds]; ring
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
    have hx : |x| ≤ 1+x^2 := abs_le.2 ⟨by nlinarith [sq_nonneg (x+1/2)], by nlinarith [sq_nonneg (x-1/2)]⟩
    have hxx : |x^2-1| ≤ 1+x^2 := by
      exact abs_le.2 ⟨by linarith [sq_nonneg x], by linarith⟩
    calc |x*dm+(x^2-1)*ds| / (s+t*ds) ≤ |x*dm+(x^2-1)*ds| / σ :=
          div_le_div_of_nonneg_left (abs_nonneg _) hσ hst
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

/-- Bounded Borel projected-column concentration about the independent centre, up to the trace bias. -/
lemma projected_bounded_tail {m : ℕ} (hm : 0 < m) (P : Matrix (Fin m) (Fin m) ℝ)
    (hP : P.transpose = P) (hP₂ : P * P = P) (hdiag : ∀ i, P i i ≤ 1/4)
    (a : Fin m → ℝ) (s M t : ℝ) (hs : 0 < s) (hM : 0 < M) (ht : 0 < t)
    (f : Fin m → ℝ → ℝ) (hf : ∀ i, Measurable (f i)) (hb : ∀ i x, |f i x| ≤ M) :
    stdPi m {e | t + 4 * M * P.trace / m ≤
      |((∑ i, f i (a i + s * (((1 : Matrix (Fin m) (Fin m) ℝ) - P).mulVec e) i)) -
        ∑ i, ∫ z, f i (a i + s*z) ∂gaussianReal 0 1) / m|} ≤
      ENNReal.ofReal (2 * Real.exp (-((m : ℝ) * t^2 / (4 * M^2)))) := by
  sorry

end TensorEngine.VardimReal.BorelTails
