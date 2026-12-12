import TensorEngine.Proofs.Programs.Measurable.GaussShift
import TensorEngine.Proofs.Programs.Measurable.Controlled
import TensorEngine.Proofs.Programs.Measurable.Limit

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs.Measurable

/-- The two Gaussian scores share one quadratic envelope at any scale bounded below. -/
private lemma gaussian_score_le {σ v : ℝ} (hσ : 0 < σ) (hv : σ ≤ v) (dm ds x : ℝ) :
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

/-- Weighted kernel comparison takes the minimum of the size envelope and its derivative envelope. -/
lemma weighted_kernel_min (B d A σ M : ℝ) (hB : 0 ≤ B) (hd : 1 ≤ d)
    (hA : 0 < A) (hσ : 0 < σ) (hM : σ ≤ M) :
    ∃ K > (0 : ℝ), ∀ r ≥ (1 : ℝ), ∀ δ ≥ (0 : ℝ),
      ∀ (f : ℝ → ℝ), Measurable f → (∀ y, |f y| ≤ A * (r + |y| ^ (1 / d)) ^ B) →
      ∀ a a' s s' : ℝ, |a| ≤ M * r^d → |a'| ≤ M * r^d →
        s ∈ Set.Icc σ M → s' ∈ Set.Icc σ M → |a-a'| + |s-s'| ≤ δ * r^d →
        |(∫ z, f (a+s*z) ∂gaussianReal 0 1) - ∫ z, f (a'+s'*z) ∂gaussianReal 0 1| ≤
          K * min (r^B) (δ * r^(B+d)) := by
  obtain ⟨n,hn⟩ := exists_nat_ge B
  have hm := hσ.trans_le hM
  let μ := gaussianReal 0 1
  let C := A * (2+M)^B
  have hc : 0 < C := by
    unfold C
    positivity
  let V := fun x : ℝ => C * (1+|x|)^(n+2)
  have hv (x) : 0 ≤ V x := by
    unfold V
    positivity
  have hi : Integrable V μ := by
    have h : MemLp (fun x : ℝ => 1+|x|) ((n+2:ℕ) : ℝ≥0∞) μ :=
      (memLp_const (1:ℝ)).add (memLp_id_gaussianReal' _ (by finiteness)).abs
    have he (x : ℝ) : ‖1+|x|‖ = 1+|x| := by rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    simpa only [V,he] using h.integrable_norm_pow'.const_mul C
  let I := ∫ x, V x ∂μ
  have hI : 0 ≤ I := integral_nonneg hv
  let K := 2*I + I/σ + 1
  have hk : 0 < K := by
    unfold K
    positivity
  refine ⟨K,hk,fun r hr δ hδ f hf hg a a' s s' ha ha' hs hs' hδ' => ?_⟩
  have hr₀ := zero_lt_one.trans_le hr
  have hd₀ := zero_lt_one.trans_le hd
  have hb (m v : ℝ) (hm' : |m| ≤ M*r^d) (hv' : v ∈ Set.Icc σ M) (x : ℝ) :
      |f (m+v*x)| * (1+x^2) ≤ r^B * V x := by
    have hscale : |m+v*x| ≤ r^d * (M*(1+|x|)) := by
      have hh := abs_add_le m (v*x)
      rw [abs_mul, abs_of_pos (hσ.trans_le hv'.1)] at hh
      have hvx := mul_le_mul_of_nonneg_right hv'.2 (abs_nonneg x)
      have hr' := Real.one_le_rpow hr hd₀.le
      linarith [mul_le_mul_of_nonneg_right hr' (by positivity : 0 ≤ M*|x|)]
    have hroot : |m+v*x|^(1/d) ≤ r * (1 + M*(1+|x|)) := by
      refine (Real.rpow_le_rpow (abs_nonneg _) hscale (by positivity)).trans ?_
      rw [Real.mul_rpow (by positivity) (by positivity), ← Real.rpow_mul hr₀.le,
        mul_one_div_cancel hd₀.ne', Real.rpow_one]
      exact mul_le_mul_of_nonneg_left (by
        simpa using rpow_le_one_add_rpow (by positivity : 0 ≤ M*(1+|x|))
          (by positivity : 0 ≤ 1/d) (div_le_one_of_le₀ hd hd₀.le)) hr₀.le
    have hmz : r+|m+v*x|^(1/d) ≤ r * (2+M) * (1+|x|) := by
      linarith [mul_nonneg hr₀.le (abs_nonneg x)]
    have he : |f (m+v*x)| ≤ A * (r^B * (2+M)^B * (1+|x|)^n) := by
      refine (hg _).trans (mul_le_mul_of_nonneg_left ?_ hA.le)
      refine (Real.rpow_le_rpow (by positivity) hmz hB).trans ?_
      rw [Real.mul_rpow (by positivity) (by positivity), Real.mul_rpow hr₀.le (by positivity)]
      exact mul_le_mul_of_nonneg_left (by
        simpa only [Real.rpow_natCast] using Real.rpow_le_rpow_of_exponent_le
          (le_add_of_nonneg_right (abs_nonneg x)) hn) (by positivity)
    refine (mul_le_mul he (show 1+x^2 ≤ (1+|x|)^2 by nlinarith [sq_abs x,abs_nonneg x])
      (by positivity) (by positivity)).trans_eq ?_
    unfold V C
    rw [pow_add]
    ring
  have hi' (m v : ℝ) (hm' : |m| ≤ M*r^d) (hv' : v ∈ Set.Icc σ M) :
      Integrable (fun x => f (m+v*x)) μ ∧ |∫ x, f (m+v*x) ∂μ| ≤ r^B * I := by
    have hle (x) : ‖f (m+v*x)‖ ≤ r^B * V x := by
      rw [Real.norm_eq_abs]
      exact (le_mul_of_one_le_right (abs_nonneg _) (le_add_of_nonneg_right (sq_nonneg _))).trans
        (hb _ _ hm' hv' x)
    refine ⟨(hi.const_mul _).mono' (hf.comp (by fun_prop)).aestronglyMeasurable
      (ae_of_all _ hle), ?_⟩
    rw [← Real.norm_eq_abs, show r^B * I = ∫ x, r^B * V x ∂μ from (integral_const_mul _ _).symm]
    exact norm_integral_le_of_norm_le (hi.const_mul _) (ae_of_all _ hle)
  obtain ⟨hi₀,h₀⟩ := hi' a s ha hs
  obtain ⟨hi₁,h₁⟩ := hi' a' s' ha' hs'
  rw [mul_min_of_nonneg _ _ hk.le]
  refine le_min ?_ ?_
  · have hK : 2*I ≤ K := by
      unfold K
      linarith [div_nonneg hI hσ.le]
    refine (abs_sub _ _).trans ?_
    linarith [mul_le_mul_of_nonneg_right hK (show 0 ≤ r^B by positivity)]
  let dm := a'-a
  let ds := s'-s
  have he : a+dm = a' := by
    unfold dm
    ring
  have he' : s+ds = s' := by
    unfold ds
    ring
  rw [abs_sub_comm]
  have hder := abs_gauss_affine_sub_le hf (dm := dm) (ds := ds) (hσ.trans_le hs.1)
    (by
        rw [he']
        exact hσ.trans_le hs'.1) (show 0 ≤ K * (δ * r^(B+d)) by positivity)
    hi₀ (by
        rw [he,he']
        exact hi₁) (fun t ht => ?_)
  · rwa [he,he'] at hder
  have ht₀ := ht.1
  have ht₁ := ht.2
  have hst : s+t*ds ∈ Set.Icc σ M := by
    unfold ds
    constructor
    · nlinarith [hs.1, hs'.1]
    · nlinarith [hs.2, hs'.2]
  have hat : |a+t*dm| ≤ M*r^d := by
    unfold dm
    obtain ⟨hl,hu⟩ := abs_le.1 ha
    obtain ⟨hl',hu'⟩ := abs_le.1 ha'
    exact abs_le.2 ⟨by nlinarith, by nlinarith⟩
  let L := (|dm|+|ds|)/σ * r^B
  have hl : 0 ≤ L := by
    unfold L
    positivity
  refine le_trans (b := ∫⁻ x, ENNReal.ofReal (L * V x) ∂μ) (lintegral_mono fun x => ?_) ?_
  · rw [← ofReal_norm, Real.norm_eq_abs, abs_mul, abs_div, abs_of_pos (hσ.trans_le hst.1)]
    apply ENNReal.ofReal_le_ofReal
    refine (mul_le_mul_of_nonneg_left (gaussian_score_le hσ hst.1 dm ds x) (abs_nonneg _)).trans ?_
    unfold L
    rw [mul_left_comm, mul_assoc ((|dm|+|ds|)/σ) (r^B)]
    exact mul_le_mul_of_nonneg_left (hb _ _ hat hst x) (by positivity)
  · rw [← ofReal_integral_eq_lintegral_ofReal (hi.const_mul L)
      (ae_of_all _ fun x => mul_nonneg hl (hv x)), integral_const_mul]
    apply ENNReal.ofReal_le_ofReal
    have hK : I/σ ≤ K := by
      unfold K
      linarith
    have hh : |dm|+|ds| ≤ δ*r^d := by
      unfold dm ds
      rwa [abs_sub_comm, abs_sub_comm s' s]
    change L * I ≤ _
    rw [Real.rpow_add hr₀]
    calc
      _ = I/σ * ((|dm|+|ds|)*r^B) := by
        unfold L
        ring
      _ ≤ K * (δ*r^d*r^B) := mul_le_mul hK
        (mul_le_mul_of_nonneg_right hh (by positivity)) (by positivity) hk.le
      _ = _ := by ring

end TensorEngine.VardimReal.BorelTails

namespace TensorEngine.Programs.Measurable

variable {k : ℕ} {M : ℝ} {f : (Fin (k+1) → ℝ) → ℝ}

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

end TensorEngine.Programs.Measurable
