import TensorEngine.Proofs.Sphere.Power
import TensorEngine.Proofs.Sphere.Tilt

noncomputable section
namespace TensorEngine.Sphere
open scoped RealInnerProductSpace
variable {E Y : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]
variable {q : E → ℝ} {d ε : ℝ} {x w : E}

lemma Gauge.nonneg (hq : Gauge q) (x : E) : 0 ≤ q x := by
  by_cases hx : x = 0
  · rw [hx, hq.zero]
  exact (hq.pos x hx).le

lemma Gauge.unit (hq : Gauge q) (hx : x ≠ 0) : radial q x = (q (dir x))⁻¹ • dir x := by
  have hp := norm_pos_iff.mpr hx
  rw [dir, hq.ray _ _ (by positivity), mul_inv_rev, inv_inv, smul_smul, mul_assoc,
    mul_inv_cancel₀ hp.ne', mul_one, radial]

lemma Gauge.invariant (hq : Gauge q) (x : E) {c : ℝ} (hc : 0 < c) :
    radial q (c • x) = radial q x := by
  rw [radial, hq.ray _ _ hc, mul_inv_rev, smul_smul, mul_assoc, inv_mul_cancel₀ hc.ne', mul_one, radial]

lemma interpolate (hq : Gauge q) (d ε : ℝ) (x : E) :
    floored q d ε x = damp d ε (q x) • radial q x := by
  by_cases hx : x = 0
  · simp [hx, floored, radial]
  rw [damp, radial, smul_smul, mul_comm, ← mul_assoc, inv_mul_cancel₀ (hq.pos x hx).ne', one_mul, floored]

lemma floor_zero (hd : 0 < d) (he : 0 < ε) (hz : q 0 = 0) (hc : ContinuousAt q 0) :
    HasFDerivAt (floored q d ε) (ε ^ (-d⁻¹) • ContinuousLinearMap.id ℝ E) 0 := by
  have h : ContinuousAt (fun x => rate d ε (q x)) 0 :=
    ((hc.rpow_const (Or.inr hd.le)).add continuousAt_const).rpow_const
      (Or.inl (by simp [hz, Real.zero_rpow hd.ne', he.ne']))
  have t := (h.sub (continuousAt_const (y := ε ^ (-d⁻¹)))).norm.tendsto
  simp only [Pi.sub_apply, rate, hz, Real.zero_rpow hd.ne', zero_add, sub_self, norm_zero] at t
  apply hasFDerivAt_iff_tendsto.mpr
  refine squeeze_zero (fun y => by positivity) (fun y => ?_) t
  simp only [floored, rate, smul_zero, sub_zero, smul_apply,
    ContinuousLinearMap.id_apply, ← sub_smul, norm_smul]
  by_cases hy : y = 0
  · simp [hy]
  have := norm_pos_iff.mpr hy
  exact le_of_eq (by field_simp)

lemma scaling (hq : Gauge q) (hd : 0 < d) (he : 0 < ε) {c : ℝ} (hc : 0 < c) (x : E) :
    floored q d ε (c • x) = floored q d (ε / c ^ d) x := by
  have := hq.nonneg x
  have h : 0 < c ^ d := by positivity
  rw [floored, floored, hq.ray _ _ hc, smul_smul, rate, rate, Real.mul_rpow hc.le this,
    show c ^ d * q x ^ d + ε = c ^ d * (q x ^ d + ε / c ^ d) by field_simp,
    Real.mul_rpow h.le (by positivity), Real.rpow_neg h.le, Real.rpow_rpow_inv hc.le hd.ne']
  congr 1
  field_simp

lemma scaling_error (hq : Gauge q) (hd : 0 < d) (he : 0 < ε) {c : ℝ} (hc : 0 < c)
    (hx : x ≠ 0) :
    ‖floored q d ε (c • x) - floored q d ε x‖ ≤
      ε / (q x ^ d) / d * |c ^ (-d) - 1| * ‖radial q x‖ := by
  have hs := hq.pos x hx
  have h : 0 < c ^ d := by positivity
  rw [scaling hq hd he hc, interpolate hq, interpolate hq, high hd (by positivity) hs,
    high hd he hs, ← sub_smul, norm_smul, Real.norm_eq_abs]
  apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
  have diff : ∀ u v : ℝ, 0 ≤ u → 0 ≤ v → |decay d u - decay d v| ≤ |u - v| / d := by
    intro u v hu hv
    rcases le_total u v with h | h
    · rw [abs_of_nonneg (sub_nonneg.mpr (decay_mono hd hu h)), abs_sub_comm u v,
        abs_of_nonneg (sub_nonneg.mpr h)]
      exact decay_diff hd hu h
    rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr (decay_mono hd hv h)),
      abs_of_nonneg (sub_nonneg.mpr h)]
    exact decay_diff hd hv h
  apply (diff _ _ (by positivity) (by positivity)).trans_eq
  rw [Real.rpow_neg hc.le, show ε / c ^ d / q x ^ d - ε / q x ^ d =
    ε / q x ^ d * ((c ^ d)⁻¹ - 1) by field_simp, abs_mul, abs_of_pos (by positivity : 0 < ε / q x ^ d)]
  ring

lemma euler (hs : 0 < q x) (ray : ∀ c : ℝ, 0 < c → q (c • x) = c * q x)
    (diff : HasFDerivAt q (q x • innerSL ℝ w) x) : ⟪w, x⟫ = 1 := by
  have d : HasDerivAt (fun t : ℝ => t • x) x 1 := by simpa using (hasDerivAt_id' (1 : ℝ)).smul_const x
  have e : HasFDerivAt q (q x • innerSL ℝ w) ((fun t : ℝ => t • x) 1) := by simpa
  have eq := (e.comp_hasDerivAt 1 d).unique (((hasDerivAt_id' (1 : ℝ)).mul_const (q x)).congr_of_eventuallyEq
    (by filter_upwards [lt_mem_nhds zero_lt_one] with t ht using ray t ht))
  simpa [hs.ne'] using eq

variable [FiniteDimensional ℝ E]

lemma product_rule {r : E → ℝ} {τ : ℝ}
    (diff : HasFDerivAt r ((-r x * τ) • innerSL ℝ w) x) :
    let F (z : E) := r z • z
    DifferentiableAt ℝ F x ∧ (∀ v, fderiv ℝ F x v = r x • tilt τ x w v) ∧
    ∀ g, (fderiv ℝ F x).adjoint g = r x • tilt τ w x g := by
  have h := diff.fun_smul (hasFDerivAt_id (𝕜 := ℝ) x)
  simp only [id_eq] at h
  have d (v : E) : fderiv ℝ (fun z => r z • z) x v = r x • tilt τ x w v := by
    rw [h.fderiv]
    simp [tilt]
    module
  refine ⟨h.differentiableAt, d, fun g => ?_⟩
  apply ext_inner_right ℝ
  intro v
  rw [ContinuousLinearMap.adjoint_inner_left, d]
  simp only [tilt, inner_sub_left, inner_sub_right, real_inner_smul_left, real_inner_smul_right,
    real_inner_comm x g]
  ring

omit [FiniteDimensional ℝ E] in
lemma floor_diff (hd : 0 < d) (he : 0 ≤ ε) (hs : 0 < q x)
    (diff : HasFDerivAt q (q x • innerSL ℝ w) x) :
    HasFDerivAt (fun z => rate d ε (q z))
      ((-rate d ε (q x) * weight d ε (q x)) • innerSL ℝ w) x := by
  have hp : 0 < q x ^ d + ε := by positivity
  convert! (((diff.rpow_const (p := d) (Or.inl hs.ne')).add_const ε).rpow_const
    (p := -d⁻¹) (Or.inl hp.ne')) using 1
  rw [smul_smul, smul_smul, Real.rpow_sub_one hp.ne', Real.rpow_sub_one hs.ne']
  congr 1
  unfold rate weight
  field_simp

lemma radial_diff (hs : 0 < q x) (diff : HasFDerivAt q (q x • innerSL ℝ w) x) :
    DifferentiableAt ℝ (radial q) x ∧
    (∀ v, fderiv ℝ (radial q) x v = (q x)⁻¹ • tilt 1 x w v) ∧
    ∀ g, (fderiv ℝ (radial q) x).adjoint g = (q x)⁻¹ • tilt 1 w x g := by
  have h := floor_diff (d := 1) zero_lt_one (ε := 0) le_rfl hs diff
  simp only [rate, weight, inv_one, Real.rpow_one, add_zero, Real.rpow_neg_one, div_self hs.ne'] at h
  exact product_rule (r := fun z => (q z)⁻¹) (τ := 1) h

end TensorEngine.Sphere
