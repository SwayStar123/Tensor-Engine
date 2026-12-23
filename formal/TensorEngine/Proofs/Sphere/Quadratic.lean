import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import TensorEngine.Proofs.Sphere
import TensorEngine.OpsReal.Norm

/-! Quadratic statistics in the coordinates of the executed norm ops.
Use the sum inner product and expose the statistic and MS divisors separately. -/
noncomputable section
namespace TensorEngine.Sphere
open scoped RealInnerProductSpace
open Ops

variable {n : ℕ}

private abbrev row (x : Fin n → ℝ) : EuclideanSpace ℝ (Fin n) := WithLp.toLp 2 x

private lemma dot_row (x u : Fin n → ℝ) : ⟪row x, row u⟫ = ∑ i, u i * x i := by
  simp [PiLp.inner_apply, row]

lemma centre_projection (u : Fin n → ℝ) :
    row (centre n u) = (tangent (row fun _ : Fin n => 1)).starProjection (row u) := by
  rw [tangent, Submodule.starProjection_orthogonal_val, Submodule.starProjection_singleton,
    dot_row, EuclideanSpace.real_norm_sq_eq]
  ext i
  simp [row, centre_apply]

lemma centred_energy (u : Fin n → ℝ) :
    ∑ i, centre n u i ^ 2 = ∑ i, u i ^ 2 - (∑ i, u i) ^ 2 / n := by
  have h := centre_projection u
  rw [tangent, Submodule.starProjection_orthogonal_val, Submodule.starProjection_singleton] at h
  change row (centre n u) = remove _ _ at h
  have eq := EuclideanSpace.real_norm_sq_eq (row (centre n u))
  change ‖row (centre n u)‖ ^ 2 = ∑ i, centre n u i ^ 2 at eq
  rw [← eq]
  rw [h, remove_sq, dot_row, EuclideanSpace.real_norm_sq_eq, EuclideanSpace.real_norm_sq_eq]
  simp

private lemma rate_two {S ε : ℝ} (hs : 0 ≤ S) (he : 0 ≤ ε) :
    rate 2 ε (Real.sqrt S) = (Real.sqrt (S + ε))⁻¹ := by
  rw [rate, Real.rpow_two, Real.sq_sqrt hs, Real.rpow_neg (add_nonneg hs he),
    Real.sqrt_eq_rpow, one_div]

lemma quadratic_entry (S ε g x : ℝ) (hs : 0 ≤ S) (he : 0 ≤ ε) :
    (x / Real.sqrt (S + ε) * g) ^ 2 = g ^ 2 * x ^ 2 / (S + ε) := by
  rw [mul_pow, div_pow, Real.sq_sqrt (add_nonneg hs he)]
  ring

/-- At d=2 the power-floor interpolation has a rational MS factor, including zero. -/
lemma quadratic_output (x y : Fin n → ℝ) (S c ε g : ℝ) (hs : 0 ≤ S) (he : 0 ≤ ε)
    (stat : (∑ i, x i ^ 2) / c = S)
    (op : ∀ i, y i = x i / Real.sqrt (S + ε) * g) :
    (∑ i, y i ^ 2) / c = g ^ 2 * (S / (S + ε)) ∧ (∑ i, y i ^ 2) / c ≤ g ^ 2 := by
  have eq : (∑ i, y i ^ 2) / c = g ^ 2 * (S / (S + ε)) := by
    have e : damp 2 ε (Real.sqrt S) ^ 2 = S / (S + ε) := by
      rw [damp_weight (by norm_num) he (Real.sqrt_nonneg _), ← Real.rpow_two,
        Real.rpow_inv_rpow (by
          unfold weight
          positivity) (by norm_num), weight,
        Real.rpow_two, Real.sq_sqrt hs]
    rw [← e, damp, mul_pow, Real.sq_sqrt hs, rate_two hs he]
    simp_rw [op, div_eq_mul_inv, mul_pow]
    rw [← Finset.sum_mul, ← Finset.sum_mul, ← stat]
    ring
  exact ⟨eq, eq.le.trans (mul_le_of_le_one_right (sq_nonneg _)
    (div_le_one_of_le₀ (by linarith) (add_nonneg hs he)))⟩

private lemma pairing {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [FiniteDimensional ℝ E] (u x v : E) (a ε : ℝ) (hp : 0 < a * ‖x‖ ^ 2 + ε) :
    let r (z : E) := (Real.sqrt (a * ‖z‖ ^ 2 + ε))⁻¹
    HasDerivAt (fun t : ℝ => ⟪u, r (x + t • v) • (x + t • v)⟫)
      ⟪r x • tilt 1 ((a / (a * ‖x‖ ^ 2 + ε)) • x) x u, v⟫ 0 := by
  intro r
  let w := (a / (a * ‖x‖ ^ 2 + ε)) • x
  have d : HasFDerivAt r ((-r x * 1) • innerSL ℝ w) x := by
    have dS := ((hasFDerivAt_id (𝕜 := ℝ) x).norm_sq.const_mul a).add_const ε
    simp only [id_eq] at dS
    have h := dS.rpow_const (p := -(2 : ℝ)⁻¹) (Or.inl hp.ne')
    have eq (z : E) (hz : 0 < a * ‖z‖ ^ 2 + ε) : r z = (a * ‖z‖ ^ 2 + ε) ^ (-(2 : ℝ)⁻¹) := by
      unfold r
      rw [Real.sqrt_eq_rpow, one_div, Real.rpow_neg hz.le]
    apply (h.congr_of_eventuallyEq (f₁ := r) (by
      filter_upwards [dS.continuousAt.eventually (lt_mem_nhds hp)] with z hz using eq z hz)).congr_fderiv
    ext z
    simp [w, eq x hp, Real.rpow_sub_one hp.ne']
    field_simp
  obtain ⟨hd, _, adj⟩ := product_rule (τ := 1) d
  have line : HasDerivAt (fun t : ℝ => x + t • v) v 0 := by
    simpa using ((hasDerivAt_id' (0 : ℝ)).smul_const v).const_add x
  have h := hd.hasFDerivAt
  have h' := (hasDerivAt_const (0 : ℝ) u).inner ℝ
    ((show HasFDerivAt _ _ ((fun t : ℝ => x + t • v) 0) by simpa using h).comp_hasDerivAt 0 line)
  rw [inner_zero_left, add_zero, ← ContinuousLinearMap.adjoint_inner_left, adj] at h'
  exact h'

lemma pairing_row (u x v : Fin n → ℝ) (a ε : ℝ) (hp : 0 < a * ∑ j, x j ^ 2 + ε) :
    HasDerivAt
      (fun t : ℝ => ∑ i, u i * ((x i + t * v i) / Real.sqrt (a * ∑ j, (x j + t * v j) ^ 2 + ε)))
      (∑ j, (u j / Real.sqrt (a * ∑ i, x i ^ 2 + ε)
        - x j * (a * ∑ i, u i * x i) / Real.sqrt (a * ∑ i, x i ^ 2 + ε) ^ 3) * v j) 0 := by
  have e : ‖row x‖ ^ 2 = ∑ i, x i ^ 2 := EuclideanSpace.real_norm_sq_eq _
  have h := pairing (row u) (row x) (row v) a ε (by rwa [e])
  dsimp only at h
  refine HasDerivAt.congr_deriv (h.congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => ?_)) ?_
  · simp only [PiLp.inner_apply, EuclideanSpace.real_norm_sq_eq,
      PiLp.add_apply, PiLp.smul_apply, Real.inner_apply, smul_eq_mul, row, Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring
  · rw [tilt, dot_row, e, PiLp.inner_apply]
    apply Finset.sum_congr rfl
    intro i _
    simp only [PiLp.smul_apply, PiLp.sub_apply, Real.inner_apply, smul_eq_mul, row]
    generalize hS : a * (∑ j, x j ^ 2) + ε = S at *
    have hr := Real.sqrt_pos.mpr hp
    rw [show (∑ i, x i * u i) = ∑ i, u i * x i by simp [mul_comm]]
    nth_rw 2 [← Real.sq_sqrt hp.le]
    field_simp

/-- The oblique transpose with its two collinear vectors combined. This form does not
divide by the row energy; it includes zero rows at positive floor. -/
lemma quadratic_backward (u x b : Fin n → ℝ) (S c ε : ℝ)
    (hn : 0 < (n : ℝ)) (hc : 0 < c) (he : 0 ≤ ε) (hp : 0 < S + ε)
    (stat : (∑ i, x i ^ 2) = c * S)
    (op : ∀ i, b i = u i / Real.sqrt (S + ε) - x i * (∑ j, u j * x j) / (c * Real.sqrt (S + ε) ^ 3)) :
    let R := S + ε
    let T := ∑ j, u j * x j
    meanSquare n b = meanSquare n u / R - T ^ 2 * (2 - S / R) / (n * c * R ^ 2) ∧
    meanSquare n b ≤ meanSquare n u / R ∧
    (meanSquare n b = meanSquare n u / R ↔ T = 0) ∧
    (∀ a, T ^ 2 = a * ((∑ j, u j ^ 2) * ∑ j, x j ^ 2) →
      meanSquare n b = (1 - a * (S / R) * (2 - S / R)) * (meanSquare n u / R)) ∧
    (∀ a, 0 ≤ a → T ^ 2 ≤ a * ((∑ j, u j ^ 2) * ∑ j, x j ^ 2) →
      (1 - a) * (meanSquare n u / R) ≤ meanSquare n b) ∧
    ((∑ j, u j ^ 2) - T ^ 2 / ∑ j, x j ^ 2) / (n * R) ≤ meanSquare n b := by
  intro R T
  have hr := Real.sqrt_pos.mpr hp
  have eq : row b = (Real.sqrt R)⁻¹ • tilt (c * R)⁻¹ (row x) (row x) (row u) := by
    rw [tilt, dot_row]
    ext i
    simp only [row, PiLp.smul_apply, PiLp.sub_apply, smul_eq_mul, op, R]
    nth_rw 4 [← Real.sq_sqrt hp.le]
    field_simp
  have sq : ∀ y : Fin n → ℝ, ‖row y‖ ^ 2 = ∑ i, y i ^ 2 := fun _ => EuclideanSpace.real_norm_sq_eq _
  have ms : meanSquare n b = ‖tilt (c * R)⁻¹ (row x) (row x) (row u)‖ ^ 2 / (n * R) := by
    rw [meanSquare_eq, ← sq, eq, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs,
      inv_pow, Real.sq_sqrt hp.le]
    unfold R
    simp only [div_eq_mul_inv, mul_inv_rev]
    ring
  have e : meanSquare n b = meanSquare n u / R - T ^ 2 * (2 - S / R) / (n * c * R ^ 2) := by
    rw [ms, tilt, norm_cut, dot_row, sq, sq, stat, meanSquare_eq]
    unfold T
    have hR : 0 < R := hp
    field_simp
    ring
  have ht : S / R ≤ 1 := div_le_one_of_le₀ (le_add_of_nonneg_right he) hp.le
  have hR : 0 < R := hp
  have hpos : 0 < 2 - S / R := by linarith
  have proj : ((∑ j, u j ^ 2) - T ^ 2 / ∑ j, x j ^ 2) / (n * R) ≤ meanSquare n b := by
    have h := pow_le_pow_left₀ (norm_nonneg _) (tilt_lower (row x) (row x) (row u) (c * R)⁻¹) 2
    rw [remove_sq, dot_row, sq, sq] at h
    rw [ms]
    exact div_le_div_of_nonneg_right h (by positivity)
  refine ⟨e, e.le.trans (sub_le_self _ (by positivity)), ?_, fun a ha => ?_, fun a ha h => ?_, proj⟩
  · rw [e, sub_eq_self]
    simp [div_eq_zero_iff, hpos.ne', hn.ne', hc.ne', hR.ne']
  · rw [e, ha, stat, meanSquare_eq]
    field_simp
  · apply le_trans _ proj
    rw [meanSquare_eq, div_div, ← mul_div_assoc]
    have hv : 0 ≤ ∑ j, x j ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    apply div_le_div_of_nonneg_right _ (by positivity)
    rcases hv.eq_or_lt with hz | hz
    · have hU := Finset.sum_nonneg (s := Finset.univ) fun j _ => sq_nonneg (u j)
      rw [← hz, div_zero]
      nlinarith
    · rw [← mul_assoc] at h
      linarith only [(div_le_iff₀ hz).mpr h]

end TensorEngine.Sphere
