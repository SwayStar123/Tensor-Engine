import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.DepthRay.Flip
import TensorEngine.Proofs.DyckConverse.Wick

open MeasureTheory ProbabilityTheory Finset
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.PosPoly

open Programs

variable {ι : Type} [Fintype ι] {d e m : ℕ} {f g : (ι → ℝ) → ℝ}
variable {X Y : Fin m → (ι → ℝ) → ℝ}

/-- Discard off-diagonal Wick crossings. -/
lemma variance_diagonal (h : ∀ i, PosPoly d (X i)) :
    ∑ i, Var[X i; stdG ι] ≤ Var[fun x => ∑ i, X i x; stdG ι] := by
  rw [variance_fun_sum fun i => (h i).memLp_two]
  refine sum_le_sum fun i _ => ?_
  rw [← covariance_self (h i).memLp_two.aemeasurable]
  exact single_le_sum (fun j _ => (h i).cov_nonneg (h j)) (mem_univ i)

/-- The two Wick crossings of a centred factor yield twice the squared mean of the product. -/
lemma two_crossings (hf : PosPoly d f) (hg : PosPoly e g) (h0 : (∫ x, f x ∂stdG ι) = 0) :
    2 * (∫ x, f x * g x ∂stdG ι)^2 ≤ Var[fun x => f x * g x; stdG ι] := by
  have h := hf.cov_products hg hf hg
  rw [covariance_eq_sub hf.memLp_two hf.memLp_two, covariance_eq_sub hf.memLp_two hg.memLp_two, h0, zero_mul,
    zero_mul, sub_zero, sub_zero, covariance_self (hf.mul hg).memLp_two.aemeasurable] at h
  have hc := pow_le_pow_left₀ (hf.mul hg).integral_nonneg (DepthRay.integral_mul_le_sqrt hf.memLp_two hg.memLp_two) 2
  rw [mul_pow, Real.sq_sqrt hf.sq.integral_nonneg, Real.sq_sqrt hg.sq.integral_nonneg] at hc
  simp only [Pi.mul_apply, mul_comm (g _) (f _), ← pow_two] at h
  linarith only [h,hc]

/-- Cut a scalar polynomial at a window of m centred coordinates, with arbitrary positive polynomial weights. -/
lemma variance_cut (hx : ∀ i, PosPoly d (X i)) (hy : ∀ i, PosPoly e (Y i))
    (h0 : ∀ i, (∫ x, X i x ∂stdG ι) = 0) :
    2 * (∫ x, ∑ i, X i x * Y i x ∂stdG ι)^2 / m ≤
      Var[fun x => ∑ i, X i x * Y i x; stdG ι] := by
  rw [integral_finsetSum _ fun i _ => ((hx i).mul (hy i)).integrable]
  refine le_trans ?_ (variance_diagonal fun i => (hx i).mul (hy i))
  refine le_trans ?_ (sum_le_sum (s := univ) fun i _ => (hx i).two_crossings (hy i) (h0 i))
  rw [← Finset.mul_sum, mul_div_assoc]
  apply mul_le_mul_of_nonneg_left _ (by norm_num)
  have hc := sq_sum_le_card_mul_sum_sq (s := univ)
    (f := fun i => ∫ x, X i x * Y i x ∂stdG ι)
  rw [card_univ, Fintype.card_fin] at hc
  rcases Nat.eq_zero_or_pos m with rfl | hm
  · simp
  rw [div_le_iff₀ (Nat.cast_pos.2 hm), mul_comm _ (m : ℝ)]
  exact hc

lemma avg_power (hm : 0 < m) (h : ∀ i, PosPoly d (X i)) {b : ℝ} (hb : 0 ≤ b)
    (hl : b ≤ (m : ℝ)⁻¹ * ∑ i, ∫ x, X i x ∂stdG ι) (p : ℕ) :
    b^p ≤ (m : ℝ)⁻¹ * ∑ i, ∫ x, X i x ^ p ∂stdG ι := by
  have hm' : 0 < (m : ℝ) := Nat.cast_pos.2 hm
  have hp (i) : (∫ x, X i x ∂stdG ι)^p ≤ ∫ x, X i x ^ p ∂stdG ι := by
    induction p with
    | zero => simp
    | succ p ih =>
      simp only [pow_succ]
      exact (mul_le_mul_of_nonneg_right ih (h i).integral_nonneg).trans
        (((h i).power p).product_le (h i))
  refine le_trans (pow_le_pow_left₀ hb hl p) ?_
  refine le_trans ?_ (mul_le_mul_of_nonneg_left (sum_le_sum (s := univ) fun i _ => hp i)
    (inv_nonneg.mpr hm'.le))
  cases p with
  | zero => simp [hm'.ne']
  | succ p =>
    have hc := pow_sum_le_card_mul_sum_pow (s := univ) (f := fun i => ∫ x, X i x ∂stdG ι)
      (fun i _ => (h i).integral_nonneg) p
    rw [card_univ, Fintype.card_fin] at hc
    rw [mul_pow, inv_pow, inv_mul_le_iff₀ (by positivity), pow_succ (m : ℝ), mul_assoc,
      mul_inv_cancel_left₀ hm'.ne']
    exact hc

/-- A power test retains the variance of one copy multiplied by the other copies' second moments. -/
lemma power_floor (hf : PosPoly d f) (p : ℕ) :
    Var[f; stdG ι] * (∫ x, (f x ^ 2)^p ∂stdG ι) ≤ Var[fun x => f x ^ (p+1); stdG ι] := by
  have h := hf.cov_products_one (hf.power p) hf (hf.power p)
  rw [covariance_self hf.memLp_two.aemeasurable, covariance_self (hf.mul (hf.power p)).memLp_two.aemeasurable] at h
  simpa only [← pow_two, ← pow_mul, mul_comm p 2, pow_succ' _ p] using h

lemma readout_floor (hm : 0 < m) (h : ∀ i, PosPoly d (X i)) {a b : ℝ} (ha : 0 ≤ a)
    (hv : ∀ i, a ≤ Var[X i; stdG ι]) (hb : 0 ≤ b)
    (hl : b ≤ (m : ℝ)⁻¹ * ∑ i, ∫ x, X i x ^ 2 ∂stdG ι) (p : ℕ) :
    a * b^p / m ≤ Var[fun x => (m : ℝ)⁻¹ * ∑ i, X i x ^ (p+1); stdG ι] := by
  have hm' : 0 < (m : ℝ) := Nat.cast_pos.2 hm
  rw [variance_const_mul]
  have hi (i) : a * (∫ x, (X i x ^ 2)^p ∂stdG ι) ≤ Var[fun x => X i x ^ (p+1); stdG ι] :=
    (mul_le_mul_of_nonneg_right (hv i) ((h i).sq.power p).integral_nonneg).trans ((h i).power_floor p)
  have hs := (sum_le_sum (s := univ) fun i _ => hi i).trans (variance_diagonal fun i => (h i).power (p+1))
  rw [← Finset.mul_sum] at hs
  refine le_trans ?_ (mul_le_mul_of_nonneg_left hs (sq_nonneg _))
  refine le_trans (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left
    (avg_power hm (fun i => (h i).sq) hb hl p) ha) hm'.le) ?_
  exact le_of_eq (by ring)

end TensorEngine.BorelFeedback.VarDim.PosPoly
