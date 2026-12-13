import Mathlib.Algebra.Order.Star.Real
import TensorEngine.Proofs.BorelFeedback.Envelope
import TensorEngine.Proofs.GaussMoments
import TensorEngine.Proofs.Limits.EmpiricalMean
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Programs.GSMeas
import TensorEngine.Proofs.Programs.Stability.Tail

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs

open Real

variable {n : ℕ}

/-- Remove the direction of the input of the opening instruction. -/
def perp (x w : Row n) := w - (ip x w / ip x x) • x

lemma perp_zero (x w : Row n) : ip (perp x w) x = 0 := by
  by_cases h : ip x x = 0
  · rw [eq_zero_of_ip_self x h, ip_zero_right]
  rw [perp, ip_sub_left, ip_smul_left, div_mul_cancel₀ _ h, ip_comm, sub_self]

lemma perp_swap (x u w : Row n) : ip (perp x u) w = ip u (perp x w) := by
  rw [ip_comm u, perp, perp, ip_sub_left, ip_sub_left, ip_smul_left, ip_smul_left, ip_comm u]
  ring

lemma perp_le (x w : Row n) : ip (perp x w) (perp x w) ≤ ip w w := by
  calc
    _ = ip w (perp x w) := by
      conv_lhs =>
        lhs
        rw [perp]
      rw [ip_sub_left, ip_smul_left, ip_comm x (perp x w), perp_zero, mul_zero, sub_zero]
    _ ≤ _ := by
      rw [ip_comm, perp, ip_sub_left, ip_smul_left]
      exact sub_le_self _ (by
        rw [div_mul_eq_mul_div]
        exact div_nonneg (mul_self_nonneg _) (ip_self_nonneg _))

private lemma angular (hn : 0 < n) (v : Row n) :
    let f := fun w => (√(n:ℝ) * ip v w)^2
    Integrable f (stdPi n) ∧ (∫ w, f w ∂stdPi n) = ip v v := by
  let c (i : Fin n) := v i / √(n:ℝ)
  let F (w : Row n) := ∑ i, w i * c i
  have hm : Measurable F := Finset.measurable_sum _ fun i _ => (measurable_pi_apply i).mul_const _
  have hn' : 0 < (n:ℝ) := by positivity
  have he (w : Row n) : √(n:ℝ) * ip v w = F w := by
    rw [ip_comm]
    simp only [F,c,← mul_div_assoc,← sum_div,ip]
    field_simp
    rw [sq_sqrt hn'.le, mul_comm]
  have hv : ∑ i, c i ^ 2 = ip v v := by
    simp only [c, div_pow, sq_sqrt hn'.le, ← sum_div, ip]
    simp [sq]
  have hmap : (stdPi n).map F = gaussianReal 0 (ip v v).toNNReal := hv ▸ Stab.map_sum_gaussian c
  have hi := (Limits.memLp_sq_gaussianReal (ip v v).toNNReal).integrable (by norm_num)
  have he' := integral_sq_gaussianReal_zero (ip v v).toNNReal
  rw [← hmap, integral_map hm.aemeasurable (by fun_prop), Real.coe_toNNReal _ (ip_self_nonneg _)] at he'
  rw [← hmap, integrable_map_measure (by fun_prop) hm.aemeasurable] at hi
  dsimp
  simp_rw [he]
  exact ⟨hi, he'⟩

/-- A common positive-probability event controls length and one past-dependent direction. -/
lemma innovation {r : ℝ} (hr : 1 < r) :
    ∃ c : ℝ≥0∞, 0 < c ∧ ∃ L : ℝ, 0 ≤ L ∧ ∀ n : ℕ, 0 < n → ∀ v : Row n, ip v v ≤ r →
      c ≤ stdPi n {w | ip w w ≤ r ∧ √(n:ℝ) * |ip v w| ≤ L} := by
  let a := (r-1)/(2*r)
  have h : 0 < r := by linarith
  have ha : 0 < a := div_pos (by linarith) (by linarith)
  refine ⟨ENNReal.ofReal a, ENNReal.ofReal_pos.mpr ha, √(r/a), sqrt_nonneg _, fun n hn v hv => ?_⟩
  let f (w : Row n) := ip w w + a*(√(n:ℝ) * ip v w)^2
  have hm : Measurable f :=
    (measurable_ip measurable_id measurable_id).add
      (((measurable_ip measurable_const measurable_id).const_mul _).pow_const _ |>.const_mul _)
  have hi : Integrable (fun w : Row n => ip w w) (stdPi n) ∧ (∫ w, ip w w ∂stdPi n) = 1 := by
    obtain ⟨h₁,h₂,_⟩ := Limits.pi_avg _ (Limits.memLp_sq_gaussianReal 1) hn
    rw [integral_sq_gaussianReal_zero, NNReal.coe_one] at h₂
    simp only [sq] at h₁ h₂
    exact ⟨h₁.integrable (by norm_num),h₂⟩
  obtain ⟨hj,he⟩ := angular hn v
  have hf : Integrable f (stdPi n) := hi.1.add (hj.const_mul _)
  have h₀ : 0 ≤ᵐ[stdPi n] f := ae_of_all _ fun w =>
    add_nonneg (ip_self_nonneg _) (mul_nonneg ha.le (sq_nonneg _))
  have hb := mul_meas_ge_le_integral_of_nonneg h₀ hf r
  have heq : (∫ w, f w ∂stdPi n) = 1 + a*ip v v := by
    unfold f
    rw [integral_add hi.1 (hj.const_mul a), hi.2, integral_const_mul, he]
  rw [heq] at hb
  have hg : a ≤ (stdPi n).real {w | r ≤ f w}ᶜ := by
    rw [measureReal_compl (measurableSet_le measurable_const hm), probReal_univ]
    apply le_of_mul_le_mul_left _ h
    have e : 2*r*a = r-1 := by
      unfold a
      field_simp
    linarith [mul_le_mul_of_nonneg_left hv ha.le]
  apply (ENNReal.ofReal_le_ofReal hg).trans
  rw [ofReal_measureReal]
  apply measure_mono
  intro w hw
  change ¬ r ≤ f w at hw
  have h' := lt_of_not_ge hw
  unfold f at h'
  refine ⟨by linarith [mul_nonneg ha.le (sq_nonneg (√(n:ℝ) * ip v w))], ?_⟩
  rw [← abs_of_nonneg (sqrt_nonneg (n:ℝ)), ← abs_mul, ← sqrt_sq_eq_abs]
  apply sqrt_le_sqrt
  rw [le_div_iff₀ ha]
  linarith [ip_self_nonneg w]

end TensorEngine.BorelFeedback.VarDim.Tower
