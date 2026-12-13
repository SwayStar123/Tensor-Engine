/- Apply the CLT floor with effective minimum width m·v², and sum over a countable menu. -/
import TensorEngine.Proofs.DyckTracking.Fluctuation
import TensorEngine.Proofs.DyckTracking.Grid

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open Programs Programs.Measurable Matrix

local notation "γ" => gaussianReal 0 1

variable {N n m : ℕ} {P : Matrix (Fin n) (Fin n) ℝ}
  {I : Type} [Countable I] {v : I → ℕ} {ε M : ℝ}

def tariffCost (v : I → ℕ) (s : ℕ) (ε M : ℝ) :=
  ENNReal.ofReal (boundedCost 0 (2*(s+3)) / ε^(4*(s+3)) + tailCost 0 * M / ε^2) *
    ∑' j, ((v j : ℝ≥0∞)⁻¹)^6

omit [Countable I] in
lemma tariff_finite (hv : Tariff I v) (s) (ε M) : tariffCost v s ε M ≠ ⊤ :=
  ENNReal.mul_ne_top ENNReal.ofReal_ne_top hv.finite

private lemma tariff_split {a : ℝ} (s z : ℕ) (hm : 0 < m) (hz : 0 < z) :
    ENNReal.ofReal (a / ((m : ℝ) * z^2)^(s+3)) ≤
      ENNReal.ofReal a * ((z : ℝ≥0∞)⁻¹)^6 / (m : ℝ≥0∞)^s := by
  rw [ENNReal.ofReal_div_of_pos (by positivity), ENNReal.ofReal_pow (by positivity),
    ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_pow (by positivity), ENNReal.ofReal_natCast,
    ENNReal.ofReal_natCast, ← ENNReal.inv_pow, div_eq_mul_inv, div_eq_mul_inv,
    mul_assoc, ← ENNReal.mul_inv (by simp) (by simp), ← div_eq_mul_inv, ← div_eq_mul_inv]
  refine ENNReal.div_le_div_left ?_ _
  rw [mul_pow,← pow_mul,mul_comm]
  exact mul_le_mul' (pow_le_pow_right₀ (by exact_mod_cast hm : 1 ≤ (m : ℝ≥0∞)) (by omega))
    (pow_le_pow_right₀ (by exact_mod_cast hz) (by omega))

theorem menu_bound (hv : Tariff I v) (s : ℕ) (he : 0 < ε) (hm : 0 < m) (hn : 0 < n) (hN : n ≤ N)
    (hs : Pᵀ = P) (hP : P * P = P) (hd : ∀ i, P i i ≤ 1/2)
    (g : I → Fin n → ℝ → ℝ) (hg : ∀ j i, Measurable (g j i))
    (hi : ∀ j i, MemLp (g j i) (4*(s+3)+4 : ℕ) γ)
    (hM : ∀ j, ∑ i, ∫ y, |g j i y|^(4*(s+3)+4) ∂γ ≤ n*M) :
    stdPi N {e | ∃ j, ε * (v j : ℝ) * √((m : ℝ)/n) ≤
      |deviation P (g j) (fun i => e (Fin.castLE hN i))|} ≤ tariffCost v s ε M / (m : ℝ≥0∞)^s := by
  rw [Set.ofPred_exists]
  refine (measure_iUnion_le _).trans ?_
  unfold tariffCost
  rw [← ENNReal.tsum_mul_left, div_eq_mul_inv _ ((m : ℝ≥0∞)^s), ← ENNReal.tsum_mul_right]
  refine ENNReal.tsum_le_tsum fun j => ?_
  have h := projected_floor hs hP hd hn (Nat.mul_pos hm (pow_pos (hv.pos j) 2))
    (p := 0) (G := fun i y _ _ => g j i y) (D := fun i y => |g j i y|)
    (fun i => ⟨fun _ => (hg j i).comp measurable_fst,fun _ => trivial,fun _ _ _ _ => le_rfl⟩)
    (fun i => (hg j i).abs) (s+3) (fun i => (hi j i).abs) (hM j) he
  have : Nonempty {x : Param 0 // inside x} := ⟨0,inside_zero⟩
  have eq : ε * √(((m * v j ^ 2 : ℕ) : ℝ) / n) = ε * (v j : ℝ) * √((m : ℝ)/n) := by
    push_cast
    rw [mul_comm (m : ℝ), mul_div_assoc, sqrt_mul (by positivity), sqrt_sq (by positivity), mul_assoc]
  rw [eq] at h
  simp only [fieldAvg,ciSup_const,Nat.cast_mul,Nat.cast_pow] at h
  have H := h.trans (tariff_split _ _ hm (hv.pos j))
  have hm' : Measurable (deviation P (g j)) :=
    measurable_const.mul ((fluct_measurable (hg j)).comp (measurable_innovation P))
  rw [← stdPi_map_castLE N n hN, Measure.map_apply
    (measurable_pi_iff.mpr fun _ => measurable_pi_apply _) (measurableSet_le measurable_const hm'.abs)] at H
  exact H

end TensorEngine.DyckTracking
