/- Bounds along a ray with real exponents (`UB q v`: q(N) ≤ C N^v for N ≥ 1, C ≥ 0), their algebra, the exponents
   of the concrete monomials of `Rules/PreNormStack.lean`, and the passage from bounds that hold on an event to
   bounds of truncated expectations (no integrability needed for an upper bound). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.Net
import TensorEngine.Rules.PreNormStack

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

/-- q(N) ≤ C N^v for all N ≥ 1, with C ≥ 0. -/
def UB (q : ℝ → ℝ) (v : ℝ) : Prop := ∃ C, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → q N ≤ C * N ^ v

namespace UB

theorem of_le {q q' : ℝ → ℝ} {v : ℝ} (h : UB q' v) (hle : ∀ N : ℝ, 1 ≤ N → q N ≤ q' N) : UB q v := by
  obtain ⟨C, hC, h⟩ := h
  exact ⟨C, hC, fun N hN => (hle N hN).trans (h N hN)⟩

theorem mono {q : ℝ → ℝ} {v w : ℝ} (h : UB q v) (hvw : v ≤ w) : UB q w := by
  obtain ⟨C, hC, h⟩ := h
  exact ⟨C, hC, fun N hN => (h N hN).trans (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hN hvw) hC)⟩

theorem const (c : ℝ) {v : ℝ} (hv : 0 ≤ v) : UB (fun _ => c) v :=
  ⟨|c|, abs_nonneg _, fun N hN => (le_abs_self c).trans (le_mul_of_one_le_right (abs_nonneg _) (Real.one_le_rpow hN hv))⟩

theorem add {q1 q2 : ℝ → ℝ} {v : ℝ} (h1 : UB q1 v) (h2 : UB q2 v) : UB (fun N => q1 N + q2 N) v := by
  obtain ⟨C1, hC1, h1⟩ := h1
  obtain ⟨C2, hC2, h2⟩ := h2
  exact ⟨C1 + C2, by positivity, fun N hN => by have := h1 N hN; have := h2 N hN; nlinarith⟩

theorem mul {q1 q2 : ℝ → ℝ} {v1 v2 : ℝ} (h1 : UB q1 v1) (h2 : UB q2 v2) (n1 : ∀ N : ℝ, 1 ≤ N → 0 ≤ q1 N)
    (n2 : ∀ N : ℝ, 1 ≤ N → 0 ≤ q2 N) : UB (fun N => q1 N * q2 N) (v1 + v2) := by
  obtain ⟨C1, hC1, h1⟩ := h1
  obtain ⟨C2, hC2, h2⟩ := h2
  refine ⟨C1 * C2, by positivity, fun N hN => ?_⟩
  have hN0 : (0 : ℝ) < N := by linarith
  rw [Real.rpow_add hN0]
  have a := h1 N hN
  have b := h2 N hN
  calc q1 N * q2 N ≤ (C1 * N ^ v1) * (C2 * N ^ v2) :=
        mul_le_mul a b (n2 N hN) (by have := Real.rpow_pos_of_pos hN0 v1; positivity)
    _ = _ := by ring

theorem const_mul {q : ℝ → ℝ} {v : ℝ} (c : ℝ) (hc : 0 ≤ c) (h : UB q v) : UB (fun N => c * q N) v := by
  obtain ⟨C, hC, h⟩ := h
  exact ⟨c * C, by positivity, fun N hN => by have := mul_le_mul_of_nonneg_left (h N hN) hc; linarith⟩

theorem pow_two {q : ℝ → ℝ} {v : ℝ} (h : UB q v) (n : ∀ N : ℝ, 1 ≤ N → 0 ≤ q N) : UB (fun N => q N ^ 2) (2 * v) := by
  have := mul h h n n
  simpa [sq, two_mul] using this

theorem bound0 {q : ℝ → ℝ} (h : UB q 0) : ∃ C, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → q N ≤ C := by
  obtain ⟨C, hC, h⟩ := h
  exact ⟨C, hC, fun N hN => by simpa using h N hN⟩

/-- A nonnegative function whose square is O(1) is at most a constant. -/
theorem bound0_sq {q : ℝ → ℝ} (h : UB (fun N => q N ^ 2) 0) : ∃ C, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → q N ≤ C := by
  obtain ⟨C, hC, h⟩ := bound0 h
  exact ⟨Real.sqrt C, Real.sqrt_nonneg _, fun N hN => (le_abs_self _).trans (Real.abs_le_sqrt (h N hN))⟩

end UB

variable {A : Finset String} {r : String → ℝ}

theorem ub_of_upper {q : ℝ → ℝ} {e : Exp} (h : Upper A r q e) : UB q (2 * val A r e) := by
  obtain ⟨C, h⟩ := h
  refine ⟨max C 0, le_max_right _ _, fun N hN => (h N hN).trans ?_⟩
  exact mul_le_mul_of_nonneg_right (le_max_left _ _) (Real.rpow_nonneg (by linarith) _)

theorem upper_of_ub {q : ℝ → ℝ} {e : Exp} {v : ℝ} (h : UB q v) (hv : v = 2 * val A r e) : Upper A r q e := by
  obtain ⟨C, -, h⟩ := h
  exact ⟨C, fun N hN => by rw [← hv]; exact h N hN⟩

/-- A size of exponent e is UB with exponent val e, its square with 2 val e, its inverse with -val e. -/
theorem ub_size {n : ℝ → ℕ} {e : Exp} (h : SizeTheta A r n e) : UB (fun N => (n N : ℝ)) (val A r e) := by
  obtain ⟨c1, c2, hc1, hc2, h⟩ := h
  exact ⟨c2, hc2.le, fun N hN => (h N hN).2⟩

theorem ub_size_inv {n : ℝ → ℕ} {e : Exp} (h : SizeTheta A r n e) : UB (fun N => 1 / (n N : ℝ)) (- val A r e) := by
  obtain ⟨c1, c2, hc1, hc2, h⟩ := h
  refine ⟨1 / c1, by positivity, fun N hN => ?_⟩
  have hN0 : (0 : ℝ) < N := by linarith
  have hp := Real.rpow_pos_of_pos hN0 (val A r e)
  have h1 := (h N hN).1
  calc 1 / (n N : ℝ) ≤ 1 / (c1 * N ^ val A r e) := one_div_le_one_div_of_le (by positivity) h1
    _ = 1 / c1 * N ^ (- val A r e) := by rw [Real.rpow_neg hN0.le]; field_simp

theorem size_nonneg (n : ℝ → ℕ) : ∀ N : ℝ, 1 ≤ N → (0 : ℝ) ≤ n N := fun _ _ => Nat.cast_nonneg _

/-! ### exponents of the concrete monomials -/

theorem val_single (a : String) (q : Rat) : val A r [(a, q)] = q * val A r [(a, 1)] := by
  unfold Exp.val
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [get_cons, get_cons]
  by_cases h : a = x <;> simp [h, get_nil]

theorem val_pair (a b : String) (hab : a ≠ b) (p q : Rat) :
    val A r [(a, p), (b, q)] = p * val A r [(a, 1)] + q * val A r [(b, 1)] := by
  unfold Exp.val
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun x _ => ?_
  simp only [get_cons, get_nil]
  by_cases ha : a = x <;> by_cases hb : b = x
  · exact absurd (ha.trans hb.symm) hab
  all_goals simp [ha, hb]

theorem val_width (q : Rat) : val A r (PreNorm.width q) = q * val A r (PreNorm.width 1) := val_single _ _
theorem val_depth (q : Rat) : val A r (PreNorm.depth q) = q * val A r (PreNorm.depth 1) := val_single _ _

theorem val_nonneg_single (hr : ∀ a, 0 ≤ r a) (a : String) : 0 ≤ val A r [(a, 1)] := by
  unfold Exp.val
  refine Finset.sum_nonneg fun x _ => ?_
  rw [get_cons]
  by_cases h : a = x <;> simp [h, get_nil, hr x]

/-! ### truncated expectations from bounds on the event -/

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- A quantity bounded by B on E has E[1_E q] ≤ B (B ≥ 0); no integrability needed. -/
theorem integral_indicator_le {α : Type} [MeasureSpace α] [IsProbabilityMeasure (volume : Measure α)] (E : Set α)
    (f : α → ℝ) (B : ℝ) (hB : 0 ≤ B) (h0 : ∀ ω, 0 ≤ f ω) (h : ∀ ω ∈ E, f ω ≤ B) : ∫ ω, E.indicator f ω ≤ B := by
  have hb : ∀ᵐ ω ∂(volume : Measure α), ‖E.indicator f ω‖ ≤ B := ae_of_all _ fun ω => by
    by_cases hω : ω ∈ E
    · rw [Set.indicator_of_mem hω, Real.norm_eq_abs, abs_of_nonneg (h0 ω)]; exact h ω hω
    · rw [Set.indicator_of_notMem hω]; simpa using hB
  have := norm_integral_le_of_norm_le_const hb
  rw [probReal_univ, mul_one] at this
  exact (le_abs_self _).trans ((Real.norm_eq_abs _).symm ▸ this)

theorem EQT_le {n : ℝ → ℕ} (E : ∀ N, Set (Ω N)) (X : ∀ N, Ω N → Fin (n N) → ℝ) (N B : ℝ) (hB : 0 ≤ B)
    (h : ∀ ω ∈ E N, ms (n N) (X N ω) ≤ B) : EQT E X N ≤ B :=
  integral_indicator_le (E N) _ B hB (fun ω => ms_nonneg _ _) h

theorem avgT_le {n : ℝ → ℕ} (E : ∀ N, Set (Ω N)) (Lb : ℝ → ℕ) (X : ∀ N, Ω N → ℕ → Fin (n N) → ℝ) (N B : ℝ)
    (hB : 0 ≤ B) (hL : 0 < Lb N) (h : ∀ l < Lb N, ∀ ω ∈ E N, ms (n N) (X N ω l) ≤ B) : avgT E Lb X N ≤ B := by
  unfold avgT
  have hLr : (0 : ℝ) < Lb N := by exact_mod_cast hL
  rw [div_le_iff₀ hLr]
  calc ∑ l ∈ range (Lb N), ∫ ω, (E N).indicator (fun ω => ms (n N) (X N ω l)) ω
      ≤ ∑ _l ∈ range (Lb N), B := Finset.sum_le_sum fun l hl =>
        integral_indicator_le (E N) _ B hB (fun ω => ms_nonneg _ _) (h l (Finset.mem_range.1 hl))
    _ = B * Lb N := by simp [mul_comm]

theorem EQT_zero {n : ℝ → ℕ} (E : ∀ N, Set (Ω N)) (X : ∀ N, Ω N → Fin (n N) → ℝ) (hX : ∀ N ω, X N ω = fun _ => 0)
    (N : ℝ) : EQT E X N = 0 := by
  unfold EQT; simp [hX, ms_zero']

theorem avgT_zero {n : ℝ → ℕ} (E : ∀ N, Set (Ω N)) (Lb : ℝ → ℕ) (X : ∀ N, Ω N → ℕ → Fin (n N) → ℝ)
    (hX : ∀ N ω l, l < Lb N → X N ω l = fun _ => 0) (N : ℝ) : avgT E Lb X N = 0 := by
  unfold avgT
  rw [Finset.sum_eq_zero fun l hl => by simp [hX N _ l (Finset.mem_range.1 hl), ms_zero']]
  simp

theorem EQT_nonneg {n : ℝ → ℕ} (E : ∀ N, Set (Ω N)) (X : ∀ N, Ω N → Fin (n N) → ℝ) (N : ℝ) : 0 ≤ EQT E X N :=
  integral_nonneg fun ω => Set.indicator_nonneg (fun ω _ => ms_nonneg _ _) ω

end TensorEngine.Rules.TrainedDeep
