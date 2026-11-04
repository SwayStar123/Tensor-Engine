/- The composed Newton--Schulz quintic's scalar divided difference (`quintic_divided_difference`): the recurrence
   `D' = L D + M C`, `C' = L C + M D` equals the quotients of the iterates, their repeated-point derivative form and the
   zero case. The key step is the polynomial identity `L (t v - s u) + M (s v - t u) = t p(v) - s p(u)`. -/
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul

namespace TensorEngine
namespace StepConstants

/-- The iterates of an odd quintic are differentiable, with the chain-rule derivative. -/
theorem quintic_iterate_deriv (a b c : ℝ) (p : ℝ → ℝ) (hp : ∀ x, p x = a * x + b * x ^ 3 + c * x ^ 5) (k : ℕ)
    (x : ℝ) : DifferentiableAt ℝ (p^[k]) x ∧
      deriv (p^[k + 1]) x = (a + 3 * b * (p^[k] x) ^ 2 + 5 * c * (p^[k] x) ^ 4) * deriv (p^[k]) x := by
  have hpf : p = fun x => a * x + b * x ^ 3 + c * x ^ 5 := funext hp
  have hd : ∀ y, HasDerivAt p (a + 3 * b * y ^ 2 + 5 * c * y ^ 4) y := by
    intro y
    rw [hpf]
    have h := (((hasDerivAt_id' y).const_mul a).add ((hasDerivAt_pow 3 y).const_mul b)).add
      ((hasDerivAt_pow 5 y).const_mul c)
    refine h.congr_deriv ?_
    push_cast
    ring
  have hdiff : ∀ n, DifferentiableAt ℝ (p^[n]) x := by
    intro n
    induction n generalizing x with
    | zero => exact differentiableAt_id
    | succ n ih =>
      rw [Function.iterate_succ']
      exact (hd _).differentiableAt.comp x (ih x)
  refine ⟨hdiff k, ?_⟩
  rw [Function.iterate_succ']
  have := ((hd (p^[k] x)).comp x (hdiff k).hasDerivAt)
  exact this.deriv

/-- The recurrence's polynomial form: `(t^2 - s^2) D_k = t P(t) - s P(s)` and `(t^2 - s^2) C_k = s P(t) - t P(s)`. -/
theorem quintic_recurrence_poly (a b c : ℝ) (p : ℝ → ℝ) (hp : ∀ x, p x = a * x + b * x ^ 3 + c * x ^ 5)
    (D C : ℕ → ℝ → ℝ → ℝ) (h0 : ∀ s t, D 0 s t = 1 ∧ C 0 s t = 0)
    (hs : ∀ k s t,
      D (k + 1) s t = (a + b * (p^[k] s ^ 2 + p^[k] t ^ 2) + c * (p^[k] s ^ 4 + p^[k] s ^ 2 * p^[k] t ^ 2 + p^[k] t ^ 4))
          * D k s t + (p^[k] s * p^[k] t * (b + c * (p^[k] s ^ 2 + p^[k] t ^ 2))) * C k s t ∧
      C (k + 1) s t = (a + b * (p^[k] s ^ 2 + p^[k] t ^ 2) + c * (p^[k] s ^ 4 + p^[k] s ^ 2 * p^[k] t ^ 2 + p^[k] t ^ 4))
          * C k s t + (p^[k] s * p^[k] t * (b + c * (p^[k] s ^ 2 + p^[k] t ^ 2))) * D k s t)
    (k : ℕ) (s t : ℝ) :
    (t ^ 2 - s ^ 2) * D k s t = t * p^[k] t - s * p^[k] s ∧
      (t ^ 2 - s ^ 2) * C k s t = s * p^[k] t - t * p^[k] s := by
  induction k with
  | zero =>
    simp only [(h0 s t).1, (h0 s t).2, Function.iterate_zero, id]
    constructor <;> ring
  | succ k ih =>
    obtain ⟨h1, h2⟩ := hs k s t
    obtain ⟨i1, i2⟩ := ih
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', hp, hp]
    constructor
    · rw [h1]
      linear_combination (a + b * (p^[k] s ^ 2 + p^[k] t ^ 2) + c * (p^[k] s ^ 4 + p^[k] s ^ 2 * p^[k] t ^ 2 + p^[k] t ^ 4)) * i1
        + (p^[k] s * p^[k] t * (b + c * (p^[k] s ^ 2 + p^[k] t ^ 2))) * i2
    · rw [h2]
      linear_combination (a + b * (p^[k] s ^ 2 + p^[k] t ^ 2) + c * (p^[k] s ^ 4 + p^[k] s ^ 2 * p^[k] t ^ 2 + p^[k] t ^ 4)) * i2
        + (p^[k] s * p^[k] t * (b + c * (p^[k] s ^ 2 + p^[k] t ^ 2))) * i1

/-- The claim `quintic_divided_difference`: the recurrence is the quotient of the iterates, its repeated-point derivative
    form, and the zero case. -/
theorem quintic_divided_difference (a b c : ℝ) (p : ℝ → ℝ) (hp : ∀ x, p x = a * x + b * x ^ 3 + c * x ^ 5)
    (D C : ℕ → ℝ → ℝ → ℝ) (h0 : ∀ s t, D 0 s t = 1 ∧ C 0 s t = 0)
    (hs : ∀ k s t,
      D (k + 1) s t = (a + b * (p^[k] s ^ 2 + p^[k] t ^ 2) + c * (p^[k] s ^ 4 + p^[k] s ^ 2 * p^[k] t ^ 2 + p^[k] t ^ 4))
          * D k s t + (p^[k] s * p^[k] t * (b + c * (p^[k] s ^ 2 + p^[k] t ^ 2))) * C k s t ∧
      C (k + 1) s t = (a + b * (p^[k] s ^ 2 + p^[k] t ^ 2) + c * (p^[k] s ^ 4 + p^[k] s ^ 2 * p^[k] t ^ 2 + p^[k] t ^ 4))
          * C k s t + (p^[k] s * p^[k] t * (b + c * (p^[k] s ^ 2 + p^[k] t ^ 2))) * D k s t)
    (k : ℕ) :
    (∀ s t, s ≠ t → s ≠ -t →
      D k s t = (t * p^[k] t - s * p^[k] s) / (t ^ 2 - s ^ 2) ∧
      C k s t = (s * p^[k] t - t * p^[k] s) / (t ^ 2 - s ^ 2)) ∧
    (∀ s, s ≠ 0 → D k s s = (p^[k] s + s * deriv (p^[k]) s) / (2 * s) ∧
      C k s s = (s * deriv (p^[k]) s - p^[k] s) / (2 * s)) ∧
    (D k 0 0 = a ^ k ∧ C k 0 0 = 0 ∧ deriv (p^[k]) 0 = a ^ k) := by
  have hp0 : p 0 = 0 := by rw [hp]; ring
  have hfix : ∀ n, p^[n] 0 = 0 := fun n => Function.iterate_fixed hp0 n
  refine ⟨?_, ?_, ?_⟩
  · intro s t hst hneg
    have hden : t ^ 2 - s ^ 2 ≠ 0 := by
      rw [sq_sub_sq]
      exact mul_ne_zero (fun h => hneg (by linarith)) (sub_ne_zero.mpr (Ne.symm hst))
    obtain ⟨e1, e2⟩ := quintic_recurrence_poly a b c p hp D C h0 hs k s t
    exact ⟨by field_simp; linarith, by field_simp; linarith⟩
  · intro s hs0
    induction k generalizing s with
    | zero =>
      simp only [(h0 s s).1, (h0 s s).2, Function.iterate_zero, deriv_id, id_eq]
      constructor <;> field_simp <;> ring
    | succ k ih =>
      obtain ⟨ih1, ih2⟩ := ih s hs0
      obtain ⟨h1, h2⟩ := hs k s s
      obtain ⟨_, hder⟩ := quintic_iterate_deriv a b c p hp k s
      rw [Function.iterate_succ_apply', hder, hp, h1, h2, ih1, ih2]
      constructor <;> field_simp <;> ring
  · induction k with
    | zero => simp [(h0 0 0).1, (h0 0 0).2]
    | succ k ih =>
      obtain ⟨ih1, ih2, ih3⟩ := ih
      obtain ⟨h1, h2⟩ := hs k 0 0
      obtain ⟨_, hder⟩ := quintic_iterate_deriv a b c p hp k 0
      rw [hfix] at h1 h2
      refine ⟨?_, ?_, ?_⟩
      · rw [h1, ih1, ih2]
        ring
      · rw [h2, ih1, ih2]
        ring
      · rw [hder, hfix, ih3]
        ring

end StepConstants
end TensorEngine
