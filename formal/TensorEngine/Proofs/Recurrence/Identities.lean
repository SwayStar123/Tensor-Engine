/- The delta-rule identities the executed-scan proofs of this area (`Recurrence/`) apply: contraction, shared
   projection, self read. Low module so the area root `Proofs/Recurrence.lean` can import all of `Recurrence/`. -/
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.Field.GeomSum
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Recurrence
import TensorEngine.Proofs.Recurrence.WriteErasure

open MeasureTheory ProbabilityTheory

namespace TensorEngine

namespace RecurrenceProofs

/-- ‖y - c k (k · y)‖² = ‖y‖² - c (2 - c ‖k‖²) (k · y)² for the decayed column y = α ⊙ x. -/
lemma erase_sq_sum {n : ℕ} (c : ℝ) (α k x : Fin n → ℝ) :
    ∑ i, (α i * x i - c * k i * ∑ l, k l * (α l * x l)) ^ 2
      = ∑ i, (α i * x i) ^ 2 - c * (2 - c * ∑ i, k i ^ 2) * (∑ l, k l * (α l * x l)) ^ 2 := by
  generalize hd : ∑ l, k l * (α l * x l) = d
  have h : ∑ i, (α i * x i - c * k i * d) ^ 2
      = ∑ i, (α i * x i) ^ 2 - 2 * c * d * (∑ i, k i * (α i * x i)) + c ^ 2 * d ^ 2 * ∑ i, k i ^ 2 := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [h, hd]
  ring

/-- A decay bounded by amax in absolute value shrinks the squared norm by at most amax². -/
lemma decay_sq_sum_le {n : ℕ} (amax : ℝ) (α x : Fin n → ℝ) (h : ∀ i, |α i| ≤ amax) :
    ∑ i, (α i * x i) ^ 2 ≤ amax ^ 2 * ∑ i, x i ^ 2 := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  have ha : α i ^ 2 ≤ amax ^ 2 := by
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (h i) 2
  rw [mul_pow]
  exact mul_le_mul_of_nonneg_right ha (sq_nonneg _)

end RecurrenceProofs

open RecurrenceProofs

/-! ### delta_rule_contraction -/

theorem delta_rule_contraction_identity_holds : delta_rule_contraction_identity := by
  intro n e β amax α k x
  have hid := erase_sq_sum (e * β) α k x
  refine ⟨hid, decay_sq_sum_le amax α x, fun ha hc hc2 => ?_, fun ha hc hc2 => ?_⟩
  · have hnn : 0 ≤ e * β * (2 - e * β * ∑ i, k i ^ 2) * (∑ l, k l * (α l * x l)) ^ 2 :=
      mul_nonneg (mul_nonneg hc (by linarith)) (sq_nonneg _)
    rw [hid]
    linarith [decay_sq_sum_le amax α x ha]
  · -- the transpose: decay after the erasure; the erasure alone (α = 1) does not increase the norm
    have h1 := erase_sq_sum (e * β) (fun _ => (1 : ℝ)) k x
    simp only [one_mul] at h1
    have hnn : 0 ≤ e * β * (2 - e * β * ∑ i, k i ^ 2) * (∑ l, k l * x l) ^ 2 :=
      mul_nonneg (mul_nonneg hc (by linarith)) (sq_nonneg _)
    have hle : ∑ i, (x i - e * β * k i * ∑ l, k l * x l) ^ 2 ≤ ∑ i, x i ^ 2 := by
      rw [h1]; linarith
    have ham : 0 ≤ amax ^ 2 := sq_nonneg _
    calc ∑ i, (α i * (x i - e * β * k i * ∑ l, k l * x l)) ^ 2
        ≤ amax ^ 2 * ∑ i, (x i - e * β * k i * ∑ l, k l * x l) ^ 2 := decay_sq_sum_le amax α _ ha
      _ ≤ amax ^ 2 * ∑ i, x i ^ 2 := mul_le_mul_of_nonneg_left hle ham

/-! ### delta_rule_shared_projection -/

theorem delta_rule_shared_projection_identity_holds : delta_rule_shared_projection_identity := by
  constructor
  · intro Ω _ _ T w k v Ck Cv hint hmom
    calc ∫ ω, (∑ s, w s * k s ω * v s ω) ^ 2
        = ∫ ω, ∑ s, ∑ r, (w s * w r) * (k s ω * k r ω * (v s ω * v r ω)) := by
          congr 1
          ext ω
          rw [sq, Finset.sum_mul_sum]
          exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun r _ => by ring
      _ = ∑ s, ∑ r, (w s * w r) * ∫ ω, k s ω * k r ω * (v s ω * v r ω) := by
          rw [integral_finsetSum _ fun s _ => integrable_finsetSum _ fun r _ => (hint s r).const_mul _]
          refine Finset.sum_congr rfl fun s _ => ?_
          rw [integral_finsetSum _ fun r _ => (hint s r).const_mul _]
          exact Finset.sum_congr rfl fun r _ => integral_const_mul _ _
      _ = ∑ s, ∑ r, w s * w r * (Ck s r * Cv s r) := by simp only [hmom]
  · intro T r w y C hw hy hC
    have hCss : ∀ s, C s s = 1 := fun s => by
      rw [hC, ← hy s]
      exact Finset.sum_congr rfl fun i _ => by ring
    have hf : ∀ s t, 0 ≤ w s * w t * C s t ^ 2 := fun s t =>
      mul_nonneg (mul_nonneg (hw s) (hw t)) (sq_nonneg _)
    have hCle : ∀ s t, C s t ^ 2 ≤ 1 := fun s t => by
      have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (y s) (y t)
      rw [hy s, hy t, one_mul, ← hC] at h
      exact h
    refine ⟨?_, ?_, ?_⟩
    · calc ∑ s, w s ^ 2 = ∑ s, w s * w s * C s s ^ 2 :=
            Finset.sum_congr rfl fun s _ => by rw [hCss]; ring
        _ ≤ ∑ s, ∑ t, w s * w t * C s t ^ 2 := Finset.sum_le_sum fun s _ =>
            Finset.single_le_sum (f := fun t => w s * w t * C s t ^ 2) (fun t _ => hf s t) (Finset.mem_univ s)
    · calc ∑ s, ∑ t, w s * w t * C s t ^ 2 ≤ ∑ s, ∑ t, w s * w t :=
            Finset.sum_le_sum fun s _ => Finset.sum_le_sum fun t _ => by
              have h1 := hCle s t
              have h2 := mul_nonneg (hw s) (hw t)
              nlinarith
        _ = (∑ s, w s) ^ 2 := by rw [sq, Finset.sum_mul_sum]
    · -- w^T (C o C) w = ||B||_F^2 for B = sum_s w_s y_s y_s^T, at least its diagonal's, at least (tr B)^2 / r
      have hM : ∑ s, ∑ t, w s * w t * C s t ^ 2
          = ∑ i, ∑ j, (∑ s, w s * y s i * y s j) ^ 2 := by
        have lhs : ∀ s t, w s * w t * C s t ^ 2
            = ∑ i, ∑ j, (w s * y s i * y s j) * (w t * y t i * y t j) := fun s t => by
          rw [hC, sq, Finset.sum_mul_sum, Finset.mul_sum]
          exact Finset.sum_congr rfl fun i _ => by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
        have rhs : ∀ i j, (∑ s, w s * y s i * y s j) ^ 2
            = ∑ s, ∑ t, (w s * y s i * y s j) * (w t * y t i * y t j) := fun i j => by
          rw [sq, Finset.sum_mul_sum]
        simp only [lhs, rhs]
        calc ∑ s, ∑ t, ∑ i, ∑ j, (w s * y s i * y s j) * (w t * y t i * y t j)
            = ∑ s, ∑ i, ∑ t, ∑ j, (w s * y s i * y s j) * (w t * y t i * y t j) :=
              Finset.sum_congr rfl fun s _ => Finset.sum_comm
          _ = ∑ i, ∑ s, ∑ t, ∑ j, (w s * y s i * y s j) * (w t * y t i * y t j) := Finset.sum_comm
          _ = ∑ i, ∑ s, ∑ j, ∑ t, (w s * y s i * y s j) * (w t * y t i * y t j) :=
              Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun s _ => Finset.sum_comm
          _ = ∑ i, ∑ j, ∑ s, ∑ t, (w s * y s i * y s j) * (w t * y t i * y t j) :=
              Finset.sum_congr rfl fun i _ => Finset.sum_comm
      have hdiag : ∑ i, (∑ s, w s * y s i * y s i) ^ 2 ≤ ∑ i, ∑ j, (∑ s, w s * y s i * y s j) ^ 2 :=
        Finset.sum_le_sum fun i _ =>
          Finset.single_le_sum (f := fun j => (∑ s, w s * y s i * y s j) ^ 2) (fun j _ => sq_nonneg _)
            (Finset.mem_univ i)
      have htr : ∑ i, ∑ s, w s * y s i * y s i = ∑ s, w s := by
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun s _ => by
          calc ∑ i, w s * y s i * y s i = w s * ∑ i, y s i ^ 2 := by
                rw [Finset.mul_sum]
                exact Finset.sum_congr rfl fun i _ => by ring
            _ = w s := by rw [hy s, mul_one]
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ => (1 : ℝ))
        (fun i => ∑ s, w s * y s i * y s i)
      simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        mul_one] at hcs
      rw [htr] at hcs
      rw [hM]
      calc (∑ s, w s) ^ 2 ≤ r * ∑ i, (∑ s, w s * y s i * y s i) ^ 2 := hcs
        _ ≤ r * ∑ i, ∑ j, (∑ s, w s * y s i * y s j) ^ 2 :=
            mul_le_mul_of_nonneg_left hdiag (Nat.cast_nonneg r)

/-! ### delta_rule_self_read -/

theorem delta_rule_self_read_identity_holds : delta_rule_self_read_identity := by
  intro n m e β α k v S j
  have key : ∑ i, k i * (α i * S i j - e * β * k i * ∑ l, k l * (α l * S l j) + β * k i * v j)
      = (1 - e * β * ∑ i, k i ^ 2) * ∑ l, k l * (α l * S l j) + β * (∑ i, k i ^ 2) * v j := by
    have h : ∀ i, k i * (α i * S i j - e * β * k i * ∑ l, k l * (α l * S l j) + β * k i * v j)
        = k i * (α i * S i j) - (e * β * ∑ l, k l * (α l * S l j)) * k i ^ 2 + β * v j * k i ^ 2 :=
      fun i => by ring
    simp only [h, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    ring
  refine ⟨key, fun he hθ => ?_⟩
  rw [key, he]
  have hθ' : 1 * β * ∑ i, k i ^ 2 = 1 := by rw [one_mul]; exact hθ
  rw [hθ', hθ]
  ring

end TensorEngine
