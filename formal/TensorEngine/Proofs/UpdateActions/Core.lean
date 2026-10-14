/- Deterministic core of the update actions: a matrix with a squared operator-norm bound `s2` (`OpBound`) acts on every
   vector with mean square at most k² s2 (n/m) times the vector's, through the executed linear map `Ops.linear`.
   Bounds on the entries (every entry squared at most q) or on the Frobenius norm give `OpBound` (Cauchy-Schwarz,
   the worst case: the aligned one), a sum of T matrices has bound T Σ s2_t, and the executed Newton-Schulz output
   has bound 1.21² (NewtonSchulz.lean). Everything here holds for every input and every matrix, with no
   independence or distributional assumption. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Data.Finset.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import TensorEngine.OpsReal

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset

namespace TensorEngine.Rules.Actions

variable {m n : ℕ}

/-- `s2` bounds the squared operator norm of `W`: Σ_i (Σ_j W_ij u_j)² ≤ s2 Σ_j u_j² for every u. -/
def OpBound (W : Fin m → Fin n → ℝ) (s2 : ℝ) : Prop :=
  ∀ u : Fin n → ℝ, ∑ i, (∑ j, W i j * u j) ^ 2 ≤ s2 * ∑ j, u j ^ 2

theorem OpBound.mono {W : Fin m → Fin n → ℝ} {s2 t2 : ℝ} (h : OpBound W s2) (hle : s2 ≤ t2) : OpBound W t2 :=
  fun u => (h u).trans (mul_le_mul_of_nonneg_right hle (Finset.sum_nonneg fun _ _ => sq_nonneg _))

/-- The Frobenius norm squared bounds the operator norm squared (Cauchy-Schwarz row by row). -/
theorem opBound_frobenius (W : Fin m → Fin n → ℝ) : OpBound W (∑ i, ∑ j, W i j ^ 2) := by
  intro u
  calc ∑ i, (∑ j, W i j * u j) ^ 2 ≤ ∑ i, (∑ j, W i j ^ 2) * ∑ j, u j ^ 2 :=
        Finset.sum_le_sum fun i _ => Finset.sum_mul_sq_le_sq_mul_sq _ _ _
    _ = _ := by rw [Finset.sum_mul]

/-- A bound on the Frobenius norm squared, m n q (mean square of the entries at most q). -/
theorem opBound_of_frobenius_le {W : Fin m → Fin n → ℝ} {q : ℝ} (h : ∑ i, ∑ j, W i j ^ 2 ≤ m * n * q) :
    OpBound W (m * n * q) := (opBound_frobenius W).mono h

/-- Every entry squared at most q: the worst case, all of them aligned with the input. -/
theorem opBound_of_entries {W : Fin m → Fin n → ℝ} {q : ℝ} (h : ∀ i j, W i j ^ 2 ≤ q) :
    OpBound W (m * n * q) := by
  refine opBound_of_frobenius_le ?_
  calc ∑ i, ∑ j, W i j ^ 2 ≤ ∑ _i : Fin m, ∑ _j : Fin n, q :=
        Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => h i j
    _ = m * n * q := by simp [mul_assoc]

/-- A scalar multiple: the bound scales by the square. -/
theorem opBound_smul {W : Fin m → Fin n → ℝ} {s2 : ℝ} (c : ℝ) (h : OpBound W s2) :
    OpBound (fun i j => c * W i j) (c ^ 2 * s2) := by
  intro u
  have := mul_le_mul_of_nonneg_left (h u) (sq_nonneg c)
  calc ∑ i, (∑ j, c * W i j * u j) ^ 2 = c ^ 2 * ∑ i, (∑ j, W i j * u j) ^ 2 := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [← mul_pow, Finset.mul_sum]
        simp only [mul_assoc]
    _ ≤ _ := by linarith

/-- The sum of the matrices `W t` over a finite set of T of them: bound T Σ_t s2_t (Cauchy-Schwarz over t). -/
theorem opBound_sum {ι : Type*} (S : Finset ι) (W : ι → Fin m → Fin n → ℝ) (s2 : ι → ℝ)
    (h : ∀ t ∈ S, OpBound (W t) (s2 t)) : OpBound (fun i j => ∑ t ∈ S, W t i j) (S.card * ∑ t ∈ S, s2 t) := by
  intro u
  have e : ∀ i, ∑ j, (∑ t ∈ S, W t i j) * u j = ∑ t ∈ S, ∑ j, W t i j * u j := fun i => by
    simp only [Finset.sum_mul]
    exact Finset.sum_comm
  calc ∑ i, (∑ j, (∑ t ∈ S, W t i j) * u j) ^ 2
      = ∑ i, (∑ t ∈ S, ∑ j, W t i j * u j) ^ 2 := by simp only [e]
    _ ≤ ∑ i, (S.card : ℝ) * ∑ t ∈ S, (∑ j, W t i j * u j) ^ 2 :=
        Finset.sum_le_sum fun i _ => sq_sum_le_card_mul_sum_sq
    _ = S.card * ∑ t ∈ S, ∑ i, (∑ j, W t i j * u j) ^ 2 := by
        rw [← Finset.mul_sum, Finset.sum_comm]
    _ ≤ S.card * ∑ t ∈ S, s2 t * ∑ j, u j ^ 2 :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun t ht => h t ht u) (Nat.cast_nonneg _)
    _ = _ := by rw [← Finset.sum_mul]; ring

/-- **The action of a matrix with an operator-norm bound through the executed linear map**:
    ms(k W u) ≤ k² s2 (n/m) ms(u), for every u. -/
theorem meanSquare_linear_le {W : Fin m → Fin n → ℝ} {s2 : ℝ} (h : OpBound W s2) (hm : 0 < m) (hn : 0 < n)
    (k : ℝ) (u : Fin n → ℝ) :
    Ops.meanSquare m (Ops.linear k W u) ≤ k ^ 2 * (s2 * ((n : ℝ) / m)) * Ops.meanSquare n u := by
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  simp only [Ops.meanSquare_eq, Ops.linear_apply]
  rw [div_le_iff₀ hm']
  have e : ∑ i, ((∑ j, W i j * u j) * k) ^ 2 = k ^ 2 * ∑ i, (∑ j, W i j * u j) ^ 2 := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [e]
  have := mul_le_mul_of_nonneg_left (h u) (sq_nonneg k)
  calc k ^ 2 * ∑ i, (∑ j, W i j * u j) ^ 2 ≤ k ^ 2 * (s2 * ∑ j, u j ^ 2) := this
    _ = k ^ 2 * (s2 * ((n : ℝ) / m)) * ((∑ j, u j ^ 2) / n) * m := by field_simp

end TensorEngine.Rules.Actions
