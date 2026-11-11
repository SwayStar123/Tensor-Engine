import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Calculus.MaxNorm
import TensorEngine.Proofs.Calculus.Semi

/-! Tangent duality: Stiefel / sphere normal vectors, executed LMOs and the Lyapunov solve. -/

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Matrix Polynomial

/-- Tangency kills a Stiefel normal vector: `⟨W S, A⟩ = 0` for symmetric `S` and `Wᵀ A + Aᵀ W = 0`. -/
lemma pair_normal_zero {m n : ℕ} (W A : Matrix (Fin m) (Fin n) ℝ) (S : Matrix (Fin n) (Fin n) ℝ)
    (hS : Sᵀ = S) (hT : Wᵀ * A + Aᵀ * W = 0) : ∑ i, ∑ j, (W * S) i j * A i j = 0 := by
  have hpair : ∑ i, ∑ j, (W * S) i j * A i j = trace (W * S * Aᵀ) := by
    simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  have h1 : trace (W * S * Aᵀ) = trace (S * (Aᵀ * W)) := by
    rw [Matrix.mul_assoc, Matrix.trace_mul_comm, Matrix.mul_assoc]
  have h2 : trace (W * S * Aᵀ) = trace (S * (Wᵀ * A)) := by
    rw [← Matrix.trace_transpose, Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, hS,
      Matrix.trace_mul_comm, Matrix.mul_assoc]
  have h3 : trace (S * (Wᵀ * A)) + trace (S * (Aᵀ * W)) = 0 := by
    rw [← Matrix.trace_add, ← Matrix.mul_add, hT, Matrix.mul_zero, Matrix.trace_zero]
  rw [hpair]
  linarith

/-- Tangency kills a per-row sphere's normal vector: `⟨diag c W, A⟩ = 0` when `⟨w_i, a_i⟩ = 0`. -/
lemma pair_sphere_zero {m n : ℕ} (W A : Matrix (Fin m) (Fin n) ℝ) (c : Fin m → ℝ)
    (h : ∀ i, ∑ j, W i j * A i j = 0) : ∑ i, ∑ j, (diagonal c * W) i j * A i j = 0 := by
  simp only [Matrix.diagonal_mul]
  exact Finset.sum_eq_zero fun i _ => by
    rw [show ∑ j, c i * W i j * A i j = c i * ∑ j, W i j * A i j by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring, h i, mul_zero]

lemma pair_add_left {m n : ℕ} (G N A : Matrix (Fin m) (Fin n) ℝ) :
    ∑ i, ∑ j, (G + N) i j * A i j = ∑ i, ∑ j, G i j * A i j + ∑ i, ∑ j, N i j * A i j := by
  simp only [Matrix.add_apply, add_mul, Finset.sum_add_distrib]

/-- The executed projection is tangent: `A - W S` for symmetric `S` solving the Lyapunov equation. -/
lemma tangent_of_solve {m n : ℕ} (W A : Matrix (Fin m) (Fin n) ℝ) (S : Matrix (Fin n) (Fin n) ℝ)
    (hS : Sᵀ = S) (h : Wᵀ * W * S + S * (Wᵀ * W) = Wᵀ * A + Aᵀ * W) :
    Wᵀ * (A - W * S) + (A - W * S)ᵀ * W = 0 := by
  have e : Wᵀ * (A - W * S) + (A - W * S)ᵀ * W
      = (Wᵀ * A + Aᵀ * W) - (Wᵀ * W * S + S * (Wᵀ * W)) := by
    rw [Matrix.transpose_sub, Matrix.transpose_mul, hS, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc S,
      ← Matrix.mul_assoc Wᵀ W S]
    abel
  rw [e, h, sub_self]

lemma pair_le_cols_ball {m n : ℕ} (X B : Matrix (Fin m) (Fin n) ℝ) (r : ℝ) (hr : 0 ≤ r)
    (hB : ∀ j, ∑ i, B i j ^ 2 ≤ r ^ 2) :
    ∑ i, ∑ j, X i j * B i j ≤ r * ∑ j, Real.sqrt (∑ i, X i j ^ 2) := by
  have := pair_le_rows_ball Xᵀ Bᵀ r hr hB
  simpa only [Matrix.transpose_apply, Finset.sum_comm (f := fun j i => X i j * B i j)] using this

lemma pair_le_entries_ball {m n : ℕ} (X B : Matrix (Fin m) (Fin n) ℝ) (r : ℝ) (hB : ∀ i j, |B i j| ≤ r) :
    ∑ i, ∑ j, X i j * B i j ≤ r * ∑ i, ∑ j, |X i j| := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun j _ => ?_
  calc X i j * B i j ≤ |X i j * B i j| := le_abs_self _
    _ = |X i j| * |B i j| := abs_mul _ _
    _ ≤ |X i j| * r := mul_le_mul_of_nonneg_left (hB i j) (abs_nonneg _)
    _ = r * |X i j| := mul_comm _ _

/-- The LMO of a vector: its normalisation (0 for the zero vector) attains the norm, inside the ball. -/
lemma lmo_vec {k : ℕ} (f : Fin k → ℝ) (r : ℝ) :
    ∑ j, f j * (r * (f j / Real.sqrt (∑ j', f j' ^ 2))) = r * Real.sqrt (∑ j, f j ^ 2) ∧
    ∑ j, (r * (f j / Real.sqrt (∑ j', f j' ^ 2))) ^ 2 ≤ r ^ 2 := by
  set N := ∑ j, f j ^ 2 with hN
  have hN0 : 0 ≤ N := Finset.sum_nonneg fun _ _ => sq_nonneg _
  rcases hN0.eq_or_lt with h | h
  · have hf : ∀ j, f j = 0 := fun j => by
      have := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (f j))).1 h.symm j (Finset.mem_univ j)
      exact pow_eq_zero_iff (two_ne_zero) |>.1 this
    simp [hf, ← h, sq_nonneg]
  · have hs : 0 < Real.sqrt N := Real.sqrt_pos.2 h
    have hsq : Real.sqrt N ^ 2 = N := Real.sq_sqrt hN0
    constructor
    · have : ∑ j, f j * (r * (f j / Real.sqrt N)) = r / Real.sqrt N * N := by
        rw [hN, Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring
      rw [this]
      calc r / Real.sqrt N * N = r / Real.sqrt N * Real.sqrt N ^ 2 := by rw [hsq]
        _ = r * Real.sqrt N := by field_simp
    · have : ∑ j, (r * (f j / Real.sqrt N)) ^ 2 = r ^ 2 / Real.sqrt N ^ 2 * N := by
        rw [hN, Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring
      rw [this, hsq]
      field_simp
      exact le_rfl

lemma sign_mul_self_abs (x : ℝ) : x * ((SignType.sign x : SignType) : ℝ) = |x| := by
  rcases lt_trichotomy x 0 with h | h | h
  · simp [sign_neg h, abs_of_neg h]
  · simp [h]
  · simp [sign_pos h, abs_of_pos h]

lemma abs_sign_le (x : ℝ) : |((SignType.sign x : SignType) : ℝ)| ≤ 1 := by
  rcases lt_trichotomy x 0 with h | h | h
  · simp [sign_neg h]
  · simp [h]
  · simp [sign_pos h]

lemma lmo_rows_attain {m n : ℕ} (X L : Matrix (Fin m) (Fin n) ℝ) (r : ℝ)
    (hL : ∀ i j, L i j = r * (X i j / Real.sqrt (∑ j', X i j' ^ 2))) :
    ∑ i, ∑ j, X i j * L i j = r * ∑ i, Real.sqrt (∑ j, X i j ^ 2) ∧ ∀ i, ∑ j, L i j ^ 2 ≤ r ^ 2 := by
  have h : ∀ i, ∑ j, X i j * L i j = r * Real.sqrt (∑ j, X i j ^ 2) ∧ ∑ j, L i j ^ 2 ≤ r ^ 2 := fun i => by
    simp only [hL]
    exact lmo_vec (fun j => X i j) r
  exact ⟨by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => (h i).1, fun i => (h i).2⟩

lemma lmo_cols_attain {m n : ℕ} (X L : Matrix (Fin m) (Fin n) ℝ) (r : ℝ)
    (hL : ∀ i j, L i j = r * (X i j / Real.sqrt (∑ i', X i' j ^ 2))) :
    ∑ i, ∑ j, X i j * L i j = r * ∑ j, Real.sqrt (∑ i, X i j ^ 2) ∧ ∀ j, ∑ i, L i j ^ 2 ≤ r ^ 2 := by
  have h : ∀ j, ∑ i, X i j * L i j = r * Real.sqrt (∑ i, X i j ^ 2) ∧ ∑ i, L i j ^ 2 ≤ r ^ 2 := fun j => by
    simp only [hL]
    exact lmo_vec (fun i => X i j) r
  refine ⟨?_, fun j => (h j).2⟩
  rw [Finset.sum_comm, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => (h j).1

lemma lmo_entries_attain {m n : ℕ} (X L : Matrix (Fin m) (Fin n) ℝ) (r : ℝ) (hr : 0 ≤ r)
    (hL : ∀ i j, L i j = r * ((SignType.sign (X i j) : SignType) : ℝ)) :
    ∑ i, ∑ j, X i j * L i j = r * ∑ i, ∑ j, |X i j| ∧ ∀ i j, |L i j| ≤ r := by
  refine ⟨?_, fun i j => ?_⟩
  · rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hL, ← sign_mul_self_abs (X i j)]
    ring
  · rw [hL, abs_mul, abs_of_nonneg hr]
    exact mul_le_of_le_one_right hr (abs_sign_le _)

/-- The solve of `tangent.normal`: `S = V (VᵀMV ⊘ (d_i + d_j)) Vᵀ` solves `Q S + S Q = M` for `Q = V diag d Vᵀ`. -/
lemma lyapunov_solve {n : ℕ} (V M Q : Matrix (Fin n) (Fin n) ℝ) (d : Fin n → ℝ) (hV : Vᵀ * V = 1) (hM : Mᵀ = M)
    (hQ : Q = V * diagonal d * Vᵀ) (hd : ∀ i j, d i + d j ≠ 0) :
    let T : Matrix (Fin n) (Fin n) ℝ := Matrix.of fun i j => (Vᵀ * M * V) i j / (d i + d j)
    (V * T * Vᵀ)ᵀ = V * T * Vᵀ ∧ Q * (V * T * Vᵀ) + (V * T * Vᵀ) * Q = M ∧
      ∀ S', Q * S' + S' * Q = M → S' = V * T * Vᵀ := by
  intro T
  have hV' : V * Vᵀ = 1 := mul_eq_one_comm.1 hV
  have hDT : ∀ (T' : Matrix (Fin n) (Fin n) ℝ), diagonal d * T' + T' * diagonal d
      = Matrix.of fun i j => (d i + d j) * T' i j := fun T' => by
    ext i j
    simp [Matrix.diagonal_mul, Matrix.mul_diagonal]
    ring
  have hT : diagonal d * T + T * diagonal d = Vᵀ * M * V := by
    rw [hDT]
    ext i j
    simp only [T, Matrix.of_apply]
    field_simp [hd i j]
  have hTs : Tᵀ = T := by
    ext i j
    have h : (Vᵀ * M * V)ᵀ = Vᵀ * M * V := by
      rw [Matrix.transpose_mul, Matrix.transpose_mul, hM, Matrix.transpose_transpose, Matrix.mul_assoc]
    have := congrFun (congrFun h i) j
    simp only [Matrix.transpose_apply] at this
    simp only [T, Matrix.transpose_apply, Matrix.of_apply]
    rw [this, add_comm (d j)]
  refine ⟨?_, ?_, fun S' hS' => ?_⟩
  · rw [Matrix.transpose_mul, Matrix.transpose_mul, hTs, Matrix.transpose_transpose, Matrix.mul_assoc]
  · have : Q * (V * T * Vᵀ) + (V * T * Vᵀ) * Q = V * (diagonal d * T + T * diagonal d) * Vᵀ := by
      rw [hQ]
      calc V * diagonal d * Vᵀ * (V * T * Vᵀ) + V * T * Vᵀ * (V * diagonal d * Vᵀ)
          = V * diagonal d * (Vᵀ * V) * T * Vᵀ + V * T * (Vᵀ * V) * diagonal d * Vᵀ := by
            simp only [Matrix.mul_assoc]
        _ = _ := by
          rw [hV, Matrix.mul_one, Matrix.mul_one, Matrix.mul_add, Matrix.add_mul]
          simp only [Matrix.mul_assoc]
    rw [this, hT]
    calc V * (Vᵀ * M * V) * Vᵀ = (V * Vᵀ) * M * (V * Vᵀ) := by simp only [Matrix.mul_assoc]
      _ = M := by rw [hV', Matrix.one_mul, Matrix.mul_one]
  · have h1 : Vᵀ * (Q * S' + S' * Q) * V = diagonal d * (Vᵀ * S' * V) + (Vᵀ * S' * V) * diagonal d := by
      rw [hQ]
      calc Vᵀ * (V * diagonal d * Vᵀ * S' + S' * (V * diagonal d * Vᵀ)) * V
          = (Vᵀ * V) * diagonal d * Vᵀ * S' * V + Vᵀ * S' * V * diagonal d * (Vᵀ * V) := by
            simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc]
        _ = _ := by
          rw [hV, Matrix.one_mul, Matrix.mul_one]
          simp only [Matrix.mul_assoc]
    rw [hS', hDT] at h1
    have h2 : Vᵀ * S' * V = T := by
      ext i j
      have := congrFun (congrFun h1 i) j
      simp only [Matrix.of_apply] at this
      simp only [T, Matrix.of_apply]
      field_simp [hd i j]
      linarith
    calc S' = (V * Vᵀ) * S' * (V * Vᵀ) := by rw [hV', Matrix.one_mul, Matrix.mul_one]
      _ = V * (Vᵀ * S' * V) * Vᵀ := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [h2]

/-- A normal vector `N` (`⟨N, A⟩ = 0`) does not change the pairing with `A`; so the dual value of `X = G + N` bounds
`⟨G, A⟩`. -/
lemma cert_normal {m n : ℕ} (A G N X L : Matrix (Fin m) (Fin n) ℝ) (hX : X = G + N)
    (hN : ∑ i, ∑ j, N i j * A i j = 0) (hdom : ∑ i, ∑ j, X i j * A i j ≤ ∑ i, ∑ j, X i j * L i j) :
    ∑ i, ∑ j, G i j * A i j ≤ ∑ i, ∑ j, X i j * L i j := by
  rw [hX, pair_add_left, hN, add_zero] at hdom
  rwa [hX]

lemma dom_spectral {m n q : ℕ} (A X : Matrix (Fin m) (Fin n) ℝ) (U : Matrix (Fin m) (Fin q) ℝ)
    (V : Matrix (Fin n) (Fin q) ℝ) (s : Fin q → ℝ) (r : ℝ) (hr : 0 ≤ r) (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1)
    (hs : ∀ k, 0 ≤ s k) (hX : X = U * diagonal s * Vᵀ)
    (hA : ∀ x : Fin n → ℝ, ∑ i, (A.mulVec x i) ^ 2 ≤ r ^ 2 * ∑ j, x j ^ 2) :
    ∑ i, ∑ j, X i j * A i j ≤ ∑ i, ∑ j, X i j * (r • (U * Vᵀ)) i j := by
  rw [hX, pair_spectral U V s r hU hV]
  exact spectral_holder U V s r hU hV hs hr A hA

end TensorEngine
