/- The Frobenius norm of the executed Newton-Schulz output (`Ops.orthogonalise`) for EVERY input matrix: at most
   1.21² min(m, n) (each Gram eigenvalue φ^k(d) ≤ 1.21²), and at most 3.4445^(2 steps) with no rank assumption
   (Σ d ≤ 1 and φ^k(d) ≤ 3.4445^(2k) d, since the quintic p(s) ≤ 3.4445 s on [0, 1.21]). Uses the Gram
   diagonalisation of `NewtonSchulz.lean`. -/
import TensorEngine.Proofs.UpdateActions.NewtonSchulz

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Matrix Finset

namespace TensorEngine.Rules.Actions

/-- p(s) ≤ 3.4445 s on [0, 1.21], so the k-fold quintic satisfies p^k(s) ≤ 3.4445^k s there. -/
theorem nsPoly_iterate_le_lin {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 121 / 100) (k : ℕ) :
    Updates.nsPoly^[k] t ≤ (3.4445 : ℝ) ^ k * t := by
  induction k with
  | zero => simp
  | succ k ih =>
    obtain ⟨hlo, hhi⟩ := Updates.nsPoly_iterate_growth h0 h1 k
    have hs0 : 0 ≤ Updates.nsPoly^[k] t := le_trans (le_min (by positivity) (by norm_num)) hlo
    have hp : Updates.nsPoly (Updates.nsPoly^[k] t) ≤ 3.4445 * Updates.nsPoly^[k] t := by
      set s := Updates.nsPoly^[k] t
      have hs2 : s ^ 2 ≤ (121 / 100) ^ 2 := pow_le_pow_left₀ hs0 hhi 2
      have : Updates.nsPoly s - 3.4445 * s = s ^ 3 * (-4.7750 + 2.0315 * s ^ 2) := by
        unfold Updates.nsPoly; ring
      have hneg : -4.7750 + 2.0315 * s ^ 2 ≤ 0 := by nlinarith
      have : s ^ 3 * (-4.7750 + 2.0315 * s ^ 2) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by positivity) hneg
      linarith
    rw [Function.iterate_succ_apply', pow_succ]
    calc _ ≤ 3.4445 * Updates.nsPoly^[k] t := hp
      _ ≤ 3.4445 * ((3.4445 : ℝ) ^ k * t) := by gcongr
      _ = _ := by ring

theorem phi_iterate_le_lin {d : ℝ} (h0 : 0 ≤ d) (h1 : d ≤ 1) (k : ℕ) :
    phi^[k] d ≤ (3.4445 : ℝ) ^ (2 * k) * d := by
  have hs1 : Real.sqrt d ≤ 121 / 100 := by
    have : Real.sqrt d ≤ 1 := by rw [Real.sqrt_le_one]; exact h1
    linarith
  obtain ⟨hlo, -⟩ := Updates.nsPoly_iterate_growth (Real.sqrt_nonneg d) hs1 k
  have hnn : 0 ≤ Updates.nsPoly^[k] (Real.sqrt d) := le_trans (le_min (by positivity) (by norm_num)) hlo
  have := pow_le_pow_left₀ hnn (nsPoly_iterate_le_lin (Real.sqrt_nonneg d) hs1 k) 2
  rw [phi_iterate_eq_sq h0, pow_mul', mul_pow, Real.sq_sqrt h0] at *
  exact this

theorem frob_transpose {p q : ℕ} (Z : Matrix (Fin p) (Fin q) ℝ) :
    ∑ i, ∑ j, Zᵀ i j ^ 2 = ∑ i, ∑ j, Z i j ^ 2 := by
  simp only [Matrix.transpose_apply]
  exact Finset.sum_comm

/-- The squared Frobenius norm of the k-th iterate is Σ_j φ^k(d_j). -/
theorem nsIter_frob_eq {p q : ℕ} (X : Matrix (Fin p) (Fin q) ℝ) {V : Matrix (Fin q) (Fin q) ℝ} (d : Fin q → ℝ)
    (hV : Vᵀ * V = 1) (hB : Xᵀ * X = V * diagonal d * Vᵀ) (k : ℕ) :
    ∑ i, ∑ j, ((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] X) i j ^ 2 = ∑ j, phi^[k] (d j) := by
  rw [frob_eq_trace, nsIter_gram X d hV hB k, trace_orth_diag hV]

/-- **Frobenius norm of the iterate on an input with Frobenius norm at most 1:** at most 1.21² q (q the number of
    columns) and at most 3.4445^(2k), for every shape. -/
theorem nsIter_frobenius_cols {p q : ℕ} (X : Matrix (Fin p) (Fin q) ℝ) (hF : ∑ i, ∑ j, X i j ^ 2 ≤ 1) (k : ℕ) :
    (∑ i, ∑ j, ((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] X) i j ^ 2 ≤ (121 / 100) ^ 2 * q) ∧
    ∑ i, ∑ j, ((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] X) i j ^ 2 ≤ (3.4445 : ℝ) ^ (2 * k) := by
  obtain ⟨V, d, hV, hB, hd, hsum⟩ := gram_spectrum X hF
  rw [nsIter_frob_eq X d hV hB k]
  refine ⟨?_, ?_⟩
  · calc ∑ j, phi^[k] (d j) ≤ ∑ _j : Fin q, ((121 / 100 : ℝ) ^ 2) :=
          Finset.sum_le_sum fun j _ => phi_iterate_le (hd j).1 (hd j).2 k
      _ = _ := by simp [mul_comm]
  · calc ∑ j, phi^[k] (d j) ≤ ∑ j, (3.4445 : ℝ) ^ (2 * k) * d j :=
          Finset.sum_le_sum fun j _ => phi_iterate_le_lin (hd j).1 (hd j).2 k
      _ = (3.4445 : ℝ) ^ (2 * k) * ∑ j, d j := by rw [Finset.mul_sum]
      _ ≤ (3.4445 : ℝ) ^ (2 * k) * 1 := by gcongr
      _ = _ := mul_one _

/-- The same with the number of rows p in place of columns (the step commutes with transposition). -/
theorem nsIter_frobenius_rows {p q : ℕ} (X : Matrix (Fin p) (Fin q) ℝ) (hF : ∑ i, ∑ j, X i j ^ 2 ≤ 1) (k : ℕ) :
    ∑ i, ∑ j, ((Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] X) i j ^ 2 ≤ (121 / 100) ^ 2 * p := by
  have := (nsIter_frobenius_cols Xᵀ ((frob_transpose X).le.trans hF) k).1
  rwa [nsStepMatrix_iterate_transpose, frob_transpose] at this

/-- **Frobenius norm of the executed Muon direction, for every input** (any shape, entries, step count, eps ≥ 0):
    squared, at most 1.21² min(m, n), and at most 3.4445^(2 steps) (no rank assumption). -/
theorem orthogonalise_frobenius {m n : ℕ} (steps : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (g : Fin m → Fin n → ℝ) :
    (∑ i, ∑ j, Ops.orthogonalise steps eps g i j ^ 2 ≤ (121 / 100) ^ 2 * (min m n : ℕ)) ∧
    ∑ i, ∑ j, Ops.orthogonalise steps eps g i j ^ 2 ≤ (3.4445 : ℝ) ^ (2 * steps) := by
  set F : ℝ := Real.sqrt (∑ i, ∑ j, g i j ^ 2) with hFdef
  set X : Matrix (Fin m) (Fin n) ℝ := (F + eps)⁻¹ • Matrix.of g with hX
  have hF0 : 0 ≤ F := Real.sqrt_nonneg _
  have hFsq : F ^ 2 = ∑ i, ∑ j, g i j ^ 2 :=
    Real.sq_sqrt (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hXF : ∑ i, ∑ j, X i j ^ 2 ≤ 1 := by
    have e : ∑ i, ∑ j, X i j ^ 2 = (F + eps)⁻¹ ^ 2 * F ^ 2 := by
      rw [hFsq, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      simp [hX, mul_pow]
    rw [e, ← mul_pow]
    rcases eq_or_lt_of_le (add_nonneg hF0 heps) with h | h
    · rw [← h]; simp
    · have : (F + eps)⁻¹ * F ≤ 1 := by
        rw [inv_mul_le_iff₀ h]; linarith
      exact pow_le_one₀ (mul_nonneg (inv_nonneg.2 h.le) hF0) this
  have hXtF : ∑ i, ∑ j, Xᵀ i j ^ 2 ≤ 1 := by
    exact (frob_transpose X).le.trans hXF
  have hO : ∀ i j, Ops.orthogonalise steps eps g i j = Matrix.of (Ops.orthogonalise steps eps g) i j := fun _ _ => rfl
  simp only [hO]
  rw [Ops.orthogonalise_eq]
  split_ifs with h
  · have hmin : min m n = n := min_eq_right h.le
    simp only [frob_transpose, hmin]
    exact ⟨nsIter_frobenius_rows Xᵀ hXtF steps, (nsIter_frobenius_cols Xᵀ hXtF steps).2⟩
  · have hmin : min m n = m := min_eq_left (not_lt.1 h)
    rw [hmin]
    exact ⟨nsIter_frobenius_rows X hXF steps, (nsIter_frobenius_cols X hXF steps).2⟩

end TensorEngine.Rules.Actions
