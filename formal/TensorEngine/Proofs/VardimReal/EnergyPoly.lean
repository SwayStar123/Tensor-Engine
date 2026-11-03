import Mathlib.Algebra.Polynomial.Degree.Lemmas
import Mathlib.Analysis.Real.Sqrt

open Polynomial

noncomputable section

namespace TensorEngine.VardimReal

/-! ### Energy polynomials of p7c (3.1)-(3.3) and the bound (3.16) -/

/-- Nonnegative coefficients. -/
def NonnegCoeffs (p : ℝ[X]) : Prop :=
  ∀ n, 0 ≤ p.coeff n

theorem NonnegCoeffs.add {p q : ℝ[X]} (hp : NonnegCoeffs p) (hq : NonnegCoeffs q) :
    NonnegCoeffs (p + q) := fun n => by
  rw [coeff_add]
  exact add_nonneg (hp n) (hq n)

theorem NonnegCoeffs.mul {p q : ℝ[X]} (hp : NonnegCoeffs p) (hq : NonnegCoeffs q) :
    NonnegCoeffs (p * q) := fun n => by
  rw [coeff_mul]
  exact Finset.sum_nonneg fun x _ => mul_nonneg (hp _) (hq _)

theorem nonnegCoeffs_C {c : ℝ} (hc : 0 ≤ c) : NonnegCoeffs (C c) := fun n => by
  rw [coeff_C]
  split_ifs
  exacts [hc, le_rfl]

theorem nonnegCoeffs_X : NonnegCoeffs (X : ℝ[X]) := fun n => by
  rw [coeff_X]
  split_ifs
  exacts [zero_le_one, le_rfl]

theorem nonnegCoeffs_one : NonnegCoeffs (1 : ℝ[X]) := by
  simpa using nonnegCoeffs_C (c := 1) zero_le_one

/-- A nonnegative-coefficient polynomial of degree at most `d` is dominated by `p(1) (1+t)^d`. -/
theorem eval_le_eval_one_mul {p : ℝ[X]} {d : ℕ} (hp : NonnegCoeffs p) (hd : p.natDegree ≤ d)
    {t : ℝ} (ht : 0 ≤ t) : p.eval t ≤ p.eval 1 * (1 + t) ^ d := by
  have hd' : p.natDegree < d + 1 := Nat.lt_succ_of_le hd
  rw [eval_eq_sum_range' hd', eval_eq_sum_range' hd', Finset.sum_mul]
  refine Finset.sum_le_sum fun i hi => ?_
  have hid : i ≤ d := Nat.lt_succ_iff.1 (Finset.mem_range.1 hi)
  have : t ^ i ≤ (1 + t) ^ d :=
    calc t ^ i ≤ (1 + t) ^ i := pow_le_pow_left₀ ht (by linarith) i
      _ ≤ (1 + t) ^ d := pow_le_pow_right₀ (by linarith) hid
  simpa using mul_le_mul_of_nonneg_left this (hp i)

section Recursion

variable (b ℓ : ℕ → ℝ) (isVec : ℕ → Bool) (R : ℝ)

/-- The energy `E_k` of instruction `k` given `∑_{j<k} E_j`: `√R·t·X_k` for a vector and `X_k` for a scalar.
-/
def energyOf (c : ℝ[X]) (k : ℕ) : ℝ[X] :=
  if isVec k then C (Real.sqrt R) * X * (C (b k) + C (ℓ k) * (1 + c))
  else C (b k) + C (ℓ k) * (1 + c)

/-- The running sum `∑_{j<k} E_j`. -/
def cumEnergy : ℕ → ℝ[X]
  | 0 => 0
  | k + 1 => cumEnergy k + energyOf b ℓ isVec R (cumEnergy k) k

/-- The energy polynomial `E_k` of p7c (3.1)-(3.3). -/
def energy (k : ℕ) : ℝ[X] :=
  energyOf b ℓ isVec R (cumEnergy b ℓ isVec R k) k

variable {b ℓ isVec R} {k : ℕ}

theorem energyOf_spec (hb : 0 ≤ b k) (hℓ : 0 ≤ ℓ k) {c : ℝ[X]}
    (hc : NonnegCoeffs c) (hcd : c.natDegree ≤ k) :
    NonnegCoeffs (energyOf b ℓ isVec R c k) ∧ (energyOf b ℓ isVec R c k).natDegree ≤ k + 1 := by
  have hx : NonnegCoeffs (C (b k) + C (ℓ k) * (1 + c)) :=
    (nonnegCoeffs_C hb).add ((nonnegCoeffs_C hℓ).mul (nonnegCoeffs_one.add hc))
  have hxd : (C (b k) + C (ℓ k) * (1 + c)).natDegree ≤ k := by
    refine (natDegree_add_le _ _).trans (max_le (by simp) ?_)
    refine (natDegree_C_mul_le _ _).trans ((natDegree_add_le _ _).trans (max_le (by simp) hcd))
  unfold energyOf
  split_ifs
  · refine ⟨((nonnegCoeffs_C (Real.sqrt_nonneg R)).mul nonnegCoeffs_X).mul hx, ?_⟩
    refine (natDegree_mul_le).trans ?_
    have : (C (Real.sqrt R) * X : ℝ[X]).natDegree ≤ 1 :=
      (natDegree_C_mul_le _ _).trans natDegree_X_le
    omega
  · exact ⟨hx, hxd.trans (Nat.le_succ k)⟩

/-- Nonnegative coefficients and degree bounds for the energies, p7c (3.16). -/
theorem energy_spec (hb : ∀ k, 0 ≤ b k) (hℓ : ∀ k, 0 ≤ ℓ k) (k : ℕ) :
    NonnegCoeffs (energy b ℓ isVec R k) ∧ (energy b ℓ isVec R k).natDegree ≤ k + 1 := by
  have hcum : ∀ k, NonnegCoeffs (cumEnergy b ℓ isVec R k) ∧
      (cumEnergy b ℓ isVec R k).natDegree ≤ k := by
    intro k
    induction k with
    | zero => exact ⟨fun n => by simp [cumEnergy], by simp [cumEnergy]⟩
    | succ k ih =>
      obtain ⟨h1, h2⟩ := energyOf_spec (isVec := isVec) (hb k) (hℓ k) ih.1 ih.2
      exact ⟨ih.1.add h1, (natDegree_add_le _ _).trans (max_le (ih.2.trans (Nat.le_succ k)) h2)⟩
  exact energyOf_spec (hb k) (hℓ k) (hcum k).1 (hcum k).2

/-- p7c (3.16): `E_k(t) ≤ E_k(1) (1+t)^(k+1)` for `t ≥ 0`. -/
theorem energy_le (hb : ∀ k, 0 ≤ b k) (hℓ : ∀ k, 0 ≤ ℓ k) (k : ℕ) {t : ℝ}
    (ht : 0 ≤ t) : (energy b ℓ isVec R k).eval t ≤
      (energy b ℓ isVec R k).eval 1 * (1 + t) ^ (k + 1) :=
  eval_le_eval_one_mul (energy_spec hb hℓ k).1 (energy_spec hb hℓ k).2 ht

end Recursion

#print axioms energy_spec
#print axioms energy_le

end TensorEngine.VardimReal
