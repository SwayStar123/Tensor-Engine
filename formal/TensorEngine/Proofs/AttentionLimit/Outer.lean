import TensorEngine.Proofs.AttentionLimit.FilterForm
import TensorEngine.OpsReal.Attention

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

variable {S n : ℕ}

section Outer

variable {k : ℕ}

private lemma swap3 (f : Fin n → Fin k → Fin S → ℝ) : ∑ j, ∑ r, ∑ p, f j r p = ∑ r, ∑ p, ∑ j, f j r p := by
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun r _ => Finset.sum_comm

private lemma inv_sqrt_sq (n : ℕ) : 1 / Real.sqrt n * (1 / Real.sqrt n) = 1 / (n : ℝ) := by
  rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt (Nat.cast_nonneg _)]

/-- Contract a sum of outer products with a vector. -/
private lemma act_of_outer (W W0 : Fin n → Fin n → ℝ) (u g : Fin k → Fin S → Fin n → ℝ)
    (hW : ∀ i j, W i j = W0 i j + ∑ r, ∑ p, g r p i * u r p j * (1 / Real.sqrt n))
    (z : Fin n → ℝ) (i : Fin n) :
    (∑ j, W i j * z j) * (1 / Real.sqrt n)
      = (∑ j, W0 i j * z j) * (1 / Real.sqrt n)
        + ∑ r, ∑ p, ((∑ j, u r p j * z j) * (1 / (n : ℝ))) * g r p i := by
  simp only [hW, add_mul, Finset.sum_add_distrib, Finset.sum_mul]
  congr 1
  rw [swap3]
  refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun p _ => ?_
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [← inv_sqrt_sq n]
  ring

end Outer

variable {t : ℕ}

lemma act_of_filter (f : LinearFilter) (W W0 : Fin n → Fin n → ℝ)
    (u g : Fin t → Fin S → Fin n → ℝ)
    (hW : ∀ i j, W i j = f.base t * W0 i j
      + ∑ r, f.weight t r * ∑ p, g r p i * u r p j * (1 / Real.sqrt n))
    (z : Fin n → ℝ) (i : Fin n) :
    (∑ j, W i j * z j) * (1 / Real.sqrt n)
      = f.base t * ((∑ j, W0 i j * z j) * (1 / Real.sqrt n))
        + ∑ r, f.weight t r * ∑ p, ((∑ j, u r p j * z j) * (1 / (n : ℝ))) * g r p i := by
  have h := act_of_outer W (fun i j => f.base t * W0 i j) u
    (fun r p j => f.weight t r * g r p j) (fun i j => by
      simp only [hW, Finset.mul_sum]
      congr 1
      refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun p _ => ?_
      ring) z i
  rw [h]
  congr 1
  · rw [← mul_assoc, Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun j _ => by ring
  · refine Finset.sum_congr rfl fun r _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun p _ => by ring

lemma actT_of_filter (f : LinearFilter) (W W0 : Fin n → Fin n → ℝ)
    (u g : Fin t → Fin S → Fin n → ℝ)
    (hW : ∀ i j, W i j = f.base t * W0 i j
      + ∑ r, f.weight t r * ∑ p, g r p i * u r p j * (1 / Real.sqrt n))
    (z : Fin n → ℝ) (j : Fin n) :
    (∑ i, z i * W i j) * (1 / Real.sqrt n)
      = f.base t * ((∑ i, z i * W0 i j) * (1 / Real.sqrt n))
        + ∑ r, f.weight t r * ∑ p, ((∑ i, g r p i * z i) * (1 / (n : ℝ))) * u r p j := by
  have h := act_of_filter f (fun i j => W j i) (fun i j => W0 j i) g u (fun i j => by
    rw [hW]
    simp only [mul_comm (u _ _ _) (g _ _ _)]) z j
  simpa only [mul_comm (z _)] using h

lemma n_ne_zero (i : Fin n) : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Nat.pos_iff_ne_zero.1 i.pos)

lemma mul_mul_inv_n (hn : (n : ℝ) ≠ 0) (a : ℝ) : (n : ℝ) * (a * (1 / (n : ℝ))) = a := by
  calc (n : ℝ) * (a * (1 / (n : ℝ))) = a * ((n : ℝ) * (1 / (n : ℝ))) := by ring
    _ = a := by rw [mul_one_div_cancel hn, mul_one]

end TensorEngine.Programs.AttnNet
