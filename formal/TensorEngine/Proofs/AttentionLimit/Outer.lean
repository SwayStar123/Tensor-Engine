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

/-- A matrix of outer-product form acts on z as the initial matrix minus the events' contributions (W z/√n). -/
private lemma act_of_outer (η : ℝ) (W W0 : Fin n → Fin n → ℝ) (u g : Fin k → Fin S → Fin n → ℝ)
    (hW : ∀ i j, W i j = W0 i j - η * ∑ r, ∑ p, g r p i * u r p j * (1 / Real.sqrt n)) (z : Fin n → ℝ) (i : Fin n) :
    (∑ j, W i j * z j) * (1 / Real.sqrt n)
      = (∑ j, W0 i j * z j) * (1 / Real.sqrt n)
        - η * ∑ r, ∑ p, ((∑ j, u r p j * z j) * (1 / (n : ℝ))) * g r p i := by
  have e1 : ∑ j, W i j * z j = ∑ j, W0 i j * z j
      - η * (1 / Real.sqrt n) * ∑ r, ∑ p, g r p i * (∑ j, u r p j * z j) := by
    have h1 : ∑ j, W i j * z j = ∑ j, W0 i j * z j
        - ∑ j, ∑ r, ∑ p, η * (1 / Real.sqrt n) * (g r p i * (u r p j * z j)) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [hW, sub_mul, Finset.mul_sum, Finset.sum_mul]
      congr 1
      refine Finset.sum_congr rfl fun r _ => ?_
      rw [Finset.mul_sum, Finset.sum_mul]
      refine Finset.sum_congr rfl fun p _ => ?_
      ring
    rw [h1, swap3 (fun j r p => η * (1 / Real.sqrt n) * (g r p i * (u r p j * z j)))]
    congr 1
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [Finset.mul_sum, Finset.mul_sum]
  rw [e1]
  have hrr := inv_sqrt_sq n
  have e2 : (∑ j, W0 i j * z j - η * (1 / Real.sqrt n) * ∑ r, ∑ p, g r p i * (∑ j, u r p j * z j))
      * (1 / Real.sqrt n)
      = (∑ j, W0 i j * z j) * (1 / Real.sqrt n)
        - η * (1 / Real.sqrt n * (1 / Real.sqrt n)) * ∑ r, ∑ p, g r p i * (∑ j, u r p j * z j) := by ring
  rw [e2, hrr]
  congr 1
  rw [Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  ring

end Outer

variable {t : ℕ}

lemma act_of_filter (f : LinearFilter) (W W0 : Fin n → Fin n → ℝ)
    (u g : Fin t → Fin S → Fin n → ℝ)
    (hW : ∀ i j, W i j = f.base t * W0 i j
      - ∑ r, f.weight t r * ∑ p, g r p i * u r p j * (1 / Real.sqrt n))
    (z : Fin n → ℝ) (i : Fin n) :
    (∑ j, W i j * z j) * (1 / Real.sqrt n)
      = f.base t * ((∑ j, W0 i j * z j) * (1 / Real.sqrt n))
        - ∑ r, f.weight t r * ∑ p, ((∑ j, u r p j * z j) * (1 / (n : ℝ))) * g r p i := by
  have h := act_of_outer 1 W (fun i j => f.base t * W0 i j) u
    (fun r p j => f.weight t r * g r p j) (fun i j => by
      simp only [one_mul, hW, Finset.mul_sum]
      congr 1
      refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun p _ => ?_
      ring) z i
  simp only [one_mul] at h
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
      - ∑ r, f.weight t r * ∑ p, g r p i * u r p j * (1 / Real.sqrt n))
    (z : Fin n → ℝ) (j : Fin n) :
    (∑ i, z i * W i j) * (1 / Real.sqrt n)
      = f.base t * ((∑ i, z i * W0 i j) * (1 / Real.sqrt n))
        - ∑ r, f.weight t r * ∑ p, ((∑ i, g r p i * z i) * (1 / (n : ℝ))) * u r p j := by
  have h := act_of_filter f (fun i j => W j i) (fun i j => W0 j i) g u (fun i j => by
    rw [hW]
    simp only [mul_comm (u _ _ _) (g _ _ _)]) z j
  simpa only [mul_comm (z _)] using h

lemma n_ne_zero (i : Fin n) : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Nat.pos_iff_ne_zero.1 i.pos)

lemma mul_mul_inv_n (hn : (n : ℝ) ≠ 0) (a : ℝ) : (n : ℝ) * (a * (1 / (n : ℝ))) = a := by
  calc (n : ℝ) * (a * (1 / (n : ℝ))) = a * ((n : ℝ) * (1 / (n : ℝ))) := by ring
    _ = a := by rw [mul_one_div_cancel hn, mul_one]

/-- View one matrix coordinate as a filter of the rescaled history. -/
theorem scaled_mat (u : LinearFilter) (t : ℕ) (W : Fin n → Fin n → ℝ)
    (G : Fin (t + 1) → Fin n → Fin n → ℝ) (i j : Fin n) :
    u.mat n t W G i j = u.ent t (W i j) (fun r => G r i j * (1 / Real.sqrt n)) := by
  simp only [LinearFilter.mat, LinearFilter.ent, div_eq_mul_inv, one_mul, Finset.sum_mul, mul_assoc]

end TensorEngine.Programs.AttnNet
