/- The T-step program is T executed SGD steps (part 1): the outer-product form of the weights after t steps, and
   what the executed forward and backward passes compute at step t given that form.

   Executed training: weights start at the program's arrays (W_Q, W_K, W_V, W_O = the four matrices, v = the G-var
   `rd`), token representations H_p = Σ_c x_pc u_c from the G-vars `emb c`; `exSt t` is the state after t SGD
   steps (`nStep`, learning rate η n). Invariant at step t (`Inv t`): v_t is the form `rdF`; every weight matrix is
   its initial value minus η Σ_(r<t,p') g ⊗ in / √n with the scaled backward signal g and the input in of event
   (r, p') (`gQ`, `gK`, `gV` with the inputs H_p' for W_Q, W_K, W_V; `gy` with the inputs A_rp' for W_O). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.Exec1

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

open GenX

variable {S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) {n : ℕ}
  (Ws : Idx (nMat (numbering S d T) 4) n → ℝ)

/-- The forms of block t at the program's moments. -/
abbrev sdA (t : Fin (T + 1)) : Loc S d T := sdF η dl (mtA x η dl Ws) t

/-! ### Outer-product weights -/

section Outer

variable {k : ℕ}

lemma swap3 (f : Fin n → Fin k → Fin S → ℝ) : ∑ j, ∑ r, ∑ p, f j r p = ∑ r, ∑ p, ∑ j, f j r p := by
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun r _ => Finset.sum_comm

lemma inv_sqrt_sq (n : ℕ) : 1 / Real.sqrt n * (1 / Real.sqrt n) = 1 / (n : ℝ) := by
  rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt (Nat.cast_nonneg _)]

/-- A matrix of outer-product form acts on z as the initial matrix minus the events' contributions (W z/√n). -/
lemma act_of_outer (η : ℝ) (W W0 : Fin n → Fin n → ℝ) (u g : Fin k → Fin S → Fin n → ℝ)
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

/-- The transposed action (zᵀ W/√n). -/
lemma actT_of_outer (η : ℝ) (W W0 : Fin n → Fin n → ℝ) (u g : Fin k → Fin S → Fin n → ℝ)
    (hW : ∀ i j, W i j = W0 i j - η * ∑ r, ∑ p, g r p i * u r p j * (1 / Real.sqrt n)) (z : Fin n → ℝ) (j : Fin n) :
    (∑ l, z l * W l j) * (1 / Real.sqrt n)
      = (∑ l, z l * W0 l j) * (1 / Real.sqrt n)
        - η * ∑ r, ∑ p, ((∑ l, g r p l * z l) * (1 / (n : ℝ))) * u r p j := by
  have e1 : ∑ l, z l * W l j = ∑ l, z l * W0 l j
      - η * (1 / Real.sqrt n) * ∑ r, ∑ p, u r p j * (∑ l, g r p l * z l) := by
    have h1 : ∑ l, z l * W l j = ∑ l, z l * W0 l j
        - ∑ l, ∑ r, ∑ p, η * (1 / Real.sqrt n) * (u r p j * (g r p l * z l)) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun l _ => ?_
      rw [hW, mul_sub, Finset.mul_sum, Finset.mul_sum]
      congr 1
      refine Finset.sum_congr rfl fun r _ => ?_
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun p _ => ?_
      ring
    rw [h1, swap3 (fun l r p => η * (1 / Real.sqrt n) * (u r p j * (g r p l * z l)))]
    congr 1
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [Finset.mul_sum, Finset.mul_sum]
  rw [e1]
  have hrr := inv_sqrt_sq n
  have e2 : (∑ l, z l * W0 l j - η * (1 / Real.sqrt n) * ∑ r, ∑ p, u r p j * (∑ l, g r p l * z l))
      * (1 / Real.sqrt n)
      = (∑ l, z l * W0 l j) * (1 / Real.sqrt n)
        - η * (1 / Real.sqrt n * (1 / Real.sqrt n)) * ∑ r, ∑ p, u r p j * (∑ l, g r p l * z l) := by ring
  rw [e2, hrr]
  congr 1
  rw [Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun p _ => ?_
  ring

end Outer

end TensorEngine.Programs.AttnNet
