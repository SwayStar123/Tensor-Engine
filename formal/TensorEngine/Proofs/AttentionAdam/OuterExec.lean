/- Exact algebra for an entrywise Adam update whose gradient is a sum of position-wise outer products. -/
import TensorEngine.Proofs.Programs.Adam.Defs

open Finset

namespace TensorEngine.Programs.AttentionAdam

/-- The gradient history of one matrix entry for a rank-`S` gradient at every step. -/
def gradHist {S t m n : ℕ} (left : Fin t → Fin S → Fin m → ℝ)
    (right : Fin t → Fin S → Fin n → ℝ) (i : Fin m) (j : Fin n) : Fin t → ℝ :=
  fun r => ∑ p, left r p i * right r p j

/-- Sum of the shipped Adam directions through step `t`. -/
noncomputable def directions (c : AdamMlp.Cfg) {S t m n : ℕ} (left : Fin t → Fin S → Fin m → ℝ)
    (right : Fin t → Fin S → Fin n → ℝ) (i : Fin m) (j : Fin n) : ℝ :=
  ∑ s : Fin t, AdamMlp.adS c (gradHist (fun r p => left (Fin.castLE (Nat.succ_le_iff.mpr s.isLt) r) p)
    (fun r p => right (Fin.castLE (Nat.succ_le_iff.mpr s.isLt) r) p) i j)

/-- Matrix after `t` entrywise Adam steps, written directly from its rank-`S` gradient histories. -/
noncomputable def trained (c : AdamMlp.Cfg) {S t m n : ℕ} (W₀ : Fin m → Fin n → ℝ)
    (left : Fin t → Fin S → Fin m → ℝ) (right : Fin t → Fin S → Fin n → ℝ)
    (lr : ℝ) : Fin m → Fin n → ℝ :=
  fun i j => W₀ i j - lr * directions c left right i j

/-- Applying the trained matrix is exactly a finite-width outer average over the two rows and their `S`-tuple
gradient history. This is the algebraic event needed by an attention GenX execution program. -/
theorem linear_trained {S t m n : ℕ} (c : AdamMlp.Cfg) (W₀ : Fin m → Fin n → ℝ)
    (left : Fin t → Fin S → Fin m → ℝ) (right : Fin t → Fin S → Fin n → ℝ)
    (lr scale : ℝ) (x : Fin n → ℝ) (i : Fin m) :
    Ops.linear scale (trained c W₀ left right lr) x i =
      Ops.linear scale W₀ x i - scale * lr * ∑ j, directions c left right i j * x j := by
  simp only [Ops.linear_apply, trained]
  rw [show (∑ j, (W₀ i j - lr * directions c left right i j) * x j) =
      ∑ j, W₀ i j * x j - lr * ∑ j, directions c left right i j * x j by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring]
  ring

/-- The analogous exact event for a transposed use of the same trained matrix. -/
theorem linearT_trained {S t m n : ℕ} (c : AdamMlp.Cfg) (W₀ : Fin m → Fin n → ℝ)
    (left : Fin t → Fin S → Fin m → ℝ) (right : Fin t → Fin S → Fin n → ℝ)
    (lr scale : ℝ) (x : Fin m → ℝ) (j : Fin n) :
    Ops.linearT scale (trained c W₀ left right lr) x j =
      Ops.linearT scale W₀ x j - scale * lr * ∑ i, directions c left right i j * x i := by
  simp only [Ops.linearT_apply, trained]
  rw [show (∑ i, x i * (W₀ i j - lr * directions c left right i j)) =
      ∑ i, x i * W₀ i j - lr * ∑ i, directions c left right i j * x i by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring]
  ring

end TensorEngine.Programs.AttentionAdam
