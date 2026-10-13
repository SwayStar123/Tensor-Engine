/- Sums over the pseudo-columns p = w B + a of a batch of B samples per step. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Finset.Basic
import Mathlib.Basic.Real.Basic

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

lemma col_div {t b B : ℕ} (hb : b < B) : (t * B + b) / B = t := by
  have hB : 0 < B := lt_of_le_of_lt (Nat.zero_le b) hb
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt hb, zero_add]

lemma col_mod {t b B : ℕ} (hb : b < B) : (t * B + b) % B = b := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb]

lemma sum_range_blocks (g : ℕ → ℝ) (B : ℕ) :
    ∀ t, ∑ q ∈ range (t * B), g q = ∑ w ∈ range t, ∑ a ∈ range B, g (w * B + a)
  | 0 => by simp
  | t + 1 => by
      rw [Nat.succ_mul, Finset.sum_range_add, sum_range_blocks g B t, Finset.sum_range_succ _ t]

lemma sum_fin_blocks (g : ℕ → ℝ) (B t : ℕ) :
    ∑ q : Fin (t * B), g q = ∑ w : Fin t, ∑ a : Fin B, g (w * B + a) := by
  rw [Fin.sum_univ_eq_sum_range (fun q => g q) (t * B), sum_range_blocks,
    Fin.sum_univ_eq_sum_range (fun w => ∑ a : Fin B, g (w * B + a)) t]
  refine Finset.sum_congr rfl fun w _ => ?_
  rw [Fin.sum_univ_eq_sum_range (fun a => g (w * B + a)) B]

lemma sum_fin_succ_blocks (g : ℕ → ℝ) (B t : ℕ) :
    ∑ q : Fin ((t + 1) * B), g q
      = (∑ w : Fin t, ∑ a : Fin B, g (w * B + a)) + ∑ a : Fin B, g (t * B + a) := by
  rw [Fin.sum_univ_eq_sum_range (fun q => g q) ((t + 1) * B), Nat.succ_mul, Finset.sum_range_add,
    ← Fin.sum_univ_eq_sum_range (fun q => g q) (t * B), sum_fin_blocks,
    Fin.sum_univ_eq_sum_range (fun a => g (t * B + a)) B]

end TensorEngine.Programs.GenX.MuonBatch
