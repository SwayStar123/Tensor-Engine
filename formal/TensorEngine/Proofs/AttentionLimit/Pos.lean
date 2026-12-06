/- The order of the attention program's positions and the opposite-class uses before each use of W_O (the classes
   read off `attnUse`, the order off the numbering's key), for the step-2 evaluation. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.Forms

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

section Families

variable {S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ)

/-- The order of the positions: rank first, encoding second. -/
lemma idx_lt_iff (a b : Tag S d T) :
    (numbering S d T).idx a < (numbering S d T).idx b ↔ (a.rk < b.rk ∨ (a.rk = b.rk ∧ a.enc < b.enc)) :=
  Programs.AttnNet.Numbering.ofKey_idx_lt_iff _ _ a b

/-- Before a forward output use, the opposite class consists of all earlier-block transposed uses. -/
lemma mem_oppBefore_fo {t : Fin (T + 1)} {p : Fin S} {a : Tag S d T} :
    a ∈ oppBefore (numbering S d T) (attnSpec x η dl) (Tag.fo t p) ↔ ∃ t' p', a = Tag.bo t' p' ∧ t'.val < t.val := by
  simp only [oppBefore, Finset.mem_filter, Finset.mem_univ, true_and, idx_lt_iff,
    cls_idx_opp_iff]
  cases a <;> simp [attnSpec, attnSpecWith, attnUse, Tag.rk, Tag.enc] <;> omega

/-- Before a transposed output use, the opposite class consists of forward uses through that block. -/
lemma mem_oppBefore_bo {t : Fin (T + 1)} {p : Fin S} {a : Tag S d T} :
    a ∈ oppBefore (numbering S d T) (attnSpec x η dl) (Tag.bo t p) ↔ ∃ t' p', a = Tag.fo t' p' ∧ t'.val ≤ t.val := by
  simp only [oppBefore, Finset.mem_filter, Finset.mem_univ, true_and, idx_lt_iff,
    cls_idx_opp_iff]
  cases a <;> simp [attnSpec, attnSpecWith, attnUse, Tag.rk, Tag.enc] <;> omega

/-- W_Q, W_K, W_V are never used transposed. -/
lemma oppBefore_fwd (a : Tag S d T) (h : attnUse a = some (0, false) ∨ attnUse a = some (1, false) ∨
    attnUse a = some (2, false)) : oppBefore (numbering S d T) (attnSpec x η dl) a = ∅ := by
  ext b
  simp only [oppBefore, Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false,
    cls_idx_opp_iff]
  rintro ⟨-, w, dir, ha, hb⟩
  rcases h with h | h | h <;> simp only [attnSpec, attnSpecWith] at ha <;> rw [h] at ha <;> cases ha <;> cases b <;> simp [attnSpec, attnSpecWith, attnUse] at hb

end Families

end TensorEngine.Programs.AttnNet

end
