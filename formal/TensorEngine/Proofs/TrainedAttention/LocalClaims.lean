/- The part of `Proofs/TrainedAttention/Local.lean` with the results that use proven claims. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.Net
import TensorEngine.Proofs.TrainedAttention.NormDet

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset

namespace TensorEngine.Rules.TrainedAttn

open Ops

/-! ### norms -/

theorem norm_local {n : ℕ} (eps : ℝ) (heps : 0 ≤ eps) (G dG x : Fin n → ℝ) (dx : Fin 4 → Fin n → ℝ)
    (γ a xl : ℝ) (hG : ∀ i, |G i| ≤ γ) (hdG : ∀ i, |dG i| ≤ a) (hxl : 0 < xl) (hx : xl ≤ meanSquare n x)
    (hpost : ∀ c, 0 < meanSquare n (fun i => x i + dx c i) + eps)
    (B : Fin 4 → ℝ) (hB : ∀ c, meanSquare n (dx c) ≤ B c) :
    meanSquare n (rmsnormGain eps G x) ≤ γ ^ 2 ∧
    ∀ c, meanSquare n (nchg eps G dG x dx c)
      ≤ 2 * γ ^ 2 * min (4 * B c / xl) 4 + (if c = 0 then 2 * a ^ 2 else 0) := by
  refine ⟨ms_rmsnormGain_le n eps heps G x γ hG, fun c => ?_⟩
  have hd : ∀ i, |(if c = 0 then dG i else 0)| ≤ (if c = 0 then a else 0) := fun i => by
    split_ifs
    · exact hdG i
    · simp
  have h := norm_change_le n eps heps G (fun j => if c = 0 then dG j else 0) x (dx c) γ (if c = 0 then a else 0) xl
    hG hd hxl hx (hpost c)
  have hmin : min (4 * meanSquare n (dx c) / xl) 4 ≤ min (4 * B c / xl) 4 :=
    min_le_min_right _ (div_le_div_of_nonneg_right (by linarith [hB c]) hxl.le)
  have hg2 := sq_nonneg γ
  unfold nchg
  refine h.trans ?_
  have : (if c = 0 then a else 0) ^ 2 * 2 = (if c = 0 then 2 * a ^ 2 else 0) := by split_ifs <;> ring
  nlinarith [mul_le_mul_of_nonneg_left hmin hg2]

end TensorEngine.Rules.TrainedAttn
