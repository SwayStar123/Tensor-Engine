/- The RMS norm with a per-coordinate gain, deterministically (one realisation): its output's mean square is at most the
   gain bound squared, and its change when the input moves by dh and the gain by dG is at most
   2 γ² min(4 ms(dh) / xl, 4) + 2 a² (relative and saturated readings of the model's norm delta) whenever the input's
   mean square is at least xl > 0 (the base-point lower bound the trained theorems put on their event). -/
import TensorEngine.Proofs.NormLip
import TensorEngine.Proofs.TrainedAttention.Det
import TensorEngine.Proofs.TrainedDeep.Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset

namespace TensorEngine.Rules.TrainedAttn

open Ops

/-- The norm's output with a gain bounded by γ has mean square at most γ². -/
theorem ms_rmsnormGain_le (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (G x : Fin n → ℝ) (γ : ℝ) (hG : ∀ i, |G i| ≤ γ) :
    meanSquare n (rmsnormGain eps G x) ≤ γ ^ 2 := by
  have e : rmsnormGain eps G x = fun i => rmsnorm eps x i * G i := rfl
  rw [e]
  calc meanSquare n (fun i => rmsnorm eps x i * G i) ≤ γ ^ 2 * meanSquare n (rmsnorm eps x) :=
        ms_mul_le n _ G γ hG
    _ ≤ γ ^ 2 * 1 := mul_le_mul_of_nonneg_left (TrainedDeep.ms_rmsnorm_le n eps heps x) (sq_nonneg γ)
    _ = γ ^ 2 := mul_one _

/-- The norm change is bounded by the relative and saturated input changes and a separate entrywise gain-step cap.
    The base moment is at least xl > 0 and the changed divisor must be positive, which can fail at zero epsilon. -/
theorem norm_change_le (n : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (G dG h dh : Fin n → ℝ) (γ a xl : ℝ)
    (hG : ∀ i, |G i| ≤ γ) (hdG : ∀ i, |dG i| ≤ a) (hxl : 0 < xl) (hh : xl ≤ meanSquare n h)
    (hpost : 0 < meanSquare n (fun i => h i + dh i) + eps) :
    meanSquare n (fun i => rmsnormGain eps (fun j => G j + dG j) (fun j => h j + dh j) i - rmsnormGain eps G h i)
      ≤ 2 * γ ^ 2 * min (4 * meanSquare n dh / xl) 4 + 2 * a ^ 2 := by
  set r' := rmsnorm eps (fun j => h j + dh j)
  set r := rmsnorm eps h
  have e : (fun i => rmsnormGain eps (fun j => G j + dG j) (fun j => h j + dh j) i - rmsnormGain eps G h i)
      = fun i => (r' i - r i) * G i + r' i * dG i := by
    funext i; simp only [rmsnormGain, r', r]; ring
  rw [e]
  have h1 := ms_add2 n (fun i => (r' i - r i) * G i) (fun i => r' i * dG i)
  have h2 : meanSquare n (fun i => (r' i - r i) * G i) ≤ γ ^ 2 * meanSquare n (fun i => r' i - r i) :=
    ms_mul_le n _ G γ hG
  have h3 : meanSquare n (fun i => r' i * dG i) ≤ a ^ 2 * meanSquare n r' := ms_mul_le n _ dG a hdG
  have h4 : meanSquare n r' ≤ 1 := TrainedDeep.ms_rmsnorm_le n eps heps _
  have hrel : meanSquare n (fun i => r' i - r i) ≤ 4 * meanSquare n dh / xl := by
    have hv : 0 < meanSquare n h + eps := by linarith
    have := rmsnorm_change_le n eps heps (fun j => h j + dh j) h hpost hv
    have ed : (fun i => (h i + dh i) - h i) = dh := by funext i; ring
    simp only [ed] at this
    refine this.trans ?_
    apply div_le_div_of_nonneg_left (by positivity [meanSquare_nonneg n dh]) hxl (by linarith)
  have hsat : meanSquare n (fun i => r' i - r i) ≤ 4 := by
    have := ms_sub n r' r
    have h5 : meanSquare n r ≤ 1 := TrainedDeep.ms_rmsnorm_le n eps heps _
    linarith
  have hmin : meanSquare n (fun i => r' i - r i) ≤ min (4 * meanSquare n dh / xl) 4 := le_min hrel hsat
  have ha2 : 0 ≤ a ^ 2 := sq_nonneg a
  have hg2 : 0 ≤ γ ^ 2 := sq_nonneg γ
  calc meanSquare n (fun i => (r' i - r i) * G i + r' i * dG i)
      ≤ 2 * (meanSquare n (fun i => (r' i - r i) * G i) + meanSquare n (fun i => r' i * dG i)) := h1
    _ ≤ 2 * (γ ^ 2 * min (4 * meanSquare n dh / xl) 4 + a ^ 2 * 1) := by
        have := mul_le_mul_of_nonneg_left hmin hg2
        have := mul_le_mul_of_nonneg_left h4 ha2
        linarith
    _ = 2 * γ ^ 2 * min (4 * meanSquare n dh / xl) 4 + 2 * a ^ 2 := by ring

end TensorEngine.Rules.TrainedAttn
