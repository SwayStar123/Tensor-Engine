/- The fitted mean and std of one step are affine in one parameter coordinate: they are parametrised oscillations and a std jet. -/
import TensorEngine.Proofs.DyckTracking.Affine
import TensorEngine.Proofs.DyckTracking.KernelPOsc

open Set

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback

variable {k p : ℕ}

/-- A feature times an affine coordinate jet is a parametrised oscillation with the feature's weights. -/
lemma Osc.affine {V : ℝ} {d : ℕ} {b : ℕ → ℝ} {f : Row k → ℝ} (h : Osc V d b f) (κ : Fin p) (c r : ℝ) :
    POsc (V * (|c| + |r|)) d (fun _ => b) fun u a x => f u * affJ κ c r a x where
  nonneg := mul_nonneg h.nonneg (add_nonneg (abs_nonneg c) (abs_nonneg r))
  weights _ := h.weights
  mono _ := monotone_const
  meas a := (h.meas.comp measurable_fst).mul ((measurable_affJ κ c r a).comp measurable_snd)
  reg u := JReg.smul (f u) (JReg.affJ κ c r)
  growth u a x hx := by
    rw [abs_mul]
    calc |f u| * |affJ κ c r a x| ≤ (V * (1 + ‖u‖) ^ d) * (|c| + |r|) :=
          mul_le_mul (h.growth u) (abs_affJ_le κ c r a hx) (abs_nonneg _) (by have := h.nonneg; positivity)
      _ = V * (|c| + |r|) * (1 + ‖u‖) ^ d := by ring
  osc j hj u v huv a x hx := by
    rw [← sub_mul, abs_mul]
    calc |f u - f v| * |affJ κ c r a x| ≤ (V * b j * (1 + ‖(u, v)‖) ^ d) * (|c| + |r|) :=
          mul_le_mul (h.osc j hj u v huv) (abs_affJ_le κ c r a hx) (abs_nonneg _)
            (by have := h.nonneg; have := h.weights j; positivity)
      _ = V * (|c| + |r|) * b j * (1 + ‖(u, v)‖) ^ d := by ring

/-- An affine coordinate jet bounded below on the cube is a std jet. -/
lemma Std.affine {S l c r : ℝ} (κ : Fin p) (hl : 0 < l) (h0 : l ≤ c) (h1 : l ≤ c + r) (hS : |c| + |r| ≤ S) :
    Std S l (affJ κ c r) where
  low_pos := hl
  bd a x hx := (abs_affJ_le κ c r a hx).trans hS
  low x hx := le_affJ_base h0 h1 hx
  reg := JReg.affJ κ c r
  meas := measurable_affJ κ c r

end TensorEngine.DyckTracking
