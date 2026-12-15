/- P479 Lemma 2* (C): the hat oscillation class. Tests of the not-yet-integrated hats and of the row, with each hat
   differentiated at most once (a mask), and coordinate oscillations in the row slots only. -/
import TensorEngine.Proofs.DyckTracking.Kernel

open MeasureTheory

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback

variable {H k p : ℕ} {A : ℝ} {w : ℕ → ℝ} {D : Finset (Fin H) → Row H → Row k → ℝ}

/-- Masks `α` of hat derivatives of a test `D α x z` of the hats `x` and the row `z`: measurable, polynomially bounded,
`D (insert i α)` is the derivative of `D α` in the hat `i ∉ α`, and the row slots oscillate with weights `w`. -/
structure HOsc (A : ℝ) (p : ℕ) (w : ℕ → ℝ) (D : Finset (Fin H) → Row H → Row k → ℝ) : Prop where
  nonneg : 0 ≤ A
  weights : ∀ i, 0 ≤ w i
  meas : ∀ α, Measurable fun x : Row H × Row k => D α x.1 x.2
  deriv : ∀ α i, i ∉ α → ∀ x z,
    HasDerivAt (fun t => D α (Function.update x i t) z) (D (insert i α) x z) (x i)
  growth : ∀ α x z, |D α x z| ≤ A * (1 + ‖x‖ + ‖z‖)^p
  osc : ∀ α, ∀ j < k, ∀ x z z', apart j z z' →
    |D α x z - D α x z'| ≤ A * w j * (1 + ‖x‖ + ‖(z, z')‖)^p

/-- A row test is a hat test with no hat dependence. -/
def Osc.toHOsc (f : Row k → ℝ) : Finset (Fin H) → Row H → Row k → ℝ :=
  fun α _ z => if α = ∅ then f z else 0

lemma Osc.hOsc {f : Row k → ℝ} (hf : Osc A p w f) : HOsc A p w (Osc.toHOsc (H := H) f) where
  nonneg := hf.nonneg
  weights := hf.weights
  meas α := by
    unfold Osc.toHOsc
    split_ifs
    exacts [hf.meas.comp measurable_snd, measurable_const]
  deriv α i hi x z := by
    have h : insert i α ≠ ∅ := Finset.insert_ne_empty i α
    simp only [Osc.toHOsc, h, ite_false]
    exact hasDerivAt_const _ _
  growth α x z := by
    unfold Osc.toHOsc
    split_ifs
    · exact (hf.growth z).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
        (by linarith [norm_nonneg x]) _) hf.nonneg)
    · simpa using mul_nonneg hf.nonneg (by positivity)
  osc α j hj x z z' hz := by
    unfold Osc.toHOsc
    split_ifs
    · refine (hf.osc j hj z z' hz).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
        (by linarith [norm_nonneg x]) _) (mul_nonneg hf.nonneg (hf.weights j)))
    · simpa using mul_nonneg (mul_nonneg hf.nonneg (hf.weights j)) (by positivity)

lemma HOsc.relax {A' : ℝ} (hD : HOsc A p w D) (hA : A ≤ A') : HOsc A' p w D where
  nonneg := hD.nonneg.trans hA
  weights := hD.weights
  meas := hD.meas
  deriv := hD.deriv
  growth α x z := (hD.growth α x z).trans (mul_le_mul_of_nonneg_right hA (by positivity))
  osc α j hj x z z' hz := (hD.osc α j hj x z z' hz).trans
    (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hA (hD.weights j)) (by positivity))

end TensorEngine.DyckTracking
