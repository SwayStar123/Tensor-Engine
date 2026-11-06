import TensorEngine.Proofs.SinkhornSensitivity.Executed
import TensorEngine.Proofs.StreamMix


open scoped BigOperators
/-! Bounds for the initial executed Sinkhorn column divisor. -/

namespace TensorEngine.SinkhornSensitivity
variable {n : ℕ}

/-- The initial executed column divisor has log-oscillation at most `2H`. -/
theorem sinkhorn_initial_divisor_osc (hn : 1 ≤ n) (ε H : ℝ)
    (Z : Fin n → Fin n → ℝ) (hε0 : 0 < ε) (hε1 : ε < 1)
    (hZ : ∀ i j, |Z i j| ≤ H) :
    ∀ j l,
      |Real.log ((∑ i, Ops.sinkhornSoftmax ε Z i j) + ε) -
       Real.log ((∑ i, Ops.sinkhornSoftmax ε Z i l) + ε)| ≤ 2 * H := by
  intro j l
  have hH : 0 ≤ H := by
    have := hZ ⟨0, hn⟩ j
    linarith [abs_nonneg (Z ⟨0, hn⟩ j)]
  have hR : 1 ≤ Real.exp (2 * H) := Real.one_le_exp (by linarith)
  let dj := (∑ i, Ops.sinkhornSoftmax ε Z i j) + ε
  let dl := (∑ i, Ops.sinkhornSoftmax ε Z i l) + ε
  have hdj : 0 < dj := by
    dsimp [dj]
    have hp : 0 < ∑ i, Ops.sinkhornSoftmax ε Z i j :=
      Finset.sum_pos (fun i _ => by
        simp only [Ops.sinkhornSoftmax]
        exact add_pos_of_pos_of_nonneg (by
          simp only [Ops.softmaxRow, Ops.exp_real, Ops.sumFin_eq_sum]
          exact div_pos (Real.exp_pos _) (Finset.sum_pos (fun _ _ => Real.exp_pos _)
            ⟨j, Finset.mem_univ j⟩)) hε0.le) ⟨⟨0, hn⟩, Finset.mem_univ _⟩
    linarith
  have hdl : 0 < dl := by
    dsimp [dl]
    have hp : 0 < ∑ i, Ops.sinkhornSoftmax ε Z i l :=
      Finset.sum_pos (fun i _ => by
        simp only [Ops.sinkhornSoftmax]
        exact add_pos_of_pos_of_nonneg (by
          simp only [Ops.softmaxRow, Ops.exp_real, Ops.sumFin_eq_sum]
          exact div_pos (Real.exp_pos _) (Finset.sum_pos (fun _ _ => Real.exp_pos _)
            ⟨l, Finset.mem_univ l⟩)) hε0.le) ⟨⟨0, hn⟩, Finset.mem_univ _⟩
    linarith
  have hjl : dj ≤ Real.exp (2 * H) * dl := by
    dsimp [dj, dl]
    have hs := Finset.sum_le_sum (s := Finset.univ) (fun i _ =>
      TensorEngine.sinkhornSoftmax_row_ratio ε H Z hε0.le hZ i l j)
    rw [← Finset.mul_sum] at hs
    nlinarith
  have hlj : dl ≤ Real.exp (2 * H) * dj := by
    dsimp [dj, dl]
    have hs := Finset.sum_le_sum (s := Finset.univ) (fun i _ =>
      TensorEngine.sinkhornSoftmax_row_ratio ε H Z hε0.le hZ i j l)
    rw [← Finset.mul_sum] at hs
    nlinarith
  rw [abs_le]
  constructor
  · have hlog := Real.strictMonoOn_log.monotoneOn hdl
      (mul_pos (Real.exp_pos _) hdj) hlj
    rw [Real.log_mul (Real.exp_ne_zero _) hdj.ne', Real.log_exp] at hlog
    have hd : Real.log dl - Real.log dj ≤ 2 * H := sub_le_iff_le_add.mpr hlog
    simpa [dj, dl] using neg_le_neg hd
  · have hlog := Real.strictMonoOn_log.monotoneOn hdj
      (mul_pos (Real.exp_pos _) hdl) hjl
    rw [Real.log_mul (Real.exp_ne_zero _) hdl.ne', Real.log_exp] at hlog
    have hd : Real.log dj - Real.log dl ≤ 2 * H := sub_le_iff_le_add.mpr hlog
    simpa [dj, dl] using hd

end TensorEngine.SinkhornSensitivity
