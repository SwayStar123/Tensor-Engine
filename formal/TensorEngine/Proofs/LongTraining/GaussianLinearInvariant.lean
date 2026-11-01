import TensorEngine.Proofs.LongTraining.GaussianLinearStep

/-! A width-independent invariant region for small-target squared-loss training. -/

noncomputable section

namespace TensorEngine.LongTraining.GaussianLinear

open TensorEngine.Programs.Stab

structure Invariant {n : ℕ} (R y : ℝ) (s : State n) : Prop where
  residual : |out s - y| ≤ R
  u_lower : 3 / 4 - 576 * (R - |out s - y|) ≤ rms s.u
  u_upper : rms s.u ≤ 5 / 4 + 576 * (R - |out s - y|)
  v_lower : 3 / 4 - 576 * (R - |out s - y|) ≤ rms s.v
  v_upper : rms s.v ≤ 5 / 4 + 576 * (R - |out s - y|)
  matrix : OpNormLe s.A (8 + 128 * (R - |out s - y|))

lemma invariant_region {n : ℕ} {R y : ℝ} {s : State n}
    (hR : R ≤ 1 / 10000) (h : Invariant R y s) : Region s := by
  have hr := abs_nonneg (out s - y)
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · linarith [h.u_lower]
  · linarith [h.u_upper]
  · linarith [h.v_lower]
  · linarith [h.v_upper]
  · exact opNormLe_mono (by linarith [h.residual]) (by linarith) h.matrix

lemma invariant_step {n : ℕ} (hn : 0 < n) {R y η : ℝ} {s : State n}
    (hR : R ≤ 1 / 10000) (hη : 0 < η) (hη' : η ≤ 1 / 1000) (h : Invariant R y s) :
    Invariant R y (step y η s) := by
  have hregion := invariant_region hR h
  have hcontract := residual_contraction hη hη' hregion (h.residual.trans hR)
  have hr0 := abs_nonneg (out s - y)
  have hr1 := abs_nonneg (out (step y η s) - y)
  have hdecrease : |out (step y η s) - y| ≤ |out s - y| := by nlinarith
  have hbudget : η * |out s - y| ≤ 32 * (|out s - y| - |out (step y η s) - y|) := by nlinarith
  have hAu := rms_mv_le (by norm_num : (0 : ℝ) ≤ 9) hregion.2.2.2.2 s.u
  have hAv := rms_mv_le (by norm_num : (0 : ℝ) ≤ 9)
    (opNormLe_transpose hregion.2.2.2.2) s.v
  change rms (mv (tr s.A) s.v) ≤ 9 * rms s.v at hAv
  have hc : |-η * (out s - y)| = η * |out s - y| := by
    rw [abs_mul, abs_neg, abs_of_pos hη]
  have hu : |rms (step y η s).u - rms s.u| ≤ 18 * η * |out s - y| := by
    have hd := rms_add_smul_sub s.u (mv (tr s.A) s.v) (-η * (out s - y))
    rw [hc] at hd
    change |rms (step y η s).u - rms s.u| ≤ _ at hd
    have hmul := mul_le_mul_of_nonneg_left (hAv.trans (by nlinarith [hregion.2.2.2.1] : 9 * rms s.v ≤ 18))
      (mul_nonneg hη.le hr0)
    nlinarith
  have hv : |rms (step y η s).v - rms s.v| ≤ 18 * η * |out s - y| := by
    have hd := rms_add_smul_sub s.v (mv s.A s.u) (-η * (out s - y))
    rw [hc] at hd
    change |rms (step y η s).v - rms s.v| ≤ _ at hd
    have hmul := mul_le_mul_of_nonneg_left (hAu.trans (by nlinarith [hregion.2.1] : 9 * rms s.u ≤ 18))
      (mul_nonneg hη.le hr0)
    nlinarith
  have hmatrix := opNormLe_add_outer hn (by linarith [h.residual] : 0 ≤ 8 + 128 * (R - |out s - y|))
    h.matrix (-η * (out s - y)) s.v s.u
  rw [hc] at hmatrix
  have hmatinc : η * |out s - y| * rms s.v * rms s.u ≤ 4 * η * |out s - y| := by
    have huv : rms s.v * rms s.u ≤ 4 := by
      nlinarith [hregion.2.1, hregion.2.2.2.1, rms_nonneg s.u, rms_nonneg s.v]
    nlinarith [mul_le_mul_of_nonneg_left huv (mul_nonneg hη.le hr0)]
  constructor
  · exact hdecrease.trans h.residual
  · have hh := (abs_le.mp hu).1
    linarith [h.u_lower]
  · have hh := (abs_le.mp hu).2
    linarith [h.u_upper]
  · have hh := (abs_le.mp hv).1
    linarith [h.v_lower]
  · have hh := (abs_le.mp hv).2
    linarith [h.v_upper]
  · exact opNormLe_mono (by nlinarith [h.residual, mul_nonneg (mul_nonneg hη.le hr0) (mul_nonneg (rms_nonneg s.v) (rms_nonneg s.u))])
      (by linarith) hmatrix

def trajectory {n : ℕ} (y η : ℝ) (s : State n) : ℕ → State n
  | 0 => s
  | t + 1 => step y η (trajectory y η s t)

lemma invariant_initial {n : ℕ} {y : ℝ} {s : State n}
    (hu : 9 / 16 ≤ ms s.u ∧ ms s.u ≤ 25 / 16)
    (hv : 9 / 16 ≤ ms s.v ∧ ms s.v ≤ 25 / 16) (hA : OpNormLe s.A 8) :
    Invariant |out s - y| y s := by
  have hru := rms_sq s.u
  have hrv := rms_sq s.v
  have hru0 := rms_nonneg s.u
  have hrv0 := rms_nonneg s.v
  constructor
  · exact le_rfl
  · simp only [sub_self, mul_zero, sub_zero]; nlinarith [hu.1]
  · simp only [sub_self, mul_zero, add_zero]; nlinarith [hu.2]
  · simp only [sub_self, mul_zero, sub_zero]; nlinarith [hv.1]
  · simp only [sub_self, mul_zero, add_zero]; nlinarith [hv.2]
  · simpa using hA

theorem trajectory_invariant {n : ℕ} (hn : 0 < n) {y η : ℝ} {s : State n}
    (hη : 0 < η) (hη' : η ≤ 1 / 1000)
    (hu : 9 / 16 ≤ ms s.u ∧ ms s.u ≤ 25 / 16)
    (hv : 9 / 16 ≤ ms s.v ∧ ms s.v ≤ 25 / 16)
    (hA : OpNormLe s.A 8) (hr : |out s - y| ≤ 1 / 10000) (t : ℕ) :
    Invariant |out s - y| y (trajectory y η s t) := by
  induction t with
  | zero => exact invariant_initial hu hv hA
  | succ t ih => exact invariant_step hn hr hη hη' ih

/-- One event at initialization guarantees output-residual contraction at every step. -/
theorem trajectory_residual_contraction {n : ℕ} (hn : 0 < n) {y η : ℝ} {s : State n}
    (hη : 0 < η) (hη' : η ≤ 1 / 1000)
    (hu : 9 / 16 ≤ ms s.u ∧ ms s.u ≤ 25 / 16)
    (hv : 9 / 16 ≤ ms s.v ∧ ms s.v ≤ 25 / 16)
    (hA : OpNormLe s.A 8) (hr : |out s - y| ≤ 1 / 10000) (t : ℕ) :
    |out (trajectory y η s (t + 1)) - y| ≤ (1 - η / 32) * |out (trajectory y η s t) - y| := by
  have hi := trajectory_invariant hn hη hη' hu hv hA hr t
  exact residual_contraction hη hη' (invariant_region hr hi) (hi.residual.trans hr)

/-- Full-matrix nonlinear parameter training has a uniform geometric output tail on this initial event. -/
theorem trajectory_residual_bound {n : ℕ} (hn : 0 < n) {y η : ℝ} {s : State n}
    (hη : 0 < η) (hη' : η ≤ 1 / 1000)
    (hu : 9 / 16 ≤ ms s.u ∧ ms s.u ≤ 25 / 16)
    (hv : 9 / 16 ≤ ms s.v ∧ ms s.v ≤ 25 / 16)
    (hA : OpNormLe s.A 8) (hr : |out s - y| ≤ 1 / 10000) (t : ℕ) :
    |out (trajectory y η s t) - y| ≤ (1 - η / 32) ^ t * |out s - y| := by
  have hq : 0 ≤ 1 - η / 32 := by linarith
  induction t with
  | zero => simp [trajectory]
  | succ t ih =>
    have hc := trajectory_residual_contraction hn hη hη' hu hv hA hr t
    change |out (step y η (trajectory y η s t)) - y| ≤ _
    refine hc.trans ?_
    calc
      _ ≤ (1 - η / 32) * ((1 - η / 32) ^ t * |out s - y|) := mul_le_mul_of_nonneg_left ih hq
      _ = _ := by rw [pow_succ]; ring

#print axioms trajectory_residual_bound
#print axioms trajectory_residual_contraction

end TensorEngine.LongTraining.GaussianLinear
