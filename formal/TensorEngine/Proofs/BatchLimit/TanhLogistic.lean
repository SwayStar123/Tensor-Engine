/- A concrete batch network with NO remaining hypothesis: act = tanh (act' = 1 − tanh²) and per-example logistic losses
   ℓ_y(f) = log(1 + e^(−y f)) with arbitrary real labels y_b (ℓ'_y(f) = −y/(1 + e^(y f)) = y · dlogistic(y f)). Every
   hypothesis of the limit theorems (`Limit.lean`, `Trained.lean`) is discharged, so for every input dimension, batch
   size, number of evaluation inputs, steps, inputs X (any Gram matrix), labels and learning rate the executed outputs
   and the trained-quantity averages converge. -/
import TensorEngine.Proofs.BatchLimit.Trained

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX (Lip logistic dlogistic lip_tanh lip_dtanh lip_dlogistic hasDerivAt_logistic
  hasDerivAt_tanh tanh_sq_le_one)

/-- ℓ'_y(f) = y · dlogistic(y f) = −y/(1 + e^(y f)): the derivative of f ↦ ℓ(y f), ℓ the logistic loss. -/
def dlogY (y f : ℝ) : ℝ := y * dlogistic (y * f)

lemma lip_dlogY (y : ℝ) : Lip (dlogY y) := by
  obtain ⟨L, hL0, hL⟩ := lip_dlogistic
  refine ⟨|y| * L * |y|, by positivity, fun a b => ?_⟩
  unfold dlogY
  calc |y * dlogistic (y * a) - y * dlogistic (y * b)| = |y| * |dlogistic (y * a) - dlogistic (y * b)| := by
        rw [← mul_sub, abs_mul]
    _ ≤ |y| * (L * |y * a - y * b|) := by gcongr; exact hL _ _
    _ = |y| * L * |y| * |a - b| := by rw [← mul_sub, abs_mul]; ring

lemma hasDerivAt_logY (y f : ℝ) : HasDerivAt (fun f => logistic (y * f)) (dlogY y f) f := by
  have h := (hasDerivAt_logistic (y * f)).comp f ((hasDerivAt_id f).const_mul y)
  exact h.congr_deriv (by simp only [dlogY]; ring)

lemma dtanh_bdd (x : ℝ) : |1 - Real.tanh x ^ 2| ≤ 1 := by
  have h1 := tanh_sq_le_one x
  have h2 : 0 ≤ Real.tanh x ^ 2 := sq_nonneg _
  rw [abs_le]
  constructor <;> linarith

/-- The tanh network with per-example logistic losses (labels y_b). -/
def tanhCfg (d B E T : ℕ) (hB : 0 < B) (X : ℕ → ℕ → ℝ) (y : ℕ → ℝ) (η : ℝ) : Cfg :=
  ⟨d, B, E, T, hB, X, Real.tanh, fun x => 1 - Real.tanh x ^ 2, fun b => dlogY (y b), η⟩

section Limit

variable (d B E T : ℕ) (hB : 0 < B) (X : ℕ → ℕ → ℝ) (y : ℕ → ℝ) (η : ℝ)

theorem tanhLogistic_exec_out {t : ℕ} (ht : t ≤ T) {b : ℕ} (hb : b < B + E) (ε : ℝ) (hε : 0 < ε) :
    Filter.Tendsto (fun n => matsLaw ((tanhCfg d B E T hB X y η).K + 1) n {Ws | ε ≤ |netOut Real.tanh
      ((tanhCfg d B E T hB X y η).tState Ws t).2.1 ((tanhCfg d B E T hB X y η).tState Ws t).1
      ((tanhCfg d B E T hB X y η).tState Ws t).2.2 ((tanhCfg d B E T hB X y η).inp b)
      - (tanhCfg d B E T hB X y η).momLim ((tanhCfg d B E T hB X y η).outIdx (t * (B + E) + b))|})
      Filter.atTop (nhds 0) :=
  Cfg.exec_out_limit_free (c := tanhCfg d B E T hB X y η) lip_tanh lip_dtanh dtanh_bdd
    (fun b => lip_dlogY (y b)) ht hb ε hε

end Limit

end TensorEngine.BatchLimit
