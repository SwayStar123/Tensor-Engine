/- The exact readout recurrence in the constant-feature executed MLP subfamily. -/
import TensorEngine.Proofs.Programs.General.X.MlpTDefs

open Finset

noncomputable section

namespace TensorEngine.LongTraining

open Programs.GenX

/-- The actual executed network output for a constant activation; the readout still trains. -/
def constantOut (c : ℝ) (dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) {n : ℕ}
    (Ws : Programs.Idx (tK T + 1) n → ℝ) (t : ℕ) : ℝ :=
  netOut (fun _ => c) (tState (fun _ => c) dact dl η T Ws t).2.1
    (tState (fun _ => c) dact dl η T Ws t).1
    (tState (fun _ => c) dact dl η T Ws t).2.2 ![1, 0]

lemma netOut_constant (c : ℝ) {n : ℕ} (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) :
    netOut (fun _ => c) W U v x = (∑ i, v i * c) / n := by
  simp [netOut, Ops.linear_apply, div_eq_mul_inv]

lemma netOut_constant_step (c : ℝ) (dact dl : ℝ → ℝ) (η : ℝ) {n : ℕ} (hn : 0 < n)
    (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) :
    netOut (fun _ => c) (netStepW (fun _ => c) dact dl η W U v x)
      (netStepU (fun _ => c) dact dl η W U v x) (netStepV (fun _ => c) dl η W U v x) x =
        netOut (fun _ => c) W U v x - η * c ^ 2 * dl (netOut (fun _ => c) W U v x) := by
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  rw [netOut_constant]
  simp only [netStepV, netGradV, sub_mul, Finset.sum_sub_distrib, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [netOut_constant]
  field_simp
  simp only [mul_comm]

/-- No assumed rate: the exact executed readout update at every width and weight value. -/
theorem constantOut_step (c : ℝ) (dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) {n : ℕ}
    (hn : 0 < n) (Ws : Programs.Idx (tK T + 1) n → ℝ) (t : ℕ) :
    constantOut c dact dl η T Ws (t + 1) =
      constantOut c dact dl η T Ws t - η * c ^ 2 * dl (constantOut c dact dl η T Ws t) := by
  unfold constantOut
  rw [tState]
  exact netOut_constant_step c dact dl η hn _ _ _ _

/-- A constant loss gradient creates linear drift in the actual trained output. -/
theorem constantOut_constant_loss (c g : ℝ) (dact : ℝ → ℝ) (η : ℝ) (T : ℕ) {n : ℕ}
    (hn : 0 < n) (Ws : Programs.Idx (tK T + 1) n → ℝ) (t : ℕ) :
    constantOut c dact (fun _ => g) η T Ws t =
      constantOut c dact (fun _ => g) η T Ws 0 - t * η * c ^ 2 * g := by
  induction t with
  | zero => simp
  | succ t ih =>
    rw [constantOut_step c dact (fun _ => g) η T hn Ws t, ih]
    push_cast
    ring

#print axioms constantOut_step

end TensorEngine.LongTraining
