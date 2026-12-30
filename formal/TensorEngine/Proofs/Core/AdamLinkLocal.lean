/- The full tensor is needed only on the current example and growing
   row. Establish the exact valid reads before translating to padded
   panel addresses (no assumption that junk slots have a given value). -/
import TensorEngine.Proofs.Core.AdamLinkEval

noncomputable section

namespace TensorEngine.Core.AdamCompile.Link

open Programs.AdamNet.LocalHead

private lemma small {a d k : ℕ} (h : 0 < d) (ha : a < k*d) : a/d < k :=
  (Nat.div_lt_iff_lt_mul h).mpr ha

local macro "bounds" : tactic => `(tactic|
  first
  | assumption
  | exact Fin.isLt _
  | apply Nat.mod_lt; omega
  | apply pack_lt <;> first
    | assumption
    | exact Fin.isLt _
    | apply Nat.mod_lt; omega
    | apply small <;> first | assumption | omega | apply small <;> first | assumption | omega
    | apply pack_lt <;> first | exact Fin.isLt _ | apply small <;> first | assumption | omega
  | apply small <;> first | assumption | omega)

set_option maxHeartbeats 1500000 in
theorem Kernel.locality (k : Kernel) (hk : k.valid) {S : ℕ} {ε : ℝ} (he : 0 < ε)
    (τ : ℝ) (e : Option Bool) (t : Fin S) (a : ℕ) (ha : a < (k.shape e).channels S)
    {V W : Slot → ℝ} (read : ∀ f j c, j < S → c < (k.shape f).channels S →
      V (f,j,c) = W (f,j,c)) :
    (k.form he τ e t a).value V = (k.form he τ e t a).value W := by
  cases k <;> rcases e with _|(_|_) <;>
    simp [Kernel.valid, Kernel.shape, Kernel.layout, Shape.channels] at hk ha
  all_goals
    simp (disch := first | bounds | (simp [Kernel.shape,Kernel.layout,Shape.channels]; bounds))
      [Kernel.form,Template.value,x,y,u,read]
  all_goals split_ifs <;> simp (disch := first | bounds | (simp [Kernel.shape,Kernel.layout,Shape.channels]; bounds)) [read]

end TensorEngine.Core.AdamCompile.Link
