/- An AdamNet with every learning rate scaled by η (`Net.scaleLr`), and its row functionals with η read from the
   events (`lr z`): the calculus of `RowCalc` for these functionals.

   The row functionals of `net.scaleLr η` depend on η only through the matrix-use outputs (G-var minus η lr times the
   event) and the vector parameters (init minus η lr times the accumulated Adam update). With η = lr z a pseudo-Lipschitz
   bounded functional of the events, they are pseudo-Lipschitz (`genPL_sreR`, `genPL_svparR`, ...); on two programs
   whose rows read η (resp. η₀) as close random scalars (`LrScl`), they are close once the rows, moments and vector
   parameters they read are (`close_sfbR`, `close_svparR`, `close_sreR`). This lets one closeness induction compare
   the executed program at learning rates η_n with the frozen program at η₀ (`ContClose.lean`). -/
import TensorEngine.Proofs.AdamNet.RowCalc

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX InProb
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type} [Fintype Tag] (net : Net Tag Mat Vec)

namespace Net

/-- Every learning rate scaled by η. -/
def scaleLr (η : ℝ) : Net Tag Mat Vec := { net with mlr := fun k => η * net.mlr k, vlr := fun v => η * net.vlr v }

variable {net}

lemma scaleLr_reg (hreg : net.Reg) (η : ℝ) : (net.scaleLr η).Reg :=
  ⟨hreg.β₂pos, hreg.β₂lt, hreg.meps, hreg.veps, hreg.ins, hreg.mgrad, hreg.vgrad⟩

lemma scaleLr_wf (hwf : net.WF) (η : ℝ) : (net.scaleLr η).WF := hwf

/-- The rows of a coordinate do not read the learning rates. -/
lemma rowVal_scaleLr (η : ℝ) : (net.scaleLr η).rowVal = net.rowVal := by
  funext fb m w a
  induction h : net.N.rk a using Nat.strong_induction_on generalizing a with
  | _ k ih =>
  rw [rowVal, rowVal]
  show (match net.ins a with
    | .row e => e.eval (fun b => if _h : net.N.rk b < net.N.rk a then (net.scaleLr η).rowVal fb m w b else 0) m w
    | .mom _ _ => 0
    | .fwd _ _ => fb a
    | .bwd _ _ => fb a) = _
  split
  · next e he =>
      simp only [he]
      congr 1
      funext b
      split_ifs with hb
      · exact ih _ (h ▸ hb) b rfl
      · rfl
  all_goals simp_all

end Net

end TensorEngine.Programs.AdamNet
