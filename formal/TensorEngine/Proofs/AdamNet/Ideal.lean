/- The ideal AdamNet program (Tensor Programs IVb): the executed program with every outer average of a matrix use
   replaced by a deterministic function of the row's own factors (`OuterFns`) and every moment event read from the
   stored moments. `idealZ` is its events, `idealPhi` / `idealPsi` its NETSOR⊤+ inputs and moments. With Lipschitz
   outer functions the row functions of regular instructions keep every row pseudo-Lipschitz (`RowCalc`), so it is a
   valid program (`jointPL_idealPhi`, `jointPL_idealPsi`). -/
import TensorEngine.Proofs.AdamNet.Prog
import TensorEngine.Proofs.AdamNet.RowCalc
import TensorEngine.Proofs.Programs.Adam.IdealPL

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] (net : Net Tag Mat Vec)

namespace Net

/-- Limit outer functions: for the use of matrix k by instruction a at step t, a function of the row's own factors
    (the first t·P coordinates of its outer row). Only the matrix of a is read; indexing by k avoids casts. -/
abbrev OuterFns : Type := Tag → (k : Mat) → (t : ℕ) → (Fin (t * net.oP k) → ℝ) → ℝ

/-- The limit outer functions are Lipschitz (pseudo-Lipschitz of degree 0, sup norm). -/
def OuterPL (Of : net.OuterFns) : Prop := ∀ a k t, ∃ L, PseudoLipschitz (Of a k t) L 0

/-- The own factors of the outer row of a use: its first t·P coordinates. -/
def ownRow (k : Mat) (tr : Bool) (e : RE Tag Vec) (t : ℕ) (u z : ℕ → ℝ) : Fin (t * net.oP k) → ℝ := fun c =>
  net.oRow k tr e t u z (Fin.castAdd 1 (Fin.castAdd (t * net.oP k) c))

variable (Of : net.OuterFns)

/-- The ideal event of slot j given the events z of the slots below it: a matrix use is the outer function of its own
    factors (transposed for `bwd`), a moment is the stored moment m. -/
def evIdeal (u m z : ℕ → ℝ) (j : ℕ) : ℝ :=
  match net.lab j with
  | some (a, t) =>
    match net.ins a with
    | .fwd k e => Of a k t (net.ownRow k false e t u z)
    | .bwd k e => Of a k t (net.ownRow k true e t u z)
    | .mom _ _ => m j
    | .row _ => 0
  | none => 0

/-- The ideal events of a row u with moments m (recursion on the slot). -/
def idealZ (u m : ℕ → ℝ) (j : ℕ) : ℝ :=
  net.evIdeal Of u m (fun e => if _h : e < j then idealZ u m e else 0) j
termination_by j
decreasing_by exact _h

/-- The ideal program's inputs (NETSOR⊤+: moments m, row u). -/
def idealPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  net.phiR (eg u) (net.idealZ Of (eg u) (eg m)) k

/-- The ideal program's moments. -/
def idealPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  net.psiR (eg u) (net.idealZ Of (eg u) (eg m)) k

/-! ### Causality -/

variable {net Of}

section Congr

variable {u u' m m' z z' : ℕ → ℝ}

/-- The own factors of a use of instruction a at step t read the slots below `slot a t`. -/
lemma ownRow_congr {a : Tag} {t : ℕ} (k : Mat) (tr : Bool) (e : RE Tag Vec) (hu : ∀ i < net.slot a t, u i = u' i)
    (hz : ∀ i < net.slot a t, z i = z' i) : net.ownRow k tr e t u z = net.ownRow k tr e t u' z' := by
  funext c
  simp only [ownRow, oRow, Fin.append_left]
  exact reR_congr_all hu hz (fun v => vslot_lt_slot v a t) _
    (fun b r hr => slot_lt_slot_step (lt_of_le_of_lt hr (finProdFinEquiv.symm c).1.isLt) a b) _

lemma evIdeal_congr (j : ℕ) (hu : ∀ i < j, u i = u' i) (hm : m j = m' j) (hz : ∀ i < j, z i = z' i) :
    net.evIdeal Of u m z j = net.evIdeal Of u' m' z' j := by
  unfold evIdeal
  rcases hl : net.lab j with _ | ⟨a, t⟩
  · rfl
  · obtain rfl := slot_of_lab hl
    simp only
    rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · simp only [hi, ownRow_congr k false e hu hz]
    · simp only [hi, ownRow_congr k true e hu hz]
    · simp only [hi]
    · simp only [hi]
      exact hm

lemma idealZ_unfold (u m : ℕ → ℝ) (j : ℕ) :
    net.idealZ Of u m j = net.evIdeal Of u m (fun e => if e < j then net.idealZ Of u m e else 0) j := by
  rw [idealZ]
  simp only [dite_eq_ite]

/-- Event j of an ideal row reads the row below j and the moments up to j only. -/
lemma idealZ_congr : ∀ j, (∀ i < j, u i = u' i) → (∀ i ≤ j, m i = m' i) →
    net.idealZ Of u m j = net.idealZ Of u' m' j := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
  intro hu hm
  rw [idealZ_unfold, idealZ_unfold]
  refine evIdeal_congr j hu (hm j le_rfl) fun e he => ?_
  simp only [he, ↓reduceIte, ih e he (fun i hi => hu i (hi.trans he)) fun i hi => hm i (by omega)]

lemma idealZ_eq (u m : ℕ → ℝ) (j : ℕ) : net.idealZ Of u m j = net.evIdeal Of u m (net.idealZ Of u m) j := by
  rw [idealZ_unfold]
  exact evIdeal_congr j (fun _ _ => rfl) rfl fun e he => by simp only [he, ↓reduceIte]

end Congr

/-! ### The ideal program is valid when the outer functions are Lipschitz -/

section Plx

variable (hreg : net.Reg) (hO : net.OuterPL Of) {m : ℕ} {U M : (Fin m → ℝ) → ℕ → ℝ}
  (hU : ∀ b, Plx fun v => U v b) (hM : ∀ b, Plx fun v => M v b)
include hreg hO hU hM

/-- Every ideal event of a row is pseudo-Lipschitz in v when the row and the moments are. -/
lemma plx_idealZ : ∀ j, Plx fun v => net.idealZ Of (U v) (M v) j := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
  have hz : ∀ e, Plx fun v => if e < j then net.idealZ Of (U v) (M v) e else 0 := fun e => by
    by_cases h : e < j
    · simp only [h, ↓reduceIte]
      exact ih e h
    · simp only [h, ↓reduceIte]
      exact plx_const 0
  have e : (fun v => net.idealZ Of (U v) (M v) j) =
      fun v => net.evIdeal Of (U v) (M v) (fun e => if e < j then net.idealZ Of (U v) (M v) e else 0) j :=
    funext fun v => idealZ_unfold _ _ _
  rw [e]
  unfold evIdeal
  rcases hl : net.lab j with _ | ⟨a, t⟩
  · exact plx_const 0
  · simp only
    have he := hreg.ins a
    rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · rw [hi] at he
      simp only [hi]
      obtain ⟨L, hL⟩ := hO a k t
      exact AdamMlp.Plx.comp_vec hL fun c => net.genPL_oRow hreg k false he t _ m U _ hU hz
    · rw [hi] at he
      simp only [hi]
      obtain ⟨L, hL⟩ := hO a k t
      exact AdamMlp.Plx.comp_vec hL fun c => net.genPL_oRow hreg k true he t _ m U _ hU hz
    · simp only [hi]
      exact plx_const 0
    · simp only [hi]
      exact hM j

end Plx

variable (hreg : net.Reg) (hO : net.OuterPL Of)
include hreg hO

/-- **The ideal program's inputs are jointly pseudo-Lipschitz** in (moments, row). -/
theorem jointPL_idealPhi : JointPL (net.idealPhi Of) := fun a =>
  (net.genPL_phiR hreg a (a + a) _ _ (fun b => plx_eg_right (a := a) b)
    (plx_idealZ hreg hO (fun b => plx_eg_right (a := a) b) (fun b => plx_eg_left (a := a) b))).pl

/-- **The ideal program's moments are jointly pseudo-Lipschitz** in (moments, row). -/
theorem jointPL_idealPsi : JointPL (net.idealPsi Of) := fun a =>
  (net.genPL_psiR hreg a (a + a) _ _ (fun b => plx_eg_right (a := a) b)
    (plx_idealZ hreg hO (fun b => plx_eg_right (a := a) b) (fun b => plx_eg_left (a := a) b))).pl

end Net

end TensorEngine.Programs.AdamNet
