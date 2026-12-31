/- The ideal AdamNet program is a program with piecewise nonlinearities (`ProgWF`) for well-formed kernels of any
   growth (`Net.RegWith ker`, any `ker`): the functionals piecewise at the zero measure form a row class (`pwClass`)
   in which every kernel site is fine, so every ideal event of Lipschitz outer functions is piecewise (`pw0_idealZ`),
   hence the rows of the limit program are measurable with polynomial growth (`ProgWF.pb_row`). The induction over the
   slots (`idealZ_pw`) holds at any point of the limit rows, given the kernel sites of the net there (`SlotSites`). -/
import TensorEngine.Proofs.AdamNet.Ideal
import TensorEngine.Proofs.Programs.Adam.RowPW

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] {net : Net Tag Mat Vec} {a : ℕ} {ker : PExpr 1 → Prop}

namespace Net

/-- The events below j, the others 0. -/
def zLt (Of : net.OuterFns) (j : ℕ) (u m : ℕ → ℝ) : ℕ → ℝ := fun e => if e < j then net.idealZ Of u m e else 0

lemma zLt_eq {Of : net.OuterFns} {j : ℕ} (u m : ℕ → ℝ) {i : ℕ} (hi : i < j) :
    net.zLt Of j u m i = net.idealZ Of u m i := by
  simp only [zLt, hi, ↓reduceIte]

variable {Of : net.OuterFns} {Ω : Type*} [MeasurableSpace Ω]

/-- **Every ideal event up to the slots J is piecewise at a point of the limit rows** (induction over the slots; the
    outer functions are Lipschitz), given the kernel sites of the net there. -/
theorem idealZ_pw (μ : Measure Ω) (pt : Ω → Fin (a + a) → ℝ) (hreg : net.RegWith ker) (hO : net.OuterPL Of)
    {Pa : Tag → Tag → Prop} (hP : ∀ a b c, Pa a b → net.N.rk c < net.N.rk b → Pa a c)
    (hrd : ∀ a, (net.ins a).Reads (Pa a)) {J : ℕ → Prop} (hJ : ∀ i j, i < j → J j → J i)
    (hS : ∀ j a t, J j → net.lab j = some (a, t) → net.SlotSites (NoAtomAt μ pt (net.zLt Of j)) Pa a t) :
    ∀ j, J j → PW μ pt fun v => net.idealZ Of (rowV v) (momV v) j := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
  intro hj
  have hEv : ∀ e, PwAt μ pt (net.zLt Of j) fun _ z => z e := fun e => by
    by_cases h : e < j
    · simpa only [PwAt, zLt, h, ↓reduceIte] using ih e h (hJ e j h hj)
    · simpa only [PwAt, zLt, h, ↓reduceIte] using PW.const (μ := μ) 0
  have e1 : (fun v : Fin (a + a) → ℝ => net.idealZ Of (rowV v) (momV v) j) =
      fun v => net.evIdeal Of (rowV v) (momV v) (net.zLt Of j (rowV v) (momV v)) j :=
    funext fun v => idealZ_unfold _ _ _
  rw [e1]
  unfold evIdeal
  rcases hl : net.lab j with _ | ⟨a', t⟩
  · exact PW.const 0
  · simp only
    have hs := hS j a' t hj hl
    rcases hi : net.ins a' with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · obtain ⟨L, hL⟩ := hO a' k t
      exact PW.comp ⟨L, 0, hL⟩ (F := fun c v => net.oRow k false e t (rowV v) (net.zLt Of j (rowV v) (momV v)) _)
        fun c => oRow_c1 (pwClass μ pt _) hEv hreg k false t hs.1
          (use_c1 (pwClass μ pt _) hEv hreg hP hrd hs (Or.inl hi)) _
    · obtain ⟨L, hL⟩ := hO a' k t
      exact PW.comp ⟨L, 0, hL⟩ (F := fun c v => net.oRow k true e t (rowV v) (net.zLt Of j (rowV v) (momV v)) _)
        fun c => oRow_c1 (pwClass μ pt _) hEv hreg k true t hs.1
          (use_c1 (pwClass μ pt _) hEv hreg hP hrd hs (Or.inr hi)) _
    · exact PW.const 0
    · exact AdamMlp.pw_momV _

end Net

/-! ### At the zero measure: the ideal program is well formed -/

/-- The row functionals piecewise at the zero measure, the events read as `Ev`. -/
abbrev PW0 (Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ) : RowFn → Prop :=
  PwAt (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) Ev

lemma noAtom0 (Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ) (p : PExpr 1) (q : RowFn) :
    NoAtomAt (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) Ev p q := PExpr.noKinkAtom_zero _ p

section Zero

variable (Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ) (hEv : ∀ e, PW0 (a := a) Ev fun _ z => z e) (hreg : net.RegWith ker)
include hEv hreg

/-- Every regular row expression of the net is piecewise at the zero measure. -/
lemma pw0_reR (t : ℕ) {e : RE Tag Vec} (he : e.RegWith ker net.Bdd) : PW0 (a := a) Ev fun u z => net.reR u z t e :=
  Net.reR_c1 (pwClass _ _ Ev) hEv hreg t (P := fun _ => True) (fun _ _ _ _ => trivial)
    (Net.PrevSites.of_reg hreg (fun p _ _ => noAtom0 Ev p _) t)
    (Net.RowSites.of_reg hreg (fun p _ _ => noAtom0 Ev p _) t _) he (RE.reads_true e)
    (RE.RegWith.sites (fun p _ _ => noAtom0 Ev p _) e he)

lemma pw0_oRow (k : Mat) (tr : Bool) {e : RE Tag Vec} (he : e.RegWith ker net.Bdd) (t : ℕ)
    (c : Fin (t * net.oP k + t * net.oP k + 1)) : PW0 (a := a) Ev fun u z => net.oRow k tr e t u z c :=
  Net.oRow_c1 (pwClass _ _ Ev) hEv hreg k tr t (Net.PrevSites.of_reg hreg (fun p _ _ => noAtom0 Ev p _) t)
    (pw0_reR Ev hEv hreg t he) c

end Zero

variable {Of : net.OuterFns} (hreg : net.RegWith ker) (hO : net.OuterPL Of)
include hreg hO

/-- **Every ideal event is piecewise at the zero measure** (the outer functions are Lipschitz). -/
theorem pw0_idealZ (j : ℕ) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => net.idealZ Of (rowV v) (momV v) j :=
  Net.idealZ_pw _ _ hreg hO (Pa := fun _ _ => True) (fun _ _ _ _ _ => trivial) (fun a => Ins.reads_true _)
    (J := fun _ => True) (fun _ _ _ _ => trivial)
    (fun _ a t _ _ => Net.SlotSites.of_reg hreg (fun p _ _ => noAtom0 _ p _) a t) j trivial

/-- **The ideal program is well formed** (`ProgWF`): every input and moment is a piecewise expression. -/
theorem pw0_prog : ProgWF (net.idealPhi Of) (net.idealPsi Of) where
  phi0 j := Net.phiR_slot (pwClass _ _ (net.idealZ Of)) (fun e => pw0_idealZ (a := j) hreg hO e) hreg
    (Pa := fun _ _ => True) (fun _ _ _ _ _ => trivial) (fun _ => Ins.reads_true _) j
    fun a t _ => Net.SlotSites.of_reg hreg (fun p _ _ => noAtom0 _ p _) a t
  psi0 j := Net.psiR_slot (pwClass _ _ (net.idealZ Of)) (fun e => pw0_idealZ (a := j) hreg hO e) hreg
    (Pa := fun _ _ => True) (fun _ _ _ _ _ => trivial) (fun _ => Ins.reads_true _) j
    fun a t _ => Net.SlotSites.of_reg hreg (fun p _ _ => noAtom0 _ p _) a t

end TensorEngine.Programs.AdamNet
