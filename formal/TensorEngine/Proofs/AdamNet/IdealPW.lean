/- The ideal AdamNet program is a program with piecewise nonlinearities (`ProgWF`), whatever the kernels of its
   row expressions: the functionals piecewise at the zero measure form a row class (`pwClass`) in which every kernel
   site is fine (no atom condition), so the row calculus (`RowCalc.lean`) puts every row expression, outer row, input
   and moment of the net in it, and by induction over the slots every ideal event of Lipschitz outer functions
   (`pw0_idealZ`). Hence the rows of the limit program are measurable with polynomial growth (`ProgWF.pb_row`). -/
import TensorEngine.Proofs.AdamNet.Ideal
import TensorEngine.Proofs.Programs.Adam.RowPW

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] {net : Net Tag Mat Vec} {a : ℕ}

/-- The row functionals piecewise at the zero measure, the events read as `Ev`. -/
abbrev PW0 (Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ) : RowFn → Prop :=
  PwAt (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) Ev

lemma noAtom0 (Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ) (p : PExpr 1) (q : RowFn) :
    NoAtomAt (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) Ev p q := PExpr.noKinkAtom_zero _ p

section Zero

variable (Ev : (ℕ → ℝ) → (ℕ → ℝ) → ℕ → ℝ) (hEv : ∀ e, PW0 (a := a) Ev fun _ z => z e) (hreg : net.RegPW)
include hEv hreg

/-- Every regular row expression of the net is piecewise at the zero measure. -/
lemma pw0_reR (t : ℕ) {e : RE Tag Vec} (he : e.RegPW net.Bdd) : PW0 (a := a) Ev fun u z => net.reR u z t e :=
  Net.reR_c1 (pwClass _ _ Ev) hEv hreg t (P := fun _ => True) (fun _ _ _ _ => trivial)
    (Net.PrevSites.of_all (noAtom0 Ev) t) (Net.RowSites.of_all (noAtom0 Ev) t _) he (RE.reads_true e)
    (RE.sites_of_all (fun p _ => noAtom0 Ev p _) e)

lemma pw0_oRow (k : Mat) (tr : Bool) {e : RE Tag Vec} (he : e.RegPW net.Bdd) (t : ℕ)
    (c : Fin (t * net.oP k + t * net.oP k + 1)) : PW0 (a := a) Ev fun u z => net.oRow k tr e t u z c :=
  Net.oRow_c1 (pwClass _ _ Ev) hEv hreg k tr t (Net.PrevSites.of_all (noAtom0 Ev) t) (pw0_reR Ev hEv hreg t he) c

lemma pw0_phiR (j : ℕ) : PW0 (a := a) Ev fun u z => net.phiR u z j :=
  Net.phiR_c (pwClass _ _ Ev) j fun a' t _ e _ hI => pw0_reR Ev hEv hreg t (by
    have h := hreg.ins a'
    rcases hI with hI | hI <;> rw [hI] at h <;> exact h)

lemma pw0_psiR (j : ℕ) : PW0 (a := a) Ev fun u z => net.psiR u z j :=
  Net.psiR_c (pwClass _ _ Ev) j fun a' t e e' _ hI => by
    have h := hreg.ins a'
    rw [hI] at h
    exact ⟨pw0_reR Ev hEv hreg t h.1, pw0_reR Ev hEv hreg t h.2⟩

end Zero

variable {Of : net.OuterFns} (hreg : net.RegPW) (hO : net.OuterPL Of)
include hreg hO

/-- **Every ideal event is piecewise at the zero measure** (induction over the slots; the outer functions are
    Lipschitz). -/
theorem pw0_idealZ (j : ℕ) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => net.idealZ Of (rowV v) (momV v) j := by
  induction j using Nat.strong_induction_on with
  | _ j ih =>
  have hEv : ∀ e, PW0 (a := a) (fun u m e => if e < j then net.idealZ Of u m e else 0) fun _ z => z e := fun e => by
    by_cases h : e < j
    · simpa only [PW0, PwAt, h, ↓reduceIte] using ih e h
    · simpa only [PW0, PwAt, h, ↓reduceIte] using PW.const (μ := (0 : Measure Unit)) 0
  have e1 : (fun v : Fin (a + a) → ℝ => net.idealZ Of (rowV v) (momV v) j) = fun v =>
      net.evIdeal Of (rowV v) (momV v) (fun e => if e < j then net.idealZ Of (rowV v) (momV v) e else 0) j :=
    funext fun v => Net.idealZ_unfold _ _ _
  rw [e1]
  unfold Net.evIdeal
  rcases hl : net.lab j with _ | ⟨a', t⟩
  · exact PW.const 0
  · simp only
    have he := hreg.ins a'
    rcases hi : net.ins a' with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · rw [hi] at he
      obtain ⟨L, hL⟩ := hO a' k t
      exact PW.comp ⟨L, 0, hL⟩ (F := fun c v => net.oRow k false e t (rowV v)
        (fun e => if e < j then net.idealZ Of (rowV v) (momV v) e else 0) _) fun c =>
        pw0_oRow (fun u m e => if e < j then net.idealZ Of u m e else 0) hEv hreg k false he t _
    · rw [hi] at he
      obtain ⟨L, hL⟩ := hO a' k t
      exact PW.comp ⟨L, 0, hL⟩ (F := fun c v => net.oRow k true e t (rowV v)
        (fun e => if e < j then net.idealZ Of (rowV v) (momV v) e else 0) _) fun c =>
        pw0_oRow (fun u m e => if e < j then net.idealZ Of u m e else 0) hEv hreg k true he t _
    · exact PW.const 0
    · exact AdamMlp.pw_momV j

/-- **The ideal program is well formed** (`ProgWF`): every input and moment is a piecewise expression. -/
theorem pw0_prog : ProgWF (net.idealPhi Of) (net.idealPsi Of) where
  phi0 j := pw0_phiR (net.idealZ Of) (fun e => pw0_idealZ hreg hO e) hreg j
  psi0 j := pw0_psiR (net.idealZ Of) (fun e => pw0_idealZ hreg hO e) hreg j

end TensorEngine.Programs.AdamNet
