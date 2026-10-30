/- The constructed pair of limit outer functions (`Fstar`, `Gstar`, `Consistent.lean`) is Lipschitz (batch copy of
   `Programs/Adam/Exist.lean`).

   Each outer function is the limit of an outer average of the Adam form (`Outer.outerLim`), Lipschitz in the outer
   row when the rows it averages, x1_(r,b) = act(h1_(r,b)) and δh2_(r,b) = ℓ'_b(f) v_r act'(h2_(r,b)), have a finite
   second moment under the limit law (`Outer.outerLim_pl`). act and act' need not be bounded or continuous: when act
   is Lipschitz and act' a well-formed piecewise expression, these rows are piecewise expressions of the limit row
   map (`PW` with the zero measure: no atom condition), which is measurable with polynomial growth
   (`ProgWF.pb_row`). The construction is by recursion over the events (`EventRec.star_pl`). -/
import TensorEngine.Proofs.AdamBatch.Consistent
import TensorEngine.Proofs.AdamBatch.RowPW

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

variable {d : ℕ} {c : Cfg d} {e : PExpr 1}

section Rows

variable {Fs Gs : OuterFns c.B} (H : PairHyp c e Fs Gs) {a : ℕ}
include H

lemma pw0_rowF (t b : ℕ) (i : Fin (t * c.B + t * c.B + 1)) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => rowF c t b (rowV v) (zV c Fs Gs v) i :=
  pw_rowF H.hc H.he H.hde AdamMlp.pw_rowV (E := 3 * (t * c.B)) (fun e' _ => H.pw0Z e') b
    (kinksBelow_zero (sI c.B d t)) le_rfl le_rfl i

lemma pw0_rowG (t : ℕ) {b : ℕ} (hb : b < c.B) (i : Fin (t * c.B + t * c.B + 1)) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => rowG c t b (rowV v) (zV c Fs Gs v) i :=
  pw_rowG H.hc H.he H.hde AdamMlp.pw_rowV (E := eO c.B t b + 1) (fun e' _ => H.pw0Z e') hb
    (kinksBelow_zero (fI c.B d t b + 1)) (Nat.lt_succ_self _) (Nat.lt_succ_self _) i

variable (T : ℕ)

/-- The limit of the forward outer average is Lipschitz in the outer history. -/
lemma Fform_pl (t b : ℕ) : ∃ L, PseudoLipschitz (Fform c T Fs Gs t b) L 0 := by
  obtain ⟨hmeas, hmom⟩ := integrable_sq_of_pb (Φ := PhiF c T Fs Gs t b)
    fun i => H.prog.pb_row (mat := aMat c.B d T) (tr := aTr d) (σ := fun _ => 1) (K := K c.B d T)
      (q := fun u z => rowF c t b u z i) (pw0_rowF H t b i)
  obtain ⟨B, L, -, hQ⟩ := regular_QF H.hc t
  have h1 := Outer.outerLim_pl (stdPi (K c.B d T)) (PhiF c T Fs Gs t b) hmeas.aemeasurable hmom hQ
  exact ⟨_, Outer.pl_comp_lip h1 (embA_pl t)⟩

/-- The limit of the transposed outer average is Lipschitz in the outer history. -/
lemma Gform_pl (t : ℕ) {b : ℕ} (hb : b < c.B) : ∃ L, PseudoLipschitz (Gform c T Fs Gs t b) L 0 := by
  obtain ⟨hmeas, hmom⟩ := integrable_sq_of_pb (Φ := PhiG c T Fs Gs t b)
    fun i => H.prog.pb_row (mat := aMat c.B d T) (tr := aTr d) (σ := fun _ => 1) (K := K c.B d T)
      (q := fun u z => rowG c t b u z i) (pw0_rowG H t hb i)
  obtain ⟨B, L, -, hQ⟩ := regular_QG H.hc t
  have h1 := Outer.outerLim_pl (stdPi (K c.B d T)) (PhiG c T Fs Gs t b) hmeas.aemeasurable hmom hQ
  exact ⟨_, Outer.pl_comp_lip h1 (embB_pl t)⟩

end Rows

/-- **The constructed outer functions are Lipschitz.** -/
theorem outerPL_star (hc : RegA c) (he : e.WF) (hde : ∀ x, e.eval ![x] = c.dact x) (T : ℕ) :
    OuterPL (Fstar c T) ∧ OuterPL (Gstar c T) := by
  have hpl := EventRec.star_pl _ (evIdx c) (evDec c) (Form c T) (evDec_idx c) fun F hF o t => by
    have hF' : OuterPL (pairF c F) := fun t b hb => by
      simp only [pairF, dite_eq_left hb]
      exact hF _ t
    have hG' : OuterPL (pairG c F) := fun t b hb => by
      simp only [pairG, dite_eq_left hb]
      exact hF _ t
    obtain ⟨_ | _, b, hb⟩ := o
    · exact Gform_pl ⟨hc, he, hde, hF', hG'⟩ T t hb
    · exact Fform_pl ⟨hc, he, hde, hF', hG'⟩ T t b
  refine ⟨fun t b hb => ?_, fun t b hb => ?_⟩
  · simp only [Fstar, pairF, dite_eq_left hb]
    exact hpl _ t
  · simp only [Gstar, pairG, dite_eq_left hb]
    exact hpl _ t

/-- `outerPL_star` for a Lipschitz act' (the step-free expression `fnE act' (var 0)`). -/
theorem Reg.outerPL_star (hc : Reg c) (T : ℕ) : OuterPL (Fstar c T) ∧ OuterPL (Gstar c T) :=
  AdamBatch.outerPL_star hc.regA (AdamMlp.lipWF_fnE hc.dact).wf (fun _ => rfl) T

end TensorEngine.Programs.AdamBatch
