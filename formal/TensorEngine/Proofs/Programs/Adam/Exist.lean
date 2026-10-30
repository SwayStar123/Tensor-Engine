/- The constructed pair of limit outer functions (`Fstar`, `Gstar`, `Consistent.lean`) is Lipschitz.

   Each outer function is the limit of an outer average of the Adam form (`Outer.outerLim`), Lipschitz in the outer
   row when the rows it averages, x1_r = act(h1_r) and δh2_r = ℓ'(f) v_r act'(h2_r), have a finite second moment
   under the limit law (`Outer.outerLim_pl`). act and act' need not be bounded or continuous: when act is Lipschitz and
   act' a well-formed piecewise expression, these rows are piecewise expressions of the limit row map (`PW` with the
   zero measure: no atom condition), which is measurable with polynomial growth (`ProgWF.pb_row`). The construction is
   by recursion over the events (`rec_outerPL`). -/
import TensorEngine.Proofs.Programs.Adam.Consistent
import TensorEngine.Proofs.Programs.Adam.RowPW

open MeasureTheory

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

variable {c : Cfg} {e : PExpr 1} (hc : RegA c) (he : e.WF) (hde : ∀ x, e.eval ![x] = c.dact x)

section Rows

variable {Fs Gs : OuterFns} (hF : OuterPL Fs) (hG : OuterPL Gs) {a : ℕ}
include hc he hde hF hG

lemma pw0_rowF (t : ℕ) (d : Fin (t + t + 1)) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => rowF c t (rowV v) (zV c Fs Gs v) d := by
  have hZ := fun e' (_ : e' < 3 * t + 2) => pw0_idealZ (a := a) hc he hde hF hG e'
  unfold rowF
  by_cases h1 : (d : ℕ) < t
  · simp only [if_pos h1]
    exact pw_dd hc he hde pw_rowV hZ (by omega) ((kinksBelow_zero _ _).2 le_rfl)
  simp only [if_neg h1]
  by_cases h2 : (d : ℕ) < t + t
  · simp only [if_pos h2]
    exact pw_x1 hc he hde pw_rowV hZ (by omega) fun r _ => ((kinksBelow_zero (3 * r + 5) r).1 le_rfl)
  simp only [if_neg h2]
  exact pw_x1 hc he hde pw_rowV hZ (by omega) fun r _ => ((kinksBelow_zero (3 * r + 5) r).1 le_rfl)

lemma pw0_rowG (t : ℕ) (d : Fin (t + t + 1)) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => rowG c t (rowV v) (zV c Fs Gs v) d := by
  have hZ := fun e' (_ : e' < 3 * t + 2) => pw0_idealZ (a := a) hc he hde hF hG e'
  unfold rowG
  by_cases h1 : (d : ℕ) < t
  · simp only [if_pos h1]
    exact pw_dd hc he hde pw_rowV hZ (by omega) ((kinksBelow_zero _ _).2 le_rfl)
  simp only [if_neg h1]
  by_cases h2 : (d : ℕ) < t + t
  · simp only [if_pos h2]
    exact pw_x1 hc he hde pw_rowV hZ (by omega) fun r _ => ((kinksBelow_zero (3 * r + 5) r).1 le_rfl)
  simp only [if_neg h2]
  exact pw_dd hc he hde pw_rowV hZ (by omega) ((kinksBelow_zero _ _).2 le_rfl)

variable (T : ℕ)

/-- The limit of the forward outer average is Lipschitz in the outer history. -/
lemma Fform_pl (t : ℕ) : ∃ L, PseudoLipschitz (Fform c T Fs Gs t) L 0 := by
  obtain ⟨hmeas, hmom⟩ := integrable_sq_of_pb (Φ := PhiF c T Fs Gs t)
    fun d => (progWF hc he hde hF hG).pb_row (mat := aMat T) (tr := aTr) (σ := fun _ => 1) (K := K T)
      (q := fun u z => rowF c t u z d) (pw0_rowF hc he hde hF hG t d)
  obtain ⟨B, L, -, hQ⟩ := regular_QF hc t
  have h1 := Outer.outerLim_pl (stdPi (K T)) (PhiF c T Fs Gs t) hmeas.aemeasurable hmom hQ
  exact ⟨_, Outer.pl_comp_lip h1 (embA_pl t)⟩

/-- The limit of the transposed outer average is Lipschitz in the outer history. -/
lemma Gform_pl (t : ℕ) : ∃ L, PseudoLipschitz (Gform c T Fs Gs t) L 0 := by
  obtain ⟨hmeas, hmom⟩ := integrable_sq_of_pb (Φ := PhiG c T Fs Gs t)
    fun d => (progWF hc he hde hF hG).pb_row (mat := aMat T) (tr := aTr) (σ := fun _ => 1) (K := K T)
      (q := fun u z => rowG c t u z d) (pw0_rowG hc he hde hF hG t d)
  obtain ⟨B, L, -, hQ⟩ := regular_QG hc t
  have h1 := Outer.outerLim_pl (stdPi (K T)) (PhiG c T Fs Gs t) hmeas.aemeasurable hmom hQ
  exact ⟨_, Outer.pl_comp_lip h1 (embB_pl t)⟩

end Rows

include hc he hde

/-- **The constructed outer functions are Lipschitz.** -/
theorem outerPL_star (T : ℕ) : OuterPL (Fstar c T) ∧ OuterPL (Gstar c T) :=
  rec_outerPL _ _ (fun _ _ hF hG t => Fform_pl hc he hde hF hG T t) (fun _ _ hF hG t => Gform_pl hc he hde hF hG T t)

end TensorEngine.Programs.AdamMlp
