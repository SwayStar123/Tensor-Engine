/- The constructed pair of limit outer functions (`Fstar`, `Gstar`, `Consistent.lean`) is Lipschitz (as
   `AdamMlp.Exist`).

   Each outer function is the limit of an outer average of the Adam form (`Outer.outerLim`), Lipschitz in the outer
   row when the rows it averages, x1_r = g_r act(h1_r) s(μ_r) and δh2_r = ℓ'(f) v_r act'(h2_r), have a finite second
   moment under the limit law (`Outer.outerLim_pl`). act and act' need not be bounded or continuous: when act is
   Lipschitz and act' a well-formed piecewise expression, these rows are piecewise expressions of the limit row map
   (`PW` with the zero measure: no atom condition), which is measurable with polynomial growth (`ProgWF.pb_row`). -/
import TensorEngine.Proofs.NormAdam.Consistent
import TensorEngine.Proofs.NormAdam.RowPW

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

variable {c : Cfg} {e : PExpr 1}

section Rows

variable {Fs Gs : OuterFns} (H : PairHyp c e Fs Gs) {a : ℕ}
include H

lemma pw0_rowF (t : ℕ) (d : Fin (t + t + 1)) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => rowF c t (rowV v) (zV c Fs Gs v) d := by
  have hZ := fun e' (_ : e' < 5 * t + 3) => H.pw0Z (a := a) e'
  unfold rowF
  by_cases h1 : (d : ℕ) < t
  · simp only [ite_eq_left h1]
    exact pw_dd (t := d) H.hc H.he H.hde AdamMlp.pw_rowV hZ (by omega) ((kinksBelow_zero _ _).2 le_rfl)
  simp only [ite_eq_right h1]
  by_cases h2 : (d : ℕ) < t + t
  · simp only [ite_eq_left h2]
    exact pw_x1 (t := d - t) H.hc H.he H.hde AdamMlp.pw_rowV hZ (by omega)
      fun r _ => (kinksBelow_zero (5 * r + 7) r).1 le_rfl
  simp only [ite_eq_right h2]
  exact pw_x1 (t := t) H.hc H.he H.hde AdamMlp.pw_rowV hZ (by omega) fun r _ => (kinksBelow_zero (5 * r + 7) r).1 le_rfl

lemma pw0_rowG (t : ℕ) (d : Fin (t + t + 1)) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => rowG c t (rowV v) (zV c Fs Gs v) d := by
  have hZ := fun e' (_ : e' < 5 * t + 3) => H.pw0Z (a := a) e'
  unfold rowG
  by_cases h1 : (d : ℕ) < t
  · simp only [ite_eq_left h1]
    exact pw_dd (t := d) H.hc H.he H.hde AdamMlp.pw_rowV hZ (by omega) ((kinksBelow_zero _ _).2 le_rfl)
  simp only [ite_eq_right h1]
  by_cases h2 : (d : ℕ) < t + t
  · simp only [ite_eq_left h2]
    exact pw_x1 (t := d - t) H.hc H.he H.hde AdamMlp.pw_rowV hZ (by omega)
      fun r _ => (kinksBelow_zero (5 * r + 7) r).1 le_rfl
  simp only [ite_eq_right h2]
  exact pw_dd (t := t) H.hc H.he H.hde AdamMlp.pw_rowV hZ (by omega) ((kinksBelow_zero _ _).2 le_rfl)

variable (T : ℕ)

/-- The limit of the forward outer average is Lipschitz in the outer history. -/
lemma Fform_pl (t : ℕ) : ∃ L, PseudoLipschitz (Fform c T Fs Gs t) L 0 := by
  obtain ⟨hmeas, hmom⟩ := integrable_sq_of_pb (Φ := PhiF c T Fs Gs t)
    fun d => H.prog.pb_row (mat := aMat T) (tr := aTr) (σ := fun _ => 1) (K := K T)
      (q := fun u z => rowF c t u z d) (pw0_rowF H t d)
  obtain ⟨B, L, -, hQ⟩ := AdamMlp.regular_QF H.hc.adam t
  have h1 := Outer.outerLim_pl (stdPi (K T)) (PhiF c T Fs Gs t) hmeas.aemeasurable hmom hQ
  exact ⟨_, Outer.pl_comp_lip h1 (AdamMlp.embA_pl t)⟩

/-- The limit of the transposed outer average is Lipschitz in the outer history. -/
lemma Gform_pl (t : ℕ) : ∃ L, PseudoLipschitz (Gform c T Fs Gs t) L 0 := by
  obtain ⟨hmeas, hmom⟩ := integrable_sq_of_pb (Φ := PhiG c T Fs Gs t)
    fun d => H.prog.pb_row (mat := aMat T) (tr := aTr) (σ := fun _ => 1) (K := K T)
      (q := fun u z => rowG c t u z d) (pw0_rowG H t d)
  obtain ⟨B, L, -, hQ⟩ := AdamMlp.regular_QG H.hc.adam t
  have h1 := Outer.outerLim_pl (stdPi (K T)) (PhiG c T Fs Gs t) hmeas.aemeasurable hmom hQ
  exact ⟨_, Outer.pl_comp_lip h1 (AdamMlp.embB_pl t)⟩

end Rows

/-- **The constructed outer functions are Lipschitz.** -/
theorem outerPL_star (hc : RegA c) (he : e.WF) (hde : ∀ x, e.eval ![x] = c.dact x) (T : ℕ) :
    AdamMlp.OuterPL (Fstar c T) ∧ AdamMlp.OuterPL (Gstar c T) :=
  AdamMlp.rec_outerPL _ _ (fun _ _ hF hG t => Fform_pl ⟨hc, he, hde, hF, hG⟩ T t)
    (fun _ _ hF hG t => Gform_pl ⟨hc, he, hde, hF, hG⟩ T t)

end TensorEngine.Programs.NormAdamExec
