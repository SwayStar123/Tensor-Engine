/- A consistent pair of Lipschitz limit outer functions exists for the relu Adam program.

   `Programs/Adam/Consistent.lean` constructs the pair (`Fstar`, `Gstar`: each outer function is the limit of its
   outer average under the limit law of the program defined by the earlier ones) and shows it is consistent
   (`consistent_star`, no hypothesis); that it is Lipschitz used act and act' bounded. For relu the rows of the
   outer averages, x1_r = relu(h1_r) and δh2_r = ℓ'(f) v_r relu'(h2_r), are unbounded and discontinuous, but
   they are measurable with polynomial growth in the limit Gaussian row (`pb_rowF0`: a piecewise expression of
   the limit row map, which is measurable and polynomially bounded by `NonSmooth.pb_stG`; no atom hypothesis),
   so they have a finite second moment, and the limit of an outer average of the Adam form (`Outer.outerLim`) is
   Lipschitz in the outer row (`Fform_pl_relu`). The construction is by recursion over the events as before. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamRelu.Ideal0
import TensorEngine.Proofs.AdamRelu.IdealLLN
import TensorEngine.Proofs.Programs.Adam.OuterDefs

open MeasureTheory ProbabilityTheory Finset Filter Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

section Free

variable {c : Cfg} {Fs Gs : OuterFns} (H0 : Hyp0 c Fs Gs) (T : ℕ)

include H0

lemma pb_uStar0 (j : ℕ) : PB fun ξ => uStar c T Fs Gs ξ j := by
  by_cases hj : j < K T
  · have e : (fun ξ => uStar c T Fs Gs ξ j) = fun ξ => GenX.stG (aMat T) aTr (fun _ => 1) (pwFun (eφ0 H0))
        (K T) (thStar c T Fs Gs) ξ ⟨j, hj⟩ 0 := by
      funext ξ
      unfold uStar eg
      rw [dif_pos hj, pwFun_eφ0 H0]
      rfl
    rw [e]
    exact pb_stG (aMat T) aTr (fun _ => 1) (pwF_eφ0 H0) (K T) (thStar c T Fs Gs) ⟨j, hj⟩ 0
  · have e : (fun ξ => uStar c T Fs Gs ξ j) = fun _ => (0 : ℝ) := by
      funext ξ
      unfold uStar eg
      rw [dif_neg hj]
    rw [e]
    exact PB.const 0

lemma pb_ptI0 (a : ℕ) (i : Fin (a + a)) : PB fun ξ => ptI c T Fs Gs a ξ i := by
  refine Fin.addCases (fun b => ?_) (fun j => ?_) i
  · simp only [ptI, Fin.append_left]
    exact PB.const _
  · simp only [ptI, Fin.append_right]
    exact pb_uStar0 H0 T j

lemma pb_of_pw0 {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ}
    (hq : PW (0 : Measure Unit) (pt0 (K T)) fun v : Fin (K T + K T) → ℝ => q (rv v) (zv c Fs Gs v)) :
    PB fun ξ => q (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) := by
  obtain ⟨e, hwf, -, heq⟩ := hq
  have h := PB.eval (u := fun i ξ => ptI c T Fs Gs (K T) ξ i) (pb_ptI0 H0 T (K T)) e hwf
  have e2 : (fun ξ => e.eval fun i => ptI c T Fs Gs (K T) ξ i)
      = fun ξ => q (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) := by
    funext ξ
    show e.eval (ptI c T Fs Gs (K T) ξ) = _
    rw [heq]
    simp only [rv_ptI_top, zv_ptI_top]
  rwa [e2] at h

end Free

section Free2

variable {c : Cfg} {Fs Gs : OuterFns}

lemma pw0_rowF (H0 : Hyp0 c Fs Gs) (t : ℕ) (d : Fin (t + t + 1)) {a : ℕ} :
    PW (0 : Measure Unit) (pt0 a) fun v : Fin (a + a) → ℝ => rowF c t (rv v) (zv c Fs Gs v) d := by
  unfold rowF
  by_cases h1 : (d : ℕ) < t
  · simp only [if_pos h1]
    exact pw_dd H0.hc pw_rv (E := 3 * t + 2) (fun e _ => pw_zv_free H0 e) (by omega) (nulAt_zero _ _)
  simp only [if_neg h1]
  by_cases h2 : (d : ℕ) < t + t
  · simp only [if_pos h2]
    exact pw_x1 H0.hc pw_rv (E := 3 * t + 2) (fun e _ => pw_zv_free H0 e) (by omega) fun r _ => nulAt_zero _ _
  simp only [if_neg h2]
  exact pw_x1 H0.hc pw_rv (E := 3 * t + 2) (fun e _ => pw_zv_free H0 e) (by omega) fun r _ => nulAt_zero _ _

lemma pw0_rowG (H0 : Hyp0 c Fs Gs) (t : ℕ) (d : Fin (t + t + 1)) {a : ℕ} :
    PW (0 : Measure Unit) (pt0 a) fun v : Fin (a + a) → ℝ => rowG c t (rv v) (zv c Fs Gs v) d := by
  unfold rowG
  by_cases h1 : (d : ℕ) < t
  · simp only [if_pos h1]
    exact pw_dd H0.hc pw_rv (E := 3 * t + 2) (fun e _ => pw_zv_free H0 e) (by omega) (nulAt_zero _ _)
  simp only [if_neg h1]
  by_cases h2 : (d : ℕ) < t + t
  · simp only [if_pos h2]
    exact pw_x1 H0.hc pw_rv (E := 3 * t + 2) (fun e _ => pw_zv_free H0 e) (by omega) fun r _ => nulAt_zero _ _
  simp only [if_neg h2]
  exact pw_dd H0.hc pw_rv (E := 3 * t + 2) (fun e _ => pw_zv_free H0 e) (by omega) (nulAt_zero _ _)

end Free2

section Free3

variable {c : Cfg} {Fs Gs : OuterFns} (H0 : Hyp0 c Fs Gs) (T : ℕ)

include H0

/-- The limit of the forward outer average is Lipschitz in the outer history. -/
lemma Fform_pl_relu (t : ℕ) : ∃ L, PseudoLipschitz (Fform c T Fs Gs t) L 0 := by
  obtain ⟨hmeas, hmom⟩ := integrable_sq_of_pb (Φ := PhiF c T Fs Gs t)
    fun d => pb_of_pw0 H0 T (q := fun u z => rowF c t u z d) (pw0_rowF H0 t d)
  obtain ⟨B, L, -, hQ⟩ := regular_QF H0.hc.reg t
  rw [QF_tame] at hQ
  have h1 := Outer.outerLim_pl (stdPi (K T)) (PhiF c T Fs Gs t) hmeas.aemeasurable hmom hQ
  exact ⟨_, Outer.pl_comp_lip h1 (embA_pl t)⟩

lemma Gform_pl_relu (t : ℕ) : ∃ L, PseudoLipschitz (Gform c T Fs Gs t) L 0 := by
  obtain ⟨hmeas, hmom⟩ := integrable_sq_of_pb (Φ := PhiG c T Fs Gs t)
    fun d => pb_of_pw0 H0 T (q := fun u z => rowG c t u z d) (pw0_rowG H0 t d)
  obtain ⟨B, L, -, hQ⟩ := regular_QG H0.hc.reg t
  rw [QG_tame] at hQ
  have h1 := Outer.outerLim_pl (stdPi (K T)) (PhiG c T Fs Gs t) hmeas.aemeasurable hmom hQ
  exact ⟨_, Outer.pl_comp_lip h1 (embB_pl t)⟩

end Free3

/-! ### The constructed pair is Lipschitz -/

section Construct

variable {c : Cfg} (hc : RegR c) (T : ℕ)

include hc

/-- **The constructed outer functions are Lipschitz** (relu). -/
theorem outerPL_star_relu : OuterPL (Fstar c T) ∧ OuterPL (Gstar c T) := by
  have key : ∀ t, (∃ L, PseudoLipschitz (Fstar c T t) L 0) ∧ (∃ L, PseudoLipschitz (Gstar c T t) L 0) := by
    intro t
    induction t using Nat.strong_induction_on with
    | _ t ih =>
    have hF : OuterPL (pairF (trunc c T (2 * t))) := fun t' => by
      rw [pairF_trunc]
      split_ifs with h
      · exact (ih t' (by omega)).1
      · exact zero_pl
    have hG : OuterPL (pairG (trunc c T (2 * t))) := fun t' => by
      rw [pairG_trunc]
      split_ifs with h
      · exact (ih t' (by omega)).2
      · exact zero_pl
    have hFt : ∃ L, PseudoLipschitz (Fstar c T t) L 0 := by
      rw [Fstar_eq]
      exact Fform_pl_relu ⟨hc, hF, hG⟩ T t
    refine ⟨hFt, ?_⟩
    have hF' : OuterPL (pairF (trunc c T (2 * t + 1))) := fun t' => by
      rw [pairF_trunc]
      split_ifs with h
      · rcases (show t' < t ∨ t' = t by omega) with h' | rfl
        · exact (ih t' h').1
        · exact hFt
      · exact zero_pl
    have hG' : OuterPL (pairG (trunc c T (2 * t + 1))) := fun t' => by
      rw [pairG_trunc]
      split_ifs with h
      · exact (ih t' (by omega)).2
      · exact zero_pl
    rw [Gstar_eq]
    exact Gform_pl_relu ⟨hc, hF', hG'⟩ T t
  exact ⟨fun t => (key t).1, fun t => (key t).2⟩

end Construct

end TensorEngine.Programs.AdamRelu
