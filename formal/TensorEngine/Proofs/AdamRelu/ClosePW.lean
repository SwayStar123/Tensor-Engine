/- Closeness of the executed and the ideal relu Adam programs, part 1: the setting.

   As in `Programs/Adam/CloseBase.lean`, with the pseudo-Lipschitz calculus `GenPL` replaced by the piecewise one
   (`GenPW`: a row functional is piecewise-expressible at the top-stage limit point) and the law of large
   numbers for ideal rows by `ideal_lln_pw`. New here: closeness through the unit step
   (`CQ_heav`, from the tent averages of the ideal rows and the no-atom hypothesis), products with the bounded
   step, averages of products of two unbounded factors (`InProb.avg_mul_close`: act is unbounded for relu), and the
   outer events with piecewise limit rows (their finite second moments from `PB`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamRelu.Heav
import TensorEngine.Proofs.AdamRelu.IdealLLN
import TensorEngine.Proofs.Programs.Adam.CloseBase

open MeasureTheory ProbabilityTheory Filter Finset Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp GenX.NonSmooth Stab InProb
open Limits (PseudoLipschitz)

/-! ### Calculus of piecewise row functionals -/

section Calc

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns}

lemma GenPW.col (b : ℕ) : GenPW c T Fs Gs fun u _ => u b := pw_rv b

lemma GenPW.const (a : ℝ) : GenPW c T Fs Gs fun _ _ => a := PW.const a

lemma GenPW.add {q q' : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPW c T Fs Gs q) (hq' : GenPW c T Fs Gs q') :
    GenPW c T Fs Gs fun u z => q u z + q' u z := PW.add hq hq'

lemma GenPW.sub {q q' : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPW c T Fs Gs q) (hq' : GenPW c T Fs Gs q') :
    GenPW c T Fs Gs fun u z => q u z - q' u z := PW.sub hq hq'

lemma GenPW.mul {q q' : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPW c T Fs Gs q) (hq' : GenPW c T Fs Gs q') :
    GenPW c T Fs Gs fun u z => q u z * q' u z := PW.mul hq hq'

lemma GenPW.smul (a : ℝ) {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPW c T Fs Gs q) :
    GenPW c T Fs Gs fun u z => a * q u z := PW.smul a hq

lemma GenPW.fn {g : ℝ → ℝ} (hg : GenX.Lip g) {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPW c T Fs Gs q) :
    GenPW c T Fs Gs fun u z => g (q u z) := PW.fn hg hq

lemma GenPW.sq {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPW c T Fs Gs q) :
    GenPW c T Fs Gs fun u z => q u z ^ 2 :=
  PW.congr (fun v => (_root_.sq _).symm) (PW.mul hq hq)

lemma GenPW.pow4 {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPW c T Fs Gs q) :
    GenPW c T Fs Gs fun u z => q u z ^ 4 :=
  PW.congr (fun v => by ring) (PW.mul (PW.mul hq hq) (PW.mul hq hq))

lemma GenPW.vec {t : ℕ} {Q : Fin t → (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (h : ∀ r, GenPW c T Fs Gs (Q r))
    {g : (Fin t → ℝ) → ℝ} (hg : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz g L p) :
    GenPW c T Fs Gs fun u z => g fun r => Q r u z :=
  PW.comp hg (F := fun r v => Q r (rv v) (idealZ c Fs Gs (rv v) (mStar c T Fs Gs))) h

lemma GenPW.sum {t : ℕ} {Q : Fin t → (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (h : ∀ r, GenPW c T Fs Gs (Q r)) :
    GenPW c T Fs Gs fun u z => ∑ r, Q r u z :=
  PW.sum (F := fun r v => Q r (rv v) (idealZ c Fs Gs (rv v) (mStar c T Fs Gs))) h

variable (H : IdealHyp c T Fs Gs)

include H

lemma nullsK : NullsAt c Fs Gs (fun _ => mStar c T Fs Gs) (stdPi (K T)) (ptI c T Fs Gs (K T)) :=
  nullsAt_ptI H.hn le_rfl fun _ _ _ => rfl

/-- The frozen events are piecewise. -/
lemma zf_pw : ∀ e < K T, PW (stdPi (K T)) (ptI c T Fs Gs (K T)) fun v => idealZ c Fs Gs (rv v) (mStar c T Fs Gs) e :=
  fun e he => pw_idealZ H.hc H.hF H.hG (M := fun _ => mStar c T Fs Gs) (fun _ => PW.const _) (nullsK H) e he.le

lemma genPW_h1 {t : ℕ} (ht : t ≤ T) : GenPW c T Fs Gs fun u z => h1 c u z t :=
  pw_h1 H.hc (U := fun v => rv v) (Zs := fun v => idealZ c Fs Gs (rv v) (mStar c T Fs Gs)) pw_rv (E := K T)
    (zf_pw H) t (by unfold K; omega) (fun r hr => (nullsK H r (by unfold K; omega)).1)

lemma genPW_x1 {t : ℕ} (ht : t ≤ T) : GenPW c T Fs Gs fun u z => x1 c u z t :=
  pw_x1 H.hc (U := fun v => rv v) (Zs := fun v => idealZ c Fs Gs (rv v) (mStar c T Fs Gs)) pw_rv (E := K T)
    (zf_pw H) (by unfold K; omega) (fun r hr => (nullsK H r (by unfold K; omega)).1)

lemma genPW_h2 {t : ℕ} (ht : t ≤ T) : GenPW c T Fs Gs fun u z => h2 c u z t :=
  pw_h2 (U := fun v => rv v) (Zs := fun v => idealZ c Fs Gs (rv v) (mStar c T Fs Gs)) pw_rv (E := K T)
    (zf_pw H) (by unfold K; omega)

lemma genPW_vv {t : ℕ} (ht : t ≤ T) : GenPW c T Fs Gs fun u z => vv c u z t :=
  pw_vv H.hc (U := fun v => rv v) (Zs := fun v => idealZ c Fs Gs (rv v) (mStar c T Fs Gs)) pw_rv (E := K T)
    (zf_pw H) (by unfold K; omega)

lemma genPW_dd {t : ℕ} (ht : t ≤ T) : GenPW c T Fs Gs fun u z => dd c u z t :=
  pw_dd H.hc (U := fun v => rv v) (Zs := fun v => idealZ c Fs Gs (rv v) (mStar c T Fs Gs)) pw_rv (E := K T)
    (zf_pw H) (by unfold K; omega) (nullsK H t (by unfold K; omega)).2

lemma genPW_d1 {t : ℕ} (ht : t ≤ T) : GenPW c T Fs Gs fun u z => d1 c u z t :=
  pw_d1 (U := fun v => rv v) (Zs := fun v => idealZ c Fs Gs (rv v) (mStar c T Fs Gs)) pw_rv (E := K T)
    (zf_pw H) (by unfold K; omega)

lemma genPW_rowF {t : ℕ} (ht : t ≤ T) (d : Fin (t + t + 1)) : GenPW c T Fs Gs fun u z => rowF c t u z d := by
  unfold rowF
  by_cases h1 : (d : ℕ) < t
  · simp only [if_pos h1]
    exact genPW_dd H (by omega)
  simp only [if_neg h1]
  by_cases h2 : (d : ℕ) < t + t
  · simp only [if_pos h2]
    exact genPW_x1 H (by omega)
  simp only [if_neg h2]
  exact genPW_x1 H ht

lemma genPW_rowG {t : ℕ} (ht : t ≤ T) (d : Fin (t + t + 1)) : GenPW c T Fs Gs fun u z => rowG c t u z d := by
  unfold rowG
  by_cases h1 : (d : ℕ) < t
  · simp only [if_pos h1]
    exact genPW_dd H (by omega)
  simp only [if_neg h1]
  by_cases h2 : (d : ℕ) < t + t
  · simp only [if_pos h2]
    exact genPW_x1 H (by omega)
  simp only [if_neg h2]
  exact genPW_dd H ht

omit H

end Calc

/-! ### Measurability and growth of the limit row -/

section PBrow

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns} (H : IdealHyp c T Fs Gs)

include H

lemma pb_uStar (j : ℕ) : PB fun ξ => uStar c T Fs Gs ξ j := by
  by_cases hj : j < K T
  · have e : (fun ξ => uStar c T Fs Gs ξ j) = fun ξ => GenX.stG (aMat T) aTr (fun _ => 1) (pwFun (eφ H)) (K T)
        (thStar c T Fs Gs) ξ ⟨j, hj⟩ 0 := by
      funext ξ
      unfold uStar eg
      rw [dif_pos hj]
      show GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (K T) (thStar c T Fs Gs) ξ ⟨j, hj⟩
        = GenX.zG (aMat T) aTr (fun _ => 1) (pwFun (eφ H)) (K T) (thStar c T Fs Gs) ξ ⟨j, hj⟩
      exact (congrFun (congrFun (zG_pw H) ξ) ⟨j, hj⟩).symm
    rw [e]
    exact pb_stG (aMat T) aTr (fun _ => 1) (pwF_eφ H) (K T) (thStar c T Fs Gs) ⟨j, hj⟩ 0
  · have e : (fun ξ => uStar c T Fs Gs ξ j) = fun _ => (0 : ℝ) := by
      funext ξ
      unfold uStar eg
      rw [dif_neg hj]
    rw [e]
    exact PB.const 0

lemma pb_ptI (a : ℕ) (i : Fin (a + a)) : PB fun ξ => ptI c T Fs Gs a ξ i := by
  refine Fin.addCases (fun b => ?_) (fun j => ?_) i
  · simp only [ptI, Fin.append_left]
    exact PB.const _
  · simp only [ptI, Fin.append_right]
    exact pb_uStar H j

lemma GenPW.pb {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPW c T Fs Gs q) :
    PB fun ξ => q (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) := by
  obtain ⟨e, hwf, -, heq⟩ := hq
  have h := PB.eval (u := fun i ξ => ptI c T Fs Gs (K T) ξ i) (pb_ptI H (K T)) e hwf
  have e2 : (fun ξ => e.eval fun i => ptI c T Fs Gs (K T) ξ i)
      = fun ξ => q (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) := by
    funext ξ
    show e.eval (ptI c T Fs Gs (K T) ξ) = _
    rw [heq]
    simp only [rv_ptI_top]
    rfl
  rwa [e2] at h

omit H

end PBrow

/-! ### The ideal side: bounds and the step -/

section Ideal

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns} (H : IdealHyp c T Fs Gs)
  (hND : GenX.NonDegenerateG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T))

include H hND

lemma msBdd_iq_pw {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPW c T Fs Gs q) : MsBdd (iq c T Fs Gs q) :=
  (ideal_lln_pw H hND (D := 1) (q := fun _ => fun u z => q u z ^ 2) (fun _ => hq.sq)
    (f := fun v : Fin 1 → ℝ => v 0) (pseudoLipschitz_coord 0)).bdd

lemma bdd4_iq_pw {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : GenPW c T Fs Gs q) : Bdd4 (iq c T Fs Gs q) :=
  (ideal_lln_pw H hND (D := 1) (q := fun _ => fun u z => q u z ^ 4) (fun _ => hq.pow4)
    (f := fun v : Fin 1 → ℝ => v 0) (pseudoLipschitz_coord 0)).bdd

/-- The output moment f_t of the ideal program converges (t ≤ T). -/
lemma fI_lim_pw {t : ℕ} (ht : t ≤ T) : ToConst (outI c T Fs Gs t)
    (∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
      * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t) ∂(stdPi (K T))) :=
  ideal_lln_pw H hND (D := 1) (q := fun _ => fun u z => vv c u z t * c.act (h2 c u z t))
    (fun _ => (genPW_vv H ht).mul ((genPW_h2 H ht).fn (by rw [H.hc.act]; exact lip_relu)))
    (f := fun v : Fin 1 → ℝ => v 0) (pseudoLipschitz_coord 0)

/-- **Closeness through a step**: if q is close and its limit has no atom at 0, so is its step. -/
lemma CQ_heav {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hcq : CQ c T Fs Gs q) (hq : GenPW c T Fs Gs q)
    (h0 : stdPi (K T) {ξ | q (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) = 0} = 0) :
    CQ c T Fs Gs fun u z => heav (q u z) := by
  refine close_heav hcq (fun ε hε => ?_)
  obtain ⟨δ, hδ, hint⟩ := exists_tent_small (μ := stdPi (K T))
    (g := fun ξ => q (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)) (hq.pb H).1 h0 hε
  refine ⟨δ, hδ, ∫ ξ, tent δ (q (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)) ∂(stdPi (K T)), hint, ?_⟩
  obtain ⟨L, p, hpl⟩ := pl_fn (lip_tent hδ)
  exact ideal_lln_pw H hND (D := 1) (q := fun _ => q) (fun _ => hq)
    (f := fun v : Fin 1 → ℝ => tent δ (v 0)) hpl

end Ideal

end TensorEngine.Programs.AdamRelu
