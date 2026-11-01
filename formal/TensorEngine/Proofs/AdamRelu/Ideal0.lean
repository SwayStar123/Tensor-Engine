/- The ideal relu Adam program without the no-atom hypothesis: well-formed piecewise expressions only.

   With the zero measure every unit step is allowed (`PW` with μ = 0 asks only for well-formedness), so for ANY
   Lipschitz pair (Fs, Gs) the nonlinearities of the ideal program are evaluations of well-formed piecewise
   expressions `eφ0`, `eψ0` with `pwFun eφ0 = idealPhi`, `pwFun eψ0 = idealPsi` (for every instruction, not only the
   first K T). Consequences used later: the moment integrands are measurable (`measurable_psi_zG0`), the limit row
   map is measurable with polynomial growth (`pb_uStar0`), so the rows of the outer events have a finite second
   moment (`pb_rowF0`, `pb_rowG0`), which gives the Lipschitz limit outer functions of the relu program
   (`Exist.lean`), and the pivot machinery of the piecewise master theorem (`NonSmooth.pivot_ne_pw`) applies
   (`Pivots.lean`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamRelu.IdealSetup

open MeasureTheory ProbabilityTheory Finset Filter Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

/-- The hypotheses of the kink-free ideal program: relu configuration, Lipschitz limit outer functions. -/
structure Hyp0 (c : Cfg) (Fs Gs : OuterFns) : Prop where
  hc : RegR c
  hF : OuterPL Fs
  hG : OuterPL Gs

/-- The zero set of anything is null for the zero measure. -/
lemma nulAt_zero {d : ℕ} {Ω : Type*} [MeasurableSpace Ω] (pt : Ω → Fin d → ℝ) (f : (Fin d → ℝ) → ℝ) :
    NulAt (0 : Measure Ω) pt f := by
  unfold NulAt
  simp

section Free

variable {c : Cfg} {Fs Gs : OuterFns} (H0 : Hyp0 c Fs Gs) {a : ℕ}

include H0

/-- The point map of the kink-free statements. -/
abbrev pt0 (a : ℕ) : Unit → Fin (a + a) → ℝ := fun _ => 0

/-- **Every ideal event is piecewise-expressible without kink hypothesis** (all e, any stage a). -/
theorem pw_zv_free : ∀ e, PW (0 : Measure Unit) (pt0 a) fun v => zv c Fs Gs v e := by
  intro e
  induction e using Nat.strong_induction_on with
  | _ e ih =>
  have hZ : ∀ e' < e, PW (0 : Measure Unit) (pt0 a) fun v => zv c Fs Gs v e' := fun e' he' => ih e' he'
  have hq : (fun v : Fin (a + a) → ℝ => zv c Fs Gs v e)
      = fun v => evIdeal c Fs Gs (rv v) (mv v) (zv c Fs Gs v) e := funext fun v => idealZ_eq Fs Gs _ _ e
  rw [hq]
  unfold evIdeal
  have := Nat.div_mul_le_self e 3
  have := Nat.mod_add_div e 3
  by_cases h0 : e % 3 = 0
  · simp only [if_pos h0]
    obtain ⟨L, hL⟩ := H0.hF (e / 3)
    refine PW.comp ⟨L, 0, hL⟩ (F := fun (r : Fin (e / 3)) v => dd c (rv v) (zv c Fs Gs v) r) fun r => ?_
    have := r.isLt
    exact pw_dd H0.hc pw_rv hZ (by omega) (nulAt_zero _ _)
  simp only [if_neg h0]
  by_cases h1 : e % 3 = 1
  · simp only [if_pos h1]
    exact pw_mv _
  simp only [if_neg h1]
  obtain ⟨L, hL⟩ := H0.hG (e / 3)
  refine PW.comp ⟨L, 0, hL⟩ (F := fun (r : Fin (e / 3)) v => x1 c (rv v) (zv c Fs Gs v) r) fun r => ?_
  have := r.isLt
  exact pw_x1 H0.hc pw_rv hZ (by omega) fun r' hr' => nulAt_zero _ _

theorem exists_phi0 (k : ℕ) : ∃ e : PExpr (k + k), e.WF ∧ ∀ v, e.eval v = phiRow c k (rv v) (zv c Fs Gs v) := by
  obtain ⟨e, h1, -, h3⟩ := pw_phiRow H0.hc (μ := (0 : Measure Unit)) (pt := pt0 k)
    (U := fun v => rv v) (Zs := fun v => zv c Fs Gs v) pw_rv (E := k) (fun e _ => pw_zv_free H0 e) k
    (by omega) (fun r _ => ⟨nulAt_zero _ _, nulAt_zero _ _⟩)
  exact ⟨e, h1, h3⟩

theorem exists_psi0 (k : ℕ) : ∃ e : PExpr (k + k), e.WF ∧ ∀ v, e.eval v = psiRow c k (rv v) (zv c Fs Gs v) := by
  obtain ⟨e, h1, -, h3⟩ := pw_psiRow H0.hc (μ := (0 : Measure Unit)) (pt := pt0 k)
    (U := fun v => rv v) (Zs := fun v => zv c Fs Gs v) pw_rv (E := k) (fun e _ => pw_zv_free H0 e) k
    (by omega)
  exact ⟨e, h1, h3⟩

/-- The kink-free expressions of the ideal program's nonlinearities. -/
def eφ0 (k : ℕ) : PExpr (k + k) := Classical.choose (exists_phi0 H0 k)

def eψ0 (k : ℕ) : PExpr (k + k) := Classical.choose (exists_psi0 H0 k)

lemma pwF_eφ0 : PWF (eφ0 H0) := fun k => (Classical.choose_spec (exists_phi0 H0 k)).1

lemma pwF_eψ0 : PWF (eψ0 H0) := fun k => (Classical.choose_spec (exists_psi0 H0 k)).1

lemma pwFun_eφ0 : pwFun (eφ0 H0) = idealPhi c Fs Gs := by
  funext k m u
  unfold pwFun eφ0
  rw [(Classical.choose_spec (exists_phi0 H0 k)).2]
  simp only [zv, rv_append, mv_append]
  rfl

lemma pwFun_eψ0 : pwFun (eψ0 H0) = idealPsi c Fs Gs := by
  funext k m u
  unfold pwFun eψ0
  rw [(Classical.choose_spec (exists_psi0 H0 k)).2]
  simp only [zv, rv_append, mv_append]
  rfl

/-- The moment integrands of the ideal program are measurable along every row map. -/
lemma measurable_psi_zG0 {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (k : ℕ) (m : Fin k → ℝ) (θ : GenX.ParG k) :
    Measurable fun u : Fin k → ℝ => idealPsi c Fs Gs k m (GenX.zG mat tr (fun _ => 1) (idealPhi c Fs Gs) k θ u) := by
  rw [← pwFun_eφ0 H0, ← pwFun_eψ0 H0]
  exact (measurable_pwFun (pwF_eψ0 H0) k m).comp (measurable_pi_iff.2 fun j =>
    measurable_stG mat tr _ _ (fun a m => measurable_pwFun (pwF_eφ0 H0) a m) k θ j 0)

end Free

end TensorEngine.Programs.AdamRelu
