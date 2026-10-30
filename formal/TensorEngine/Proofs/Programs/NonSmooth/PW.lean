/- Piecewise-expressible functions (`PW`): the semantic form of `PExpr` used to build the test functions and the
   nonlinearities of the Adam programs with a non-smooth act'.

   `PW μ pt f` says that f, a function of d real variables, is the evaluation of a well-formed piecewise
   expression (`PExpr`: variables, pseudo-Lipschitz functions of finitely many expressions, unit steps) whose
   kinks have no atom at 0 along the point map pt under μ (the hypothesis of the piecewise master theorem). It is
   closed under pseudo-Lipschitz maps and under an expression e of one variable whose kinks have no atom along f
   (`PW.expr`: act' = e applied to a pre-activation); with μ = 0 every step is allowed (well-formedness only).

   act' is given as such an e. Closeness in mean square passes through it when every function node is Lipschitz
   (`PExpr.LipWF`): `fnE act' (var 0)` for a Lipschitz act' (no step), `step (var 0)` for relu' (`noKink_step_var`). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.NonSmooth.FrozenPW
import TensorEngine.Proofs.Programs.NonSmooth.TrainEval

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

section Def

variable {d : ℕ} {Ω : Type*} [MeasurableSpace Ω]

/-- f is a well-formed piecewise expression of the d variables whose kinks have no atom along pt under μ. -/
def PW (μ : Measure Ω) (pt : Ω → Fin d → ℝ) (f : (Fin d → ℝ) → ℝ) : Prop :=
  ∃ e : PExpr d, e.WF ∧ e.NoKinkAtom μ pt ∧ ∀ v, e.eval v = f v

/-- The expression e of one variable has no kink atom along f (evaluated at pt). -/
def NoKinkAlong (μ : Measure Ω) (pt : Ω → Fin d → ℝ) (e : PExpr 1) (f : (Fin d → ℝ) → ℝ) : Prop :=
  e.NoKinkAtom μ fun ω => ![f (pt ω)]

lemma PExpr.noKinkAtom_zero {d' : ℕ} (u : Ω → Fin d' → ℝ) (e : PExpr d') : e.NoKinkAtom (0 : Measure Ω) u := by
  induction e with
  | var => trivial
  | comp g args ih => exact ih
  | step κ ih => exact ⟨ih, rfl⟩

/-- Every function node is Lipschitz (pseudo-Lipschitz of degree 0). -/
def PExpr.LipWF : PExpr d → Prop
  | .var _ => True
  | .comp g args => (∃ L, PseudoLipschitz g L 0) ∧ ∀ i, LipWF (args i)
  | .step κ => LipWF κ

lemma PExpr.LipWF.wf {e : PExpr d} (h : e.LipWF) : e.WF := by
  induction e with
  | var => trivial
  | comp g args ih => exact ⟨⟨h.1.choose, 0, h.1.choose_spec⟩, fun i => ih i (h.2 i)⟩
  | step κ ih => exact ih h

end Def

section Calc

variable {d : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {pt : Ω → Fin d → ℝ} {f g : (Fin d → ℝ) → ℝ}

lemma PW.var (j : Fin d) : PW μ pt fun v => v j := ⟨PExpr.var j, trivial, trivial, fun _ => rfl⟩

lemma PW.const (c : ℝ) : PW μ pt fun _ => c := ⟨cstE c, wf_cstE c, noKink_cstE μ pt c, fun _ => rfl⟩

lemma PW.congr (h : ∀ v, f v = g v) (hf : PW μ pt f) : PW μ pt g := by
  obtain ⟨e, h1, h2, h3⟩ := hf
  exact ⟨e, h1, h2, fun v => (h3 v).trans (h v)⟩

lemma PW.comp {r : ℕ} {h : (Fin r → ℝ) → ℝ} (hh : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz h L p)
    {F : Fin r → (Fin d → ℝ) → ℝ} (hF : ∀ i, PW μ pt (F i)) : PW μ pt fun v => h fun i => F i v := by
  choose e h1 h2 h3 using hF
  exact ⟨PExpr.comp h e, ⟨hh, h1⟩, h2, fun v => by simp [PExpr.eval, h3]⟩

lemma PW.sub (hf : PW μ pt f) (hg : PW μ pt g) : PW μ pt fun v => f v - g v := by
  have h := PW.comp ⟨_, _, pl_sub2⟩ (F := ![f, g]) (fun i => by fin_cases i <;> assumption)
  simpa using h

lemma PW.mul (hf : PW μ pt f) (hg : PW μ pt g) : PW μ pt fun v => f v * g v := by
  obtain ⟨L, p, hp⟩ := pl_mul2
  have h := PW.comp ⟨L, p, hp⟩ (F := ![f, g]) (fun i => by fin_cases i <;> assumption)
  simpa using h

lemma PW.sum {n : ℕ} {F : Fin n → (Fin d → ℝ) → ℝ} (hF : ∀ i, PW μ pt (F i)) : PW μ pt fun v => ∑ i, F i v :=
  PW.comp ⟨_, _, pl_sum n⟩ hF

lemma PW.fn {h : ℝ → ℝ} (hh : Lip h) (hf : PW μ pt f) : PW μ pt fun v => h (f v) :=
  PW.comp (pl_fn hh) (F := fun _ : Fin 1 => f) fun _ => hf

/-- **An expression of one variable applied to a piecewise function** is piecewise when its kinks have no atom
    along f. -/
lemma PW.expr {e : PExpr 1} (he : e.WF) (hf : PW μ pt f) (hk : NoKinkAlong μ pt e f) :
    PW μ pt fun v => e.eval ![f v] := by
  obtain ⟨ef, h1, h2, h3⟩ := hf
  have hs : ∀ v, (fun j => (![ef] j).eval v) = ![f v] := fun v => by
    funext j
    fin_cases j
    exact h3 v
  refine ⟨e.subst ![ef], PExpr.wf_subst (fun j => by fin_cases j; exact h1) e he,
    PExpr.noKinkAtom_subst (fun j => by fin_cases j; exact h2) e ?_, fun v => by rw [PExpr.eval_subst, hs]⟩
  rwa [show (fun ω j => (![ef] j).eval (pt ω)) = fun ω => ![f (pt ω)] from funext fun ω => hs (pt ω)]

end Calc

/-! ### act' as an expression -/

section Act

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {u : Ω → Fin 1 → ℝ}

lemma lipWF_fnE {g : ℝ → ℝ} (hg : Lip g) : (fnE g (.var 0 : PExpr 1)).LipWF := by
  obtain ⟨L, hL0, hL⟩ := hg
  refine ⟨⟨L, fun v v' => ?_⟩, fun i => by fin_cases i; trivial⟩
  simp only [pow_zero, mul_one]
  refine (hL _ _).trans ?_
  gcongr
  simpa [Real.norm_eq_abs] using norm_le_pi_norm (v - v') 0

lemma noKink_fnE (g : ℝ → ℝ) : (fnE g (.var 0 : PExpr 1)).NoKinkAtom μ u := fun i => by
  fin_cases i
  trivial

lemma noKink_step_var : (PExpr.step (.var 0 : PExpr 1)).NoKinkAtom μ u ↔ μ {ω | u ω 0 = 0} = 0 :=
  ⟨fun h => h.2, fun h => ⟨trivial, h⟩⟩

end Act

end TensorEngine.Programs.GenX.NonSmooth
