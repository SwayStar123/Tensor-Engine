/- Piecewise-expressible functions (`PW μ pt f`: a well-formed `PExpr` evaluating to f whose kinks have no atom along
   pt under μ; with μ = 0 well-formedness only), their calculus, act' = e applied to a piecewise function (`PW.expr`),
   and Lipschitz expressions (`PExpr.LipWF`), through which mean-square closeness passes. -/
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

lemma noKinkAlong_of_eq {μ : Measure Ω} {pt : Ω → Fin d → ℝ} {e : PExpr 1} {f : (Fin d → ℝ) → ℝ} {g : Ω → ℝ}
    (hfg : ∀ ω, f (pt ω) = g ω) (hk : e.NoKinkAtom μ fun ω => ![g ω]) : NoKinkAlong μ pt e f := by
  unfold NoKinkAlong
  rwa [show (fun ω => ![f (pt ω)]) = fun ω => ![g ω] from funext fun ω => by rw [hfg ω]]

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

lemma PW.sum_range {n : ℕ} {F : ℕ → (Fin d → ℝ) → ℝ} (hF : ∀ b < n, PW μ pt (F b)) :
    PW μ pt fun v => ∑ b ∈ Finset.range n, F b v :=
  (PW.sum (F := fun b : Fin n => F b) fun b => hF b b.isLt).congr fun v =>
    Fin.sum_univ_eq_sum_range (fun b => F b v) n

lemma PW.div_const (hf : PW μ pt f) (a : ℝ) : PW μ pt fun v => f v / a :=
  (hf.mul (PW.const (1 / a))).congr fun _ => mul_one_div _ _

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

/-- act' = g with g the expression e of one variable: g applied to a piecewise function, no atom of e along f. -/
lemma PW.dact {e : PExpr 1} {g : ℝ → ℝ} (he : e.WF) (hg : ∀ x, e.eval ![x] = g x) (hf : PW μ pt f)
    (hk : NoKinkAlong μ pt e f) : PW μ pt fun v => g (f v) :=
  (hf.expr he hk).congr fun _ => hg _

end Calc

end TensorEngine.Programs.GenX.NonSmooth
