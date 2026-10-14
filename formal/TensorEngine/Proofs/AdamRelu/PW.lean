/- Piecewise-expressible functions (`PW`): the semantic form of `NonSmooth.PExpr` used to build the test
   functions and the nonlinearities of the relu Adam program.

   `PW μ pt f` says that f, a function of d real variables, is the evaluation of a well-formed piecewise
   expression (`PExpr`: variables, pseudo-Lipschitz functions of finitely many expressions, unit steps) whose
   kinks have no atom at 0 along the point map pt under μ (the hypothesis of the piecewise master theorem). It is
   closed under pseudo-Lipschitz maps and under the unit step of a function whose zero set along pt is μ-null
   (`NulAt`); with μ = 0 every step is allowed (a statement about well-formedness only). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.NonSmooth.TrainEval

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

section Def

variable {d : ℕ} {Ω : Type*} [MeasurableSpace Ω]

/-- f is a well-formed piecewise expression of the d variables whose kinks have no atom along pt under μ. -/
def PW (μ : Measure Ω) (pt : Ω → Fin d → ℝ) (f : (Fin d → ℝ) → ℝ) : Prop :=
  ∃ e : PExpr d, e.WF ∧ e.NoKinkAtom μ pt ∧ ∀ v, e.eval v = f v

/-- The zero set of f along pt is μ-null. -/
def NulAt (μ : Measure Ω) (pt : Ω → Fin d → ℝ) (f : (Fin d → ℝ) → ℝ) : Prop := μ {ω | f (pt ω) = 0} = 0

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

lemma PW.step (hf : PW μ pt f) (h0 : NulAt μ pt f) : PW μ pt fun v => heav (f v) := by
  obtain ⟨e, h1, h2, h3⟩ := hf
  refine ⟨PExpr.step e, h1, ⟨h2, ?_⟩, fun v => by simp [PExpr.eval, h3]⟩
  have : {ω | e.eval (pt ω) = 0} = {ω | f (pt ω) = 0} := by
    ext ω
    simp [h3]
  rw [this]
  exact h0

lemma PW.add (hf : PW μ pt f) (hg : PW μ pt g) : PW μ pt fun v => f v + g v := by
  have h := PW.comp ⟨_, _, pl_add2⟩ (F := ![f, g]) (fun i => by fin_cases i <;> assumption)
  simpa using h

lemma PW.sub (hf : PW μ pt f) (hg : PW μ pt g) : PW μ pt fun v => f v - g v := by
  have h := PW.comp ⟨_, _, pl_sub2⟩ (F := ![f, g]) (fun i => by fin_cases i <;> assumption)
  simpa using h

lemma PW.mul (hf : PW μ pt f) (hg : PW μ pt g) : PW μ pt fun v => f v * g v := by
  obtain ⟨L, p, hp⟩ := pl_mul2
  have h := PW.comp ⟨L, p, hp⟩ (F := ![f, g]) (fun i => by fin_cases i <;> assumption)
  simpa using h

lemma PW.smul (c : ℝ) (hf : PW μ pt f) : PW μ pt fun v => c * f v := (PW.const c).mul hf

lemma PW.sum {n : ℕ} {F : Fin n → (Fin d → ℝ) → ℝ} (hF : ∀ i, PW μ pt (F i)) : PW μ pt fun v => ∑ i, F i v :=
  PW.comp ⟨_, _, pl_sum n⟩ hF

lemma PW.fn {h : ℝ → ℝ} (hh : Lip h) (hf : PW μ pt f) : PW μ pt fun v => h (f v) :=
  PW.comp (pl_fn hh) (F := fun _ : Fin 1 => f) fun _ => hf

end Calc

end TensorEngine.Programs.AdamRelu
