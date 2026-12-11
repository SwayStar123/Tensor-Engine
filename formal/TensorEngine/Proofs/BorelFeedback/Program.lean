-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Envelope
import TensorEngine.Proofs.Programs.General.X.MCalc
import TensorEngine.Proofs.Programs.Measurable.Moments
import TensorEngine.Proofs.Programs.Measurable.RowConcentration

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (limLaw stepRow qStar cStar retained PolyBounded)

/-- The interleaved scalar instructions; a constant is a constant scalar map. -/
inductive Scalar (k l : ℕ) where
  | moment (ψ : Row k × Row l → ℝ)
  | map (Φ : Row l → ℝ)

/-- A square program, with each scalar scheduled immediately after its indicated G-prefix. -/
structure Program (M L : ℕ) where
  mat : ℕ → Fin M
  tr : ℕ → Bool
  time : Fin L → ℕ
  ordered : Monotone time
  scalar : (j : Fin L) → Scalar (time j) j.val
  φ : (k : ℕ) → Row k × ({j : Fin L // time j ≤ k} → ℝ) → ℝ

variable {M L : ℕ}

/-- Restrict a full scalar vector to the scalars visible to the instruction. -/
def Program.input (P : Program M L) (k : ℕ) (u : Row k) (t : Row L) : ℝ :=
  P.φ k (u, fun j => t j.val)

/-- Keep the first j scalars. -/
def prior (j : Fin L) (t : Row L) : Row j.val :=
  fun i => t (Fin.castLT i (i.isLt.trans j.isLt))

/-- Square empirical averaging is the full-width P76 window. -/
abbrev avg {n : ℕ} (f : Fin n → ℝ) : ℝ := Programs.Measurable.winAvg n f

/-- Run the scalar instructions in order on an already executed row prefix. -/
def Program.evalScalars (P : Program M L) {n k : ℕ} (G : Fin n → Row k) : Row L :=
  Fin.foldl L (fun t j =>
    if h : P.time j ≤ k then
      Function.update t j (match P.scalar j with
        | .map Φ => Φ (prior j t)
        | .moment ψ => avg fun i => ψ (GenX.restrRow h (G i), prior j t))
    else t) 0

/-- A feedback instruction is an input map of the entire G-prefix, not a row-weighted frozen input. -/
def Program.X (P : Program M L) : GenX.InMap := fun k G i =>
  P.input k (G i) (P.evalScalars G)

/-- Matrix-space execution, using the repository's normalized Gaussian weights. -/
def Program.run (P : Program M L) (n k : ℕ) := GenX.gvarsT P.mat P.tr P.X n k

/-- Integrate moments in one scalar block against the current population row law. -/
def Program.popScalars (P : Program M L) {k : ℕ} (μ : Measure (Row k)) (initial : Row L) : Row L :=
  Fin.foldl L (fun t j =>
    if h : P.time j = k then
      Function.update t j (match P.scalar j with
        | .map Φ => Φ (prior j t)
        | .moment ψ => ∫ u, ψ (GenX.restrRow h.le u, prior j t) ∂μ)
    else t) initial

/-- Population state: the current law, computed scalars, and previously frozen inputs. -/
structure Population (L k : ℕ) where
  law : Measure (Row k)
  θ : Row L
  frozen : (j : ℕ) → Row j → ℝ

/-- Construct the population recursion with the existing Gaussian regression step. -/
def Program.pop (P : Program M L) : (k : ℕ) → Population L k
  | 0 =>
    let μ : Measure (Row 0) := Measure.dirac Fin.elim0
    ⟨μ, P.popScalars μ 0, fun _ _ => 0⟩
  | k + 1 =>
    let old := P.pop k
    let φ : (j : ℕ) → Row j → ℝ := fun j =>
      if h : j = k then fun u => P.input k (cast (congrArg Row h) u) old.θ else old.frozen j
    let μ := (old.law.prod (gaussianReal 0 1)).map (stepRow P.mat P.tr 1 φ 1 old.law)
    ⟨μ, P.popScalars μ old.θ, φ⟩

/-- Freeze each input at the scalar vector available to that input. -/
def Program.freeze (P : Program M L) (k : ℕ) (u : Row k) : ℝ := P.input k u (P.pop k).θ

/-- Joint Borel measurability and frozen growth, with scalar maps continuous at their limit. -/
structure Standing (P : Program M L) (K : ℕ) : Prop where
  input : ∀ k, k < K → Measurable (P.φ k)
  inputGrowth : ∀ k, k < K → PolyBounded (P.freeze k)
  time : ∀ j, P.time j ≤ K
  scalar : ∀ j, match P.scalar j with
    | .map Φ => Measurable Φ ∧ ContinuousAt Φ (prior j (P.pop (P.time j)).θ)
    | .moment ψ => Measurable ψ ∧ PolyBounded (fun u => ψ (u, prior j (P.pop (P.time j)).θ))

/-- Population innovation variance at G-instruction k. -/
def Program.pivot (P : Program M L) (k : ℕ) : ℝ :=
  qStar P.mat P.tr 1 P.freeze (P.pop k).law

/-- Retained population inputs in the class of G-instruction k. -/
def Program.same (P : Program M L) (k : ℕ) : Finset ℕ :=
  retained P.mat P.tr 1 P.freeze (P.pop k).law (cls P.mat P.tr k)

/-- Population zero-step regression coefficients. -/
def Program.coef (P : Program M L) (k : ℕ) : ℕ → ℝ := cStar P.mat P.tr 1 P.freeze (P.pop k).law

/-- Interpret an earlier input at a longer row and a full scalar vector. -/
def Program.inputAt (P : Program M L) {k : ℕ} (a : ℕ) (u : Row k) (t : Row L) : ℝ :=
  if h : a ≤ k then P.input a (GenX.restrRow h u) t else 0

/-- The empirical terminal average as a function of executed rows. -/
def Program.stat (P : Program M L) {n k : ℕ} (F : Row k × Row L → ℝ) (G : Fin n → Row k) : ℝ :=
  avg fun i => F (G i, P.evalScalars G)

/-- The frozen population expectation of a row observable. -/
def Program.center (P : Program M L) {k : ℕ} (F : Row k × Row L → ℝ) : ℝ :=
  ∫ u, F (u, (P.pop k).θ) ∂(P.pop k).law

end TensorEngine.BorelFeedback
