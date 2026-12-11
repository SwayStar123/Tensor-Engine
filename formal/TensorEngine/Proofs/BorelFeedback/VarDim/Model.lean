import TensorEngine.Proofs.BorelFeedback.Pivots
import TensorEngine.Proofs.VardimRate.BorelBox

open Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

/-- Interleaved feedback instructions with rectangular matrix and moment classes. -/
structure Program (C : Type) (M L : ℕ) extends BorelFeedback.Program M L where
  source : Fin M → C
  target : Fin M → C
  momentClass : Fin L → C

variable {C : Type} {M L : ℕ} (P : Program C M L)

/-- The active input window of a G-instruction. -/
def Program.inputClass (k : ℕ) : C := if P.tr k then P.target (P.mat k) else P.source (P.mat k)

/-- The active output window of a G-instruction. -/
def Program.outputClass (k : ℕ) : C := if P.tr k then P.source (P.mat k) else P.target (P.mat k)

/-- Observables at class c read its coordinates through this zero mask. -/
def Program.mask [DecidableEq C] (c : C) {k : ℕ} (u : Row k) : Row k :=
  fun j => if P.outputClass j = c then u j else 0

/-- Convention I scales by the matrix source; Convention II by the instruction input. -/
inductive Convention where
  | source
  | input
  | hybrid (inputScaled : Finset ℕ)

/-- Which width normalizes the entries of an instruction. -/
def Program.normalizer (v : Convention) (k : ℕ) : C :=
  match v with
  | .source => P.source (P.mat k)
  | .input => P.inputClass k
  | .hybrid A => if (P.mat k).val ∈ A then P.inputClass k else P.source (P.mat k)

/-- Population class and Stein factors in the P76 recursion. -/
structure Scales where
  σ : ℕ → ℝ
  γ : ℕ → ℝ

/-- The population parameters for Convention I at a positive ratio vector. -/
def Program.balanced (ρ : C → ℝ) : Scales :=
  ⟨fun k => √(ρ (P.inputClass k) / ρ (P.source (P.mat k))),
    fun k => √(ρ (P.inputClass k) / ρ (P.outputClass k))⟩

variable [DecidableEq C]

/-- The row gate applied only to its input class. -/
def Program.gate (k : ℕ) (u : Row k) (t : Row L) : ℝ :=
  P.toProgram.input k (P.mask (P.inputClass k) u) t

/-- The population scalar block using the specified class marginals. -/
def Program.momentBlock {k : ℕ} (μ : Measure (Row k)) (initial : Row L) (seed : Fin L → Option ℝ := fun _ => none) : Row L :=
  Fin.foldl L (fun t j =>
    if h : P.time j = k then
      Function.update t j (match seed j with
        | some a => a
        | none => match P.scalar j with
          | .map Φ => Φ (prior j t)
          | .moment ψ => ∫ u, ψ (GenX.restrRow h.le (P.mask (P.momentClass j) u), prior j t) ∂μ)
    else t) initial

/-- The population stage, with deterministic initial scalar overrides. -/
def Program.popWith (p : Scales) (seed : Fin L → Option ℝ) : (k : ℕ) → Population L k
  | 0 =>
    let μ : Measure (Row 0) := Measure.dirac Fin.elim0
    ⟨μ, P.momentBlock μ 0 seed, fun _ _ => 0⟩
  | k + 1 =>
    let old := popWith p seed k
    let φ : (j : ℕ) → Row j → ℝ := fun j =>
      if h : j = k then fun u => P.gate k (cast (congrArg Row h) u) old.θ else old.frozen j
    let μ := (old.law.prod (gaussianReal 0 1)).map (stepRow P.mat P.tr p.σ φ p.γ old.law)
    ⟨μ, P.momentBlock μ old.θ seed, φ⟩

/-- The ordinary population stage (without varying initial scalars). -/
abbrev Program.pop (p : Scales) := P.popWith p (fun _ => none)

/-- The frozen class-masked gates. -/
def Program.freeze (p : Scales) (k : ℕ) (u : Row k) : ℝ := P.gate k u (P.pop p k).θ

/-- The population residual variance at the next matrix use. -/
def Program.pivot (p : Scales) (k : ℕ) : ℝ := qStar P.mat P.tr p.σ (P.freeze p) (P.pop p k).law

/-- The retained inputs for an orientation in the preceding prefix. -/
def Program.keep (p : Scales) (k : ℕ) (w : Fin (2*M)) : Finset ℕ :=
  retained P.mat P.tr p.σ (P.freeze p) (P.pop p k).law w

/-- The population same-orientation regression. -/
def Program.coef (p : Scales) (k : ℕ) : ℕ → ℝ :=
  cStar P.mat P.tr p.σ (P.freeze p) (P.pop p k).law

/-- The population opposite-orientation regression. -/
def Program.stein (p : Scales) (k : ℕ) : ℕ → ℝ :=
  dStar P.mat P.tr p.σ (P.freeze p) p.γ (P.pop p k).law

/-- The population class law is a mask pushforward, not a conditional law. -/
def Program.classLaw (p : Scales) (k : ℕ) (c : C) := (P.pop p k).law.map (P.mask c)

/-- The population expectation of the feedback observable. -/
def Program.realLimit (p : Scales) {k : ℕ} (c : C) (f : Row k × Row L → ℝ) :=
  ∫ u, f (P.mask c u, (P.pop p k).θ) ∂(P.pop p k).law

variable [Fintype C] [Nonempty C]

/-- The padded width of a positive width profile. -/
abbrev Width (n : PosProfile C) := outerWidth n.1

/-- A padded iid matrix sample; only active rectangles are used by the original program. -/
abbrev Draw (M : ℕ) (n : PosProfile C) := Idx M (Width n) → ℝ

/-- Evaluate interleaved scalars with each moment averaged over its own active window. -/
def Program.scalarsWith (n : PosProfile C) (seed : Fin L → Option ℝ)
    {k N : ℕ} (G : Fin N → Row k) : Row L :=
  Fin.foldl L (fun t j =>
    if h : P.time j ≤ k then
      Function.update t j (match seed j with
        | some a => a
        | none => match P.scalar j with
          | .map Φ => Φ (prior j t)
          | .moment ψ => winAvg (n.1 (P.momentClass j))
              (fun i => ψ (GenX.restrRow h (P.mask (P.momentClass j) (G i)), prior j t)))
    else t) 0

/-- Ordinary finite-width scalars. -/
abbrev Program.scalars (n : PosProfile C) {k : ℕ} (G : Fin (Width n) → Row k) :=
  P.scalarsWith n (fun _ => none) G

/-- The padded matrix action keeps inputs outside their active windows zero. -/
def Program.paddedWith (v : Convention) (n : PosProfile C) (seed : Fin L → Option ℝ) : GenX.InMap :=
  fun k G i =>
    if i.val < n.1 (P.inputClass k) then
      √((Width n : ℝ) / n.1 (P.normalizer v k)) *
        P.gate k (G i) (P.scalarsWith n seed G)
    else 0

/-- Execution on the common iid padded array. -/
def Program.run (v : Convention) (n : PosProfile C) (k : ℕ) :=
  GenX.gvarsT P.mat P.tr (P.paddedWith v n (fun _ => none)) (Width n) k

/-- The empirical average of a class observable on the active window. -/
def Program.average (v : Convention) (n : PosProfile C) {k : ℕ} (c : C)
    (f : Row k × Row L → ℝ) (W : Draw M n) : ℝ :=
  let G := P.run v n k W
  winAvg (n.1 c) fun i => f (P.mask c (G i), P.scalars n G)

/-- The program's terminal scalar vector on the iid matrix sample. -/
def Program.parameters (v : Convention) (n : PosProfile C) (k : ℕ) (W : Draw M n) : Row L :=
  P.scalars n (P.run v n k W)

/-- The finite-width prefix-rank event for a population reference. -/
def Program.rankEvent (p : Scales) (v : Convention) (n : PosProfile C) (k : ℕ) : Set (Draw M n) :=
  {W | ∀ j < k, P.pivot p j = 0 →
    ∃ b : ℕ → ℝ, GenX.xin (P.paddedWith v n (fun _ => none)) (P.run v n k W) j =
      ∑ a ∈ P.keep p j (cls P.mat P.tr j),
        b a • GenX.xin (P.paddedWith v n (fun _ => none)) (P.run v n k W) a}

/-- The bad-event tails at every inverse minimum-width power, along the indicated filter. -/
def Rate (F : Filter (PosProfile C)) (b : PosProfile C → ℝ≥0∞) : Prop :=
  ∀ s : ℕ, ∃ A : ℝ≥0∞, A ≠ ⊤ ∧ ∀ᶠ n in F, b n ≤ A / (minDim n.1 : ℝ≥0∞) ^ s

/-- Test and scalar tails on a possibly restricted event, with a profile-dependent centre. -/
def Program.Tails (F : Filter (PosProfile C)) (v : Convention) (k : ℕ) (c : C)
    (f : Row k × Row L → ℝ) (p : PosProfile C → Scales) (R : ∀ n : PosProfile C, Set (Draw M n)) : Prop :=
  ∀ ε > (0 : ℝ), Rate F (fun n => matsLaw M (Width n) (R n ∩
    {W | ε ≤ |P.average v n c f W - P.realLimit (p n) c f| ∨
      ε ≤ ‖P.parameters v n k W - (P.pop (p n) k).θ‖}))

/-- No event restriction. -/
abbrev allDraws (M : ℕ) (n : PosProfile C) : Set (Draw M n) := Set.univ

end TensorEngine.BorelFeedback.VarDim
