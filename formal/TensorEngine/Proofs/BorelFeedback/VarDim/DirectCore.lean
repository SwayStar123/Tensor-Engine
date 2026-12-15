import TensorEngine.Proofs.BorelFeedback.VarDim.DirectedGeometry
import TensorEngine.Proofs.BorelFeedback.VarDim.Hypotheses

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K L : ℕ}

/-- The syntactic matrix uses and admissible direct input reads of a moment-free program. -/
structure Usage (C : Type) (M L : ℕ) where
  skeleton : Program C M L
  reads : ℕ → Finset ℕ
  causal : ∀ k, ∀ j ∈ reads k, j < k ∧ skeleton.outputClass j = skeleton.inputClass k

section Layout

variable (U : Usage C M L)

/-- An earlier opposite use. -/
def Usage.Opp (j k : ℕ) : Prop :=
  j < k ∧ cls U.skeleton.mat U.skeleton.tr j = oppClass U.skeleton.mat U.skeleton.tr k

/-- The support recursion is represented by its finite derivation trees. -/
inductive Derivation (U : Usage C M L) : ℕ → ℕ → Type
  | leaf {k r} : r ∈ U.reads k → Derivation U k r
  | node {k r s t} : s ∈ U.reads k → U.Opp t s →
      Derivation U s t → Derivation U t r → Derivation U k r

end Layout

variable (U : Usage C M 0)

/-- Read a predecessor in the chain, or use 1 at its head and 0 at inactive instructions. -/
def chainGate (chain : List ℕ) (k : ℕ) (u : Row k) : ℝ :=
  match chain with
  | [] => 0
  | a :: t =>
    if k = a then 1
    else (List.zip (a :: t) t).foldl (fun x e => if k = e.2 then eg u e.1 else x) 0

/-- The smooth gates of the necessity witness, on the given usage graph. -/
def chainProgram (chain : List ℕ) : Program C M 0 :=
  {U.skeleton with toProgram := {U.skeleton.toProgram with φ := fun k x => chainGate chain k x.1}}

/-- The class power test at the terminal instruction of the witness chain. -/
def chainPower (chain : List ℕ) (k p : ℕ) (n : PosProfile C) (W : Draw M n) : ℝ :=
  (chainProgram U chain).average .input n (U.skeleton.outputClass k)
    (fun x : Row (k+1) × Row 0 => x.1 (Fin.last k) ^ p) W

/-- The class mean at the terminal instruction of the witness chain. -/
def chainMean (chain : List ℕ) (k : ℕ) (n : PosProfile C) (W : Draw M n) : ℝ :=
  chainPower U chain k 1 n W

lemma chainMean_apply (chain : List ℕ) (k : ℕ) (n : PosProfile C) (W : Draw M n) :
    chainMean U chain k n W = (chainProgram U chain).average .input n (U.skeleton.outputClass k)
      (fun x : Row (k+1) × Row 0 => x.1 (Fin.last k)) W := by
  simp only [chainMean, chainPower, pow_one]

/-- The witness lies inside the moment-free sufficient class at every edge parameter. -/
def ChainAdmissible (chain : List ℕ) (k : ℕ) : Prop :=
    (∀ j, ∀ u v : Row j, ∀ t : Row 0,
      (∀ i : Fin j, i.val ∈ U.reads j → u i = v i) →
        (chainProgram U chain).gate j u t = (chainProgram U chain).gate j v t) ∧
    ((∀ j, Measurable (fun u => (chainProgram U chain).gate j u 0)) ∧
      (∀ j, PolyBounded (fun u => (chainProgram U chain).gate j u 0))) ∧
    ∀ g, ConstantHyp (chainProgram U chain) ((chainProgram U chain).edgeScales g) (k+1)

/-- The bounded cosine test, evaluated in the final active window of a direct reuse. -/
def directCos (r k : ℕ) (n : PosProfile C) (W : Draw M n) : ℝ :=
  (chainProgram U [r,k]).average .input n (U.skeleton.outputClass k)
    (fun x : Row (k+1) × Row 0 => Real.cos (x.1 (Fin.last k))) W

/-- The two cosine phase subsequences have different limiting empirical means. -/
def CosOscillates {r k : ℕ} (n : ℕ → PosProfile C) : Prop :=
  ∀ (left right : ℕ → ℕ), StrictMono left → StrictMono right →
    let γ := fun j => √(((n j).1 (U.skeleton.inputClass k) : ℝ) / (n j).1 (U.skeleton.outputClass k))
    Tendsto (fun j => Real.cos (γ (left j))) atTop (𝓝 1) →
    Tendsto (fun j => Real.cos (γ (right j))) atTop (𝓝 (-1)) →
      Tendsto (fun j => ∫ W, directCos U r k (n (left j)) W ∂matsLaw M (Width (n (left j)))) atTop
        (𝓝 (Real.exp (-1/2))) ∧
      Tendsto (fun j => ∫ W, directCos U r k (n (right j)) W ∂matsLaw M (Width (n (right j)))) atTop
        (𝓝 (-Real.exp (-1/2)))

end TensorEngine.BorelFeedback.VarDim
