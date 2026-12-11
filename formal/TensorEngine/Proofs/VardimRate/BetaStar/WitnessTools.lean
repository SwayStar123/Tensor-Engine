import TensorEngine.Proofs.VardimRate.BetaStar.Conditioning
import TensorEngine.Proofs.VardimRate.TransposeExponent
import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.LinearAlgebra.Matrix.Trace

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- A typed identity/product/congruence tree for the distinct-matrix witness. -/
inductive SupportTree {C : Type} {M : Type} (src dst : M → C) : C → Type
  | identity (c : C) : SupportTree src dst c
  | product {c : C} : SupportTree src dst c → SupportTree src dst c → SupportTree src dst c
  | congruence (m : M) : SupportTree src dst (dst m) → SupportTree src dst (src m)

namespace SupportTree

variable {C M : Type} {src dst : M → C}

/-- All primitive matrix draws used by the tree, including duplicates. -/
def draws {c : C} : SupportTree src dst c → List M
  | .identity _ => []
  | .product a b => draws a ++ draws b
  | .congruence m a => m :: draws a

/-- Operator evaluation of a support tree at rectangular matrices. -/
def eval (n : C → ℕ) (A : ∀ m, Matrix (Fin (n (dst m))) (Fin (n (src m))) ℝ)
    {c : C} : SupportTree src dst c → Matrix (Fin (n c)) (Fin (n c)) ℝ
  | .identity _ => 1
  | .product a b => eval n A a * eval n A b
  | .congruence m a => (A m).transpose * eval n A a * A m

end SupportTree

/-- Lemma 4.1(1) on the independent rectangular product law. -/
theorem support_trace {C M : Type} [Fintype C] [Nonempty C] [Fintype M]
    (src dst normalizer : M → C) (σ : M → NNReal) (hσ : ∀ m, 0 < σ m)
    {c : C} (tree : SupportTree src dst c) (htree : tree.draws.Nodup) (R : ℝ) (hR : 1 ≤ R) :
    ∃ K τ : ℝ, 0 < K ∧ 0 < τ ∧ ∃ N₀ : ℕ, ∀ n : C → ℕ,
      Balanced n R (minDim n) → N₀ ≤ minDim n →
      let μ : Measure (∀ m, Matrix (Fin (n (dst m))) (Fin (n (src m))) ℝ) :=
        Measure.pi fun m => Measure.pi fun _ : Fin (n (dst m)) =>
          Measure.pi fun _ : Fin (n (src m)) => gaussianReal 0 (σ m ^ 2 / n (normalizer m))
      let A := fun W => tree.eval n W
      (1/2 : ℝ≥0∞) ≤ μ {W | ‖Matrix.toEuclideanCLM (𝕜 := ℝ) (A W)‖ ≤ K ∧
        τ ≤ (A W).trace / n c} := by
  sorry

/-- Lemma 4.1(2), repaired: h is independent of P; event testing encodes conditioning on h. -/
theorem support_reflection (R K τ : ℝ) (hR : 1 ≤ R) (hK : 0 < K) (hτ : 0 < τ) :
    ∃ N₀ : ℕ, ∀ {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
      {N N₂ nM : ℕ} (hN : N₀ ≤ N) (hnM : 0 < nM) (hshape : (nM : ℝ) ≤ R * N)
      (i : Fin N₂) (σ : NNReal) (hσ : 0 < σ)
      (P : Ω → Matrix (Fin N) (Fin N) ℝ) (h : Ω → Fin N₂ → ℝ)
      (M : Ω → Matrix (Fin N) (Fin N₂) ℝ)
      (hP : Measurable P) (hh : Measurable h) (hM : Measurable M)
      (hind : IndepFun h P μ) (hfresh : IndepFun M (fun ω => (P ω, h ω)) μ)
      (hlaw : μ.map M = Measure.pi (fun _ : Fin N =>
        Measure.pi fun _ : Fin N₂ => gaussianReal 0 (σ ^ 2 / nM)))
      (hpos : ∀ᵐ ω ∂μ, 0 ≤ h ω i)
      (htrace : (1/2 : ℝ≥0∞) ≤ μ {ω | ‖Matrix.toEuclideanCLM (𝕜 := ℝ) (P ω)‖ ≤ K ∧
        τ ≤ (P ω).trace / N}),
      ∀ B : Set (Fin N₂ → ℝ), MeasurableSet B →
        (1/8 : ℝ≥0∞) * μ (h ⁻¹' B) ≤
        μ {ω | h ω ∈ B ∧ τ * (σ : ℝ)^2 / (2*R) * h ω i ≤
          ((M ω).transpose * P ω * M ω).mulVec (h ω) i} := by
  sorry

/-- Lemma 4.2, using integrated conditional bounds on every measurable observed event. -/
theorem transpose_readout {Ω A : Type} [MeasurableSpace Ω] [MeasurableSpace A]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {N₁ N₂ nW : ℕ} (i : Fin N₁) (hN₂ : 1000 ≤ N₂)
    (hnW : 0 < nW) (W : Ω → Matrix (Fin N₁) (Fin N₂) ℝ) (X : Ω → A)
    (hW : Measurable W) (hX : Measurable X) (hind : IndepFun X W μ) (σ : NNReal) (hs : 0 < σ)
    (hlaw : μ.map W = Measure.pi (fun _ : Fin N₁ =>
      Measure.pi fun _ : Fin N₂ => gaussianReal 0 (σ^2 / nW))) (σ₀ : ℝ) (hσ₀ : 0 < σ₀)
    (U : ℝ × (({j : Fin N₁ // j ≠ i}) → Fin N₂ → ℝ) × A → Fin N₁ → ℝ) (hU : Measurable U) :
    let O := fun ω => ((∑ k, W ω i k), (fun j : {j : Fin N₁ // j ≠ i} => W ω j), X ω)
    let u := U ∘ O
    let b := fun ω j => ((W ω).transpose.mulVec (u ω) j) / σ₀
    ∀ B, MeasurableSet B →
      let E := {ω | O ω ∈ B ∧ 20 * σ₀ * Real.sqrt nW / σ ≤ |u ω i|}
      (1/2 : ℝ≥0∞) * μ E ≤ μ {ω | ω ∈ E ∧
        (0.90 : ℝ) ≤ (∑ j, min |b ω j| 1) / N₂} ∧
      (1/2 : ℝ≥0∞) * μ E ≤ μ {ω | ω ∈ E ∧
        (0.90 : ℝ) ≤ (∑ j, (max (-1) (min 1 (b ω j))) ^ 2) / N₂} := by
  sorry

end TensorEngine.VardimReal.BetaStar
