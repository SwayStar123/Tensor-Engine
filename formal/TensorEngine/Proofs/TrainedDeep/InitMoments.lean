/- The interface between the two halves of `PNInitHolder` at Gaussian init (P154): the moment bounds of the init maps'
   dyadic displacements (`DyMom`, produced from the block laws) and their per-draw regularity (`DrawRegular`), which
   the chaining `dyadicHolder_of_moments` (`BallHolder.lean`) turns into a `DyadicHolder` constant with a p-th moment.
   Exported theorems (stdPi = N(0, I_n)):
     theorem gauss_shift_even (z : Fin n → ℝ) (a : ℝ) (k : ℕ) :
         Integrable (fun g => sqLen (z + a • g) ^ k) (Programs.stdPi n) ∧
         ∫ g, sqLen (z + a • g) ^ k ∂Programs.stdPi n ≤ (sqLen z + 2 * a ^ 2 * ((n : ℝ) + 2 * k)) ^ k
     theorem dyadicHolder_of_moments [IsProbabilityMeasure μ] (hn : 0 < n) (hp : 33 * n ≤ p)
         (F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ) (hC : 0 ≤ C) (hreg : DrawRegular F r) (hm : DyMom μ F r p C) :
         ∃ K : Ω → ℝ, Measurable K ∧ (∀ ω, 0 ≤ K ω) ∧
           (∀ ω, Sewing.DyadicHolder (rmsSN n) (F ω) r (K ω)) ∧ PBound μ p K (300 * C) -/
import TensorEngine.Proofs.TrainedDeep.Flow

open MeasureTheory

namespace TensorEngine.Rules.TrainedDeep

variable {Ω : Type*} [MeasurableSpace Ω] {n : ℕ}

/-- The squared Euclidean length Σ x_i². -/
def sqLen (x : Fin n → ℝ) : ℝ := ∑ i, x i ^ 2

/-- f has a finite p-th moment, with L^p norm at most C. -/
def PBound (μ : Measure Ω) (p : ℕ) (f : Ω → ℝ) (C : ℝ) : Prop := MemLp f p μ ∧ lpNorm f p μ ≤ C

/-- The displacement flow - id of draw ω's maps over the level-s dyadic interval [k 2^s, (k + 1) 2^s). -/
def disp (F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ) (s k : ℕ) (ω : Ω) (x : Fin n → ℝ) : Fin n → ℝ :=
  Sewing.flow (F ω) (k * 2 ^ s) (2 ^ s) x - x

/-- Every dyadic displacement of the grid of 2^r steps, at deterministic points, has L^p size C √h and L^p
    increment C √h min(1, |x - y|) (h = 2^s / 2^r, sizes in `rmsSN`). -/
def DyMom (μ : Measure Ω) (F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ) (r p : ℕ) (C : ℝ) : Prop :=
  ∀ s k : ℕ, (k + 1) * 2 ^ s ≤ 2 ^ r → ∀ x y : Fin n → ℝ,
    PBound μ p (fun ω => rmsSN n (disp F s k ω x)) (C * Real.sqrt (Sewing.hl r s)) ∧
    PBound μ p (fun ω => rmsSN n (disp F s k ω x - disp F s k ω y))
      (C * Real.sqrt (Sewing.hl r s) * min 1 (rmsSN n (x - y)))

/-- Every dyadic displacement is jointly measurable in (ω, x) and, at each draw, bounded and Lipschitz. -/
def DrawRegular (F : Ω → ℕ → (Fin n → ℝ) → Fin n → ℝ) (r : ℕ) : Prop :=
  ∀ s k : ℕ, (k + 1) * 2 ^ s ≤ 2 ^ r → Measurable (fun q : Ω × (Fin n → ℝ) => disp F s k q.1 q.2) ∧
    ∀ ω, (∃ b, ∀ x, rmsSN n (disp F s k ω x) ≤ b) ∧
      ∃ l, ∀ x y, rmsSN n (disp F s k ω x - disp F s k ω y) ≤ l * rmsSN n (x - y)

end TensorEngine.Rules.TrainedDeep
