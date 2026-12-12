import Mathlib.MeasureTheory.Integral.Indicator
import Mathlib.MeasureTheory.Function.Floor
import TensorEngine.Proofs.VardimRate.BorelWitness
import TensorEngine.Proofs.VardimRate.Empirical

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs.Measurable VardimRate

/-- Astra's clipped absolute value gate. -/
def clippedGate (x : ℝ) : ℝ := min |x| 1

/-- Sol's strictly increasing gate. -/
def tanhGate (x : ℝ) : ℝ := 1 + Real.tanh x / 2

/-- Two fresh forward matrices, with the first output in the hidden class. -/
def sharedSpec (f : ℝ → ℝ) : Spec Bool :=
  { stepSpec with φ := fun k _ u => if h : 0 < k then f (u ⟨0, h⟩) else 1 }

/-- Hidden width first, tested width second. -/
def pairProfile (n m : ℕ) (b : Bool) : ℕ := if b then n else m

/-- Standard deviation of the fresh column given the hidden rows. -/
def sharedScale (f : ℝ → ℝ) (n : ℕ) (E : ℕ → Fin 2 → ℝ) : ℝ :=
  Real.sqrt ((∑ j : Fin n, f (E j 0) ^ 2) / n)

/-- Population variance of the fresh column. -/
def sharedVariance (f : ℝ → ℝ) : NNReal :=
  (∫ x, f x ^ 2 ∂gaussianReal 0 1).toNNReal

/-- Borel test of only the final coordinate. -/
def indicatorTest (A : Set ℝ) (u : Fin 2 → ℝ) : ℝ :=
  A.indicator (fun _ => 1) (u 1)

/-- Marking probability at block m (the first two blocks are omitted). -/
def markProb (m : ℕ) : ℝ := 1 / (100 * (m : ℝ) ^ 2)

/-- Number of candidate profiles at tested width m. -/
def blockSize (m : ℕ) : ℕ := ⌈(m : ℝ)^2 / markProb m ^ m⌉₊

/-- Evaluation points of the candidate profiles in block m. -/
def blockPoints (f : ℝ → ℝ) (m : ℕ) (E : ℕ → Fin 2 → ℝ)
    (a : Fin (blockSize m) × Fin m) : ℝ :=
  sharedScale f (blockSize m + a.1.val) E * E a.2 1

lemma measurable_blockPoints {f : ℝ → ℝ} (hf : Measurable f) (m : ℕ)
    (a : Fin (blockSize m) × Fin m) : Measurable (fun E => blockPoints f m E a) := by
  unfold blockPoints sharedScale
  fun_prop

lemma measurable_collisions {Ω ι X : Type} [MeasurableSpace Ω] [Countable ι]
    [MeasurableSpace X] [MeasurableEq X] (g : Ω → ι → X) (hg : ∀ i, Measurable (fun x => g x i)) :
    MeasurableSet {x | ¬ Function.Injective (g x)} := by
  have he : {x | ¬ Function.Injective (g x)} =
      ⋃ i, ⋃ j, ⋃ (_ : i ≠ j), {x | g x i = g x j} := by
    ext x
    simp only [Function.Injective, Set.mem_ofPred, Set.mem_iUnion]
    grind
  rw [he]
  exact MeasurableSet.iUnion fun i => MeasurableSet.iUnion fun j =>
    MeasurableSet.iUnion fun _ => measurableSet_eq_fun (hg i) (hg j)

private lemma floor_eventually {ι : Type} [Finite ι] (g : ι → ℝ) :
    ∀ᶠ d : ℕ in atTop, ¬ Function.Injective (fun i => ⌊(2:ℝ)^d * g i⌋) ↔ ¬ Function.Injective g := by
  have h : ∀ᶠ d : ℕ in atTop, ∀ i j, ⌊(2:ℝ)^d * g i⌋ = ⌊(2:ℝ)^d * g j⌋ → g i = g j := by
    refine eventually_all.2 fun i => eventually_all.2 fun j => ?_
    by_cases he : g i = g j
    · exact Eventually.of_forall fun _ _ => he
    have hp := abs_pos.2 (sub_ne_zero.2 he)
    filter_upwards [(tendsto_pow_atTop_atTop_of_one_lt (by norm_num : (1:ℝ) < 2)).eventually_ge_atTop
      (1 / |g i - g j|)] with d hd hfloor
    have h₁ := Int.floor_le ((2:ℝ)^d * g i)
    have h₂ := Int.lt_floor_add_one ((2:ℝ)^d * g i)
    rw [hfloor] at h₁ h₂
    have hlt : |(2:ℝ)^d * g i - 2^d * g j| < 1 :=
      abs_lt.2 (by constructor <;> linarith [Int.floor_le ((2:ℝ)^d * g j),
        Int.lt_floor_add_one ((2:ℝ)^d * g j)])
    rw [← mul_sub, abs_mul, abs_of_pos (by positivity : (0:ℝ) < 2^d)] at hlt
    exact (hlt.not_ge ((div_le_iff₀ hp).1 hd)).elim
  filter_upwards [h] with d hd
  exact not_congr ⟨fun hi _ _ he => hi (congrArg (fun x => ⌊(2:ℝ)^d * x⌋) he),
    fun hi i j he => hi (hd i j he)⟩

/-- Finite distinct lists admit a deterministic mesh with small extra collision probability. -/
lemma dyadic_separation (f : ℝ → ℝ) (hf : Measurable f) (m : ℕ) :
    ∃ d : ℕ, Forward.sharedLaw 2
      {E | ¬ Function.Injective (fun a => ⌊(2 : ℝ)^d * blockPoints f m E a⌋)} ≤
      Forward.sharedLaw 2 {E | ¬ Function.Injective (blockPoints f m E)} +
        ENNReal.ofReal ((1 / 2 : ℝ)^m) := by
  let A := {E | ¬ Function.Injective (blockPoints f m E)}
  let B := fun d : ℕ => {E | ¬ Function.Injective (fun a => ⌊(2:ℝ)^d * blockPoints f m E a⌋)}
  have hm (d) : MeasurableSet (B d) :=
    measurable_collisions _ fun a => (measurable_const.mul (measurable_blockPoints hf m a)).floor
  have h := tendsto_measure_of_tendsto_indicator_of_isFiniteMeasure (A := A)
    atTop (Forward.sharedLaw 2) hm (fun E => floor_eventually (blockPoints f m E))
  exact (h.eventually_le_const (ENNReal.lt_add_right (measure_ne_top _ _) (by positivity))).exists

end TensorEngine.VardimReal.BorelTails
