/- Random signs on a product of fair coins: the probability space of the non-vacuity witness
   (`WitnessNet.lean`).

   For a finite index type ι, the space Ω = ι → Bool carries the product of fair coins. The coordinate
   `coin c ω = ±1` has mean 0 and square 1, distinct coordinates are independent, hence uncorrelated, and a function
   of the coordinates in a finite set S is independent of a function of those in a disjoint set T
   (`indep_of_dep`). These are the claims' own hypotheses (orthogonal entries of a given second moment, independence
   of a row of a weight matrix from the layers before it) for Rademacher weights. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Sign
import Mathlib.Probability.ProbabilityMassFunction.Integrals
import Mathlib.Probability.Distributions.Uniform
import Mathlib.Basic.Real.Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

/-- The fair coin. -/
noncomputable def rad : Measure Bool := (PMF.uniformOfFintype Bool).toMeasure

instance : IsProbabilityMeasure rad := by unfold rad; infer_instance

/-- The sign of a coin: ±1. -/
def sgn (b : Bool) : ℝ := if b then 1 else -1

theorem sgn_sq (b : Bool) : sgn b ^ 2 = 1 := by cases b <;> simp [sgn]

theorem integral_sgn_rad : ∫ b, sgn b ∂rad = 0 := by
  unfold rad
  rw [PMF.integral_eq_sum]
  simp [sgn, PMF.uniformOfFintype_apply, Fintype.sum_bool]

theorem integral_sgn_sq_rad : ∫ b, sgn b ^ 2 ∂rad = 1 := by
  simp only [sgn_sq, integral_const, smul_eq_mul, mul_one]
  exact probReal_univ

section Product

variable {ι : Type} [Fintype ι]

/-- The product of fair coins on ι. -/
noncomputable def coins (ι : Type) [Fintype ι] : Measure (ι → Bool) := Measure.pi fun _ => rad

instance : IsProbabilityMeasure (coins ι) := by unfold coins; infer_instance

/-- The sign of the coordinate c. -/
def coin (c : ι) (ω : ι → Bool) : ℝ := sgn (ω c)

omit [Fintype ι] in
theorem coin_sq (c : ι) (ω : ι → Bool) : coin c ω ^ 2 = 1 := sgn_sq _

theorem integral_comp_coord (g : Bool → ℝ) (c : ι) : ∫ ω, g (ω c) ∂(coins ι) = ∫ b, g b ∂rad := by
  have h := (measurePreserving_eval (fun _ : ι => rad) c).map_eq
  have hm : AEStronglyMeasurable g (Measure.map (fun ω : ι → Bool => ω c) (coins ι)) :=
    (measurable_of_finite g).aestronglyMeasurable
  rw [← integral_map (measurable_pi_apply c).aemeasurable hm]
  unfold coins
  rw [h]

theorem integral_coin (c : ι) : ∫ ω, coin c ω ∂(coins ι) = 0 := by
  have := integral_comp_coord sgn c
  rw [integral_sgn_rad] at this
  exact this

theorem integral_coin_sq (c : ι) : ∫ ω, coin c ω ^ 2 ∂(coins ι) = 1 := by
  simp [coin_sq]

theorem integral_coin_mul {c c' : ι} (h : c ≠ c') : ∫ ω, coin c ω * coin c' ω ∂(coins ι) = 0 := by
  have hind : iIndepFun (fun (i : ι) (ω : ι → Bool) => (id : Bool → Bool) (ω i)) (coins ι) :=
    iIndepFun_pi (X := fun _ : ι => (id : Bool → Bool)) (fun _ => aemeasurable_id)
  have h2 := hind.indepFun h
  have h3 := h2.comp (measurable_of_finite sgn) (measurable_of_finite sgn)
  have := h3.integral_mul_eq_mul_integral (measurable_of_finite _).aestronglyMeasurable
    (measurable_of_finite _).aestronglyMeasurable
  simp only [Pi.mul_apply, Function.comp, id] at this
  have e1 := integral_coin (ι := ι) c
  have e2 := integral_coin (ι := ι) c'
  unfold coin at *
  rw [this, e1]
  simp

/-- A function of the coins in S is independent of a function of the coins in a disjoint T. -/
theorem indep_of_dep [DecidableEq ι] (S T : Finset ι) (hST : Disjoint S T) {β γ : Type}
    [MeasurableSpace β] [MeasurableSpace γ] (F : (ι → Bool) → β) (G : (ι → Bool) → γ)
    (hF : ∀ ω ω', (∀ c ∈ S, ω c = ω' c) → F ω = F ω')
    (hG : ∀ ω ω', (∀ c ∈ T, ω c = ω' c) → G ω = G ω') : IndepFun F G (coins ι) := by
  have hind : iIndepFun (fun (i : ι) (ω : ι → Bool) => (id : Bool → Bool) (ω i)) (coins ι) :=
    iIndepFun_pi (X := fun _ : ι => (id : Bool → Bool)) (fun _ => aemeasurable_id)
  have h := hind.indepFun_finset S T hST (fun i => measurable_pi_apply i)
  let φ : (S → Bool) → β := fun v => F (fun c => if h : c ∈ S then v ⟨c, h⟩ else false)
  let ψ : (T → Bool) → γ := fun v => G (fun c => if h : c ∈ T then v ⟨c, h⟩ else false)
  have h2 := h.comp (φ := φ) (ψ := ψ) (measurable_of_finite φ) (measurable_of_finite ψ)
  have eF : F = φ ∘ fun a (i : S) => id (a i) := by
    funext ω
    apply hF
    intro c hc
    simp [φ, hc]
  have eG : G = ψ ∘ fun a (i : T) => id (a i) := by
    funext ω
    apply hG
    intro c hc
    simp [ψ, hc]
  rw [eF, eG]
  exact h2

end Product

end TensorEngine.Rules
