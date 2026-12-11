/- Gram calculus: ONE expansion theorem for second moments of linear forms in L^2 variables, plus a small hypothesis
   vocabulary (orthogonal pairs, centred, independent => factorised) that turns the Gram matrix into diagonal normal
   form. Distribution-free: nothing but integrability and the stated pair moments is used. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Integration
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Gram

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {ι : Type*} [Fintype ι]

/-- Pair-product integrability: the only analytic side condition of the calculus. -/
def PairInt (Y : ι → Ω → ℝ) : Prop := ∀ i j, Integrable (fun ω => Y i ω * Y j ω)

theorem pairInt_of_memLp {Y : ι → Ω → ℝ} (h : ∀ i, MemLp (Y i) 2) : PairInt Y :=
  fun i j => (h i).integrable_mul (h j)

/-- SOUNDNESS (PROVED): E(sum_i c_i Y_i)^2 = sum_ij c_i c_j G_ij with G_ij = E Y_i Y_j. -/
theorem expand (Y : ι → Ω → ℝ) (c : ι → ℝ) (hY : PairInt Y) :
    ∫ ω, (∑ i, c i * Y i ω) ^ 2 = ∑ i, ∑ j, c i * c j * ∫ ω, Y i ω * Y j ω := by
  have hpt : ∀ ω, (∑ i, c i * Y i ω) ^ 2 = ∑ i, ∑ j, c i * c j * (Y i ω * Y j ω) := fun ω => by
    rw [sq, Finset.sum_mul_sum]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  simp_rw [hpt]
  rw [integral_finset_sum _ fun i _ => integrable_finset_sum _ fun j _ => (hY i j).const_mul _]
  refine sum_congr rfl fun i _ => ?_
  rw [integral_finset_sum _ fun j _ => (hY i j).const_mul _]
  exact sum_congr rfl fun j _ => integral_const_mul _ _

/-- With a constant part: E(a + sum_i c_i Y_i)^2 = a^2 + 2 a sum_i c_i E Y_i + sum_ij c_i c_j G_ij. -/
theorem expand_affine (Y : ι → Ω → ℝ) (c : ι → ℝ) (a : ℝ) (hY : PairInt Y)
    (hI : ∀ i, Integrable (Y i)) :
    ∫ ω, (a + ∑ i, c i * Y i ω) ^ 2
      = a ^ 2 + 2 * a * ∑ i, c i * ∫ ω, Y i ω + ∑ i, ∑ j, c i * c j * ∫ ω, Y i ω * Y j ω := by
  have hpt : ∀ ω, (a + ∑ i, c i * Y i ω) ^ 2
      = a ^ 2 + (2 * a) * (∑ i, c i * Y i ω) + (∑ i, c i * Y i ω) ^ 2 := fun ω => by ring
  have hS : Integrable (fun ω => ∑ i, c i * Y i ω) := integrable_finset_sum _ fun i _ => (hI i).const_mul _
  have hQ : Integrable (fun ω => (∑ i, c i * Y i ω) ^ 2) := by
    have hpt2 : ∀ ω, (∑ i, c i * Y i ω) ^ 2 = ∑ i, ∑ j, c i * c j * (Y i ω * Y j ω) := fun ω => by
      rw [sq, Finset.sum_mul_sum]
      exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
    simp_rw [hpt2]
    exact integrable_finset_sum _ fun i _ => integrable_finset_sum _ fun j _ => (hY i j).const_mul _
  simp_rw [hpt]
  rw [integral_add ((integrable_const _).add (hS.const_mul _)) hQ,
    integral_add (integrable_const _) (hS.const_mul _), integral_const_mul,
    integral_finset_sum _ fun i _ => (hI i).const_mul _, expand Y c hY]
  simp [integral_const_mul]

/-! ### Hypothesis vocabulary: each lemma rewrites one Gram entry. -/

/-- Independent L^2 variables factorise (the `Factorised` entry). -/
theorem entry_indep {X Y : Ω → ℝ} (h : IndepFun X Y) (hX : MemLp X 2) (hY : MemLp Y 2) :
    ∫ ω, X ω * Y ω = (∫ ω, X ω) * ∫ ω, Y ω :=
  h.integral_mul_eq_mul_integral (hX.aestronglyMeasurable) (hY.aestronglyMeasurable)

/-- Centred and independent gives an orthogonal pair (the `Orth` entry). -/
theorem entry_orth_of_indep_centred {X Y : Ω → ℝ} (h : IndepFun X Y) (hX : MemLp X 2) (hY : MemLp Y 2)
    (hc : ∫ ω, X ω = 0) : ∫ ω, X ω * Y ω = 0 := by
  rw [entry_indep h hX hY, hc, zero_mul]

/-- Diagonal normal form: orthogonal pairs leave the squared coefficients times the second moments. -/
theorem expand_orth (Y : ι → Ω → ℝ) (c : ι → ℝ) (hY : PairInt Y)
    (hO : ∀ i j, i ≠ j → ∫ ω, Y i ω * Y j ω = 0) :
    ∫ ω, (∑ i, c i * Y i ω) ^ 2 = ∑ i, c i ^ 2 * ∫ ω, (Y i ω) ^ 2 := by
  classical
  rw [expand Y c hY]
  refine sum_congr rfl fun i _ => ?_
  rw [Finset.sum_eq_single i (fun j _ hj => by rw [hO i j (Ne.symm hj), mul_zero]) (by simp)]
  simp_rw [sq]; ring

/-- Orthogonal and centred, with a constant part: cross terms with the constant vanish too. -/
theorem expand_affine_orth (Y : ι → Ω → ℝ) (c : ι → ℝ) (a : ℝ) (hY : PairInt Y)
    (hI : ∀ i, Integrable (Y i)) (hO : ∀ i j, i ≠ j → ∫ ω, Y i ω * Y j ω = 0)
    (h0 : ∀ i, ∫ ω, Y i ω = 0) :
    ∫ ω, (a + ∑ i, c i * Y i ω) ^ 2 = a ^ 2 + ∑ i, c i ^ 2 * ∫ ω, (Y i ω) ^ 2 := by
  classical
  rw [expand_affine Y c a hY hI]
  have h1 : ∑ i, c i * ∫ ω, Y i ω = 0 := sum_eq_zero fun i _ => by rw [h0 i, mul_zero]
  have h2 := expand_orth Y c hY hO
  rw [h1, mul_zero, add_zero, ← h2, expand Y c hY]

end TensorEngine.Gram
