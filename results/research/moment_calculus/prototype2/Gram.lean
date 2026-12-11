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
      = a ^ 2 + 2 * a * (∑ i, c i * (∫ ω, Y i ω)) + ∑ i, ∑ j, c i * c j * (∫ ω, Y i ω * Y j ω) := by
  have hS : Integrable (fun ω => ∑ i, c i * Y i ω) := integrable_finset_sum _ fun i _ => (hI i).const_mul _
  have hpt2 : ∀ ω, (∑ i, c i * Y i ω) ^ 2 = ∑ i, ∑ j, c i * c j * (Y i ω * Y j ω) := fun ω => by
    rw [sq, Finset.sum_mul_sum]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  have hQ : Integrable (fun ω => (∑ i, c i * Y i ω) ^ 2) := by
    simp_rw [hpt2]
    exact integrable_finset_sum _ fun i _ => integrable_finset_sum _ fun j _ => (hY i j).const_mul _
  have h2 : Integrable (fun ω => (2 * a) * ∑ i, c i * Y i ω) := hS.const_mul _
  have h3 : Integrable (fun _ : Ω => a ^ 2) := integrable_const _
  have h1 : Integrable (fun ω => a ^ 2 + (2 * a) * ∑ i, c i * Y i ω) := h3.add h2
  have hpt : ∀ ω, (a + ∑ i, c i * Y i ω) ^ 2
      = (a ^ 2 + (2 * a) * ∑ i, c i * Y i ω) + (∑ i, c i * Y i ω) ^ 2 := fun ω => by ring
  simp_rw [hpt]
  rw [integral_add h1 hQ, integral_add h3 h2, integral_const_mul, integral_const,
    integral_finset_sum _ fun i _ => (hI i).const_mul _, expand Y c hY]
  simp [integral_const_mul]

/-! ### Hypothesis vocabulary: each lemma rewrites one Gram entry. -/

/-- Independent variables factorise (the `Factorised` entry). -/
theorem entry_indep {X Y : Ω → ℝ} (h : IndepFun X Y) (hX : AEStronglyMeasurable X volume)
    (hY : AEStronglyMeasurable Y volume) : ∫ ω, X ω * Y ω = (∫ ω, X ω) * ∫ ω, Y ω :=
  h.integral_mul_eq_mul_integral hX hY

/-- Vector independence factorises every pair of products (the `RowIndep` entry): if (W_j)_j is independent of
    (x_j)_j then E[(W_j x_j)(W_j' x_j')] = E[W_j W_j'] E[x_j x_j']. -/
theorem entry_vec_indep {κ : Type*} [Fintype κ] (W x : κ → Ω → ℝ)
    (h : IndepFun (fun ω j => W j ω) (fun ω j => x j ω)) (hW : ∀ j, MemLp (W j) 2) (hx : ∀ j, MemLp (x j) 2)
    (j j' : κ) :
    ∫ ω, (W j ω * x j ω) * (W j' ω * x j' ω) = (∫ ω, W j ω * W j' ω) * ∫ ω, x j ω * x j' ω := by
  have hp : IndepFun (fun ω => W j ω * W j' ω) (fun ω => x j ω * x j' ω) :=
    h.comp (φ := fun y : κ → ℝ => y j * y j') (ψ := fun y : κ → ℝ => y j * y j') (by fun_prop) (by fun_prop)
  have e : ∀ ω, (W j ω * x j ω) * (W j' ω * x j' ω) = (W j ω * W j' ω) * (x j ω * x j' ω) := fun ω => by ring
  simp_rw [e]
  exact entry_indep hp ((hW j).integrable_mul (hW j')).aestronglyMeasurable
    ((hx j).integrable_mul (hx j')).aestronglyMeasurable

theorem pairInt_vec_indep {κ : Type*} [Fintype κ] (W x : κ → Ω → ℝ)
    (h : IndepFun (fun ω j => W j ω) (fun ω j => x j ω)) (hW : ∀ j, MemLp (W j) 2) (hx : ∀ j, MemLp (x j) 2) :
    PairInt (fun j ω => W j ω * x j ω) := fun j j' => by
  have hp : IndepFun (fun ω => W j ω * W j' ω) (fun ω => x j ω * x j' ω) :=
    h.comp (φ := fun y : κ → ℝ => y j * y j') (ψ := fun y : κ → ℝ => y j * y j') (by fun_prop) (by fun_prop)
  have e : (fun ω => (W j ω * x j ω) * (W j' ω * x j' ω))
      = (fun ω => W j ω * W j' ω) * (fun ω => x j ω * x j' ω) := by
    funext ω; simp only [Pi.mul_apply]; ring
  show Integrable (fun ω => (W j ω * x j ω) * (W j' ω * x j' ω))
  rw [e]
  exact hp.integrable_mul ((hW j).integrable_mul (hW j')) ((hx j).integrable_mul (hx j'))

/-- Centred and independent gives an orthogonal pair (the `Orth` entry). -/
theorem entry_orth_of_indep_centred {X Y : Ω → ℝ} (h : IndepFun X Y) (hX : MemLp X 2) (hY : MemLp Y 2)
    (hc : ∫ ω, X ω = 0) : ∫ ω, X ω * Y ω = 0 := by
  rw [entry_indep h hX.aestronglyMeasurable hY.aestronglyMeasurable, hc, zero_mul]

/-- Diagonal normal form: orthogonal pairs leave the squared coefficients times the second moments. -/
theorem expand_orth (Y : ι → Ω → ℝ) (c : ι → ℝ) (hY : PairInt Y)
    (hO : ∀ i j, i ≠ j → ∫ ω, Y i ω * Y j ω = 0) :
    ∫ ω, (∑ i, c i * Y i ω) ^ 2 = ∑ i, c i ^ 2 * ∫ ω, (Y i ω) ^ 2 := by
  classical
  rw [expand Y c hY]
  refine sum_congr rfl fun i _ => ?_
  rw [Finset.sum_eq_single i (fun j _ hj => by rw [hO i j (Ne.symm hj), mul_zero]) (by simp)]
  simp_rw [sq]

/-- Orthogonal and centred, with a constant part: cross terms with the constant vanish too. -/
theorem expand_affine_orth (Y : ι → Ω → ℝ) (c : ι → ℝ) (a : ℝ) (hY : PairInt Y)
    (hI : ∀ i, Integrable (Y i)) (hO : ∀ i j, i ≠ j → ∫ ω, Y i ω * Y j ω = 0)
    (h0 : ∀ i, ∫ ω, Y i ω = 0) :
    ∫ ω, (a + ∑ i, c i * Y i ω) ^ 2 = a ^ 2 + ∑ i, c i ^ 2 * ∫ ω, (Y i ω) ^ 2 := by
  classical
  rw [expand_affine Y c a hY hI]
  simp only [h0, mul_zero, Finset.sum_const_zero, add_zero]
  rw [← expand_orth Y c hY hO, expand Y c hY]

/-- Mean-plus-noise form (the commonest shape): E(sum_c g_c (mu_c + xi_c))^2 = (sum_c g_c mu_c)^2 + sum_c g_c^2 E xi_c^2
    for centred pairwise-orthogonal xi. -/
theorem expand_mean_noise (g μ : ι → ℝ) (ξ : ι → Ω → ℝ) (hξ : PairInt ξ) (hI : ∀ i, Integrable (ξ i))
    (hO : ∀ i j, i ≠ j → ∫ ω, ξ i ω * ξ j ω = 0) (h0 : ∀ i, ∫ ω, ξ i ω = 0) :
    ∫ ω, (∑ i, g i * (μ i + ξ i ω)) ^ 2 = (∑ i, g i * μ i) ^ 2 + ∑ i, g i ^ 2 * ∫ ω, (ξ i ω) ^ 2 := by
  have e : ∀ ω, ∑ i, g i * (μ i + ξ i ω) = (∑ i, g i * μ i) + ∑ i, g i * ξ i ω := fun ω => by
    simp [mul_add, Finset.sum_add_distrib]
  simp_rw [e]
  exact expand_affine_orth ξ g _ hξ hI hO h0

/-- Nonnegative cross moments and coefficients: the sum dominates each diagonal term and their total. -/
theorem expand_ge_diag (Y : ι → Ω → ℝ) (c : ι → ℝ) (hY : PairInt Y) (hc : ∀ i, 0 ≤ c i)
    (hP : ∀ i j, i ≠ j → 0 ≤ ∫ ω, Y i ω * Y j ω) :
    ∑ i, c i ^ 2 * ∫ ω, (Y i ω) ^ 2 ≤ ∫ ω, (∑ i, c i * Y i ω) ^ 2 ∧
      ∀ i, c i ^ 2 * ∫ ω, (Y i ω) ^ 2 ≤ ∫ ω, (∑ i, c i * Y i ω) ^ 2 := by
  classical
  have hG : ∀ i j, 0 ≤ c i * c j * ∫ ω, Y i ω * Y j ω := fun i j => by
    by_cases h : i = j
    · subst h
      exact mul_nonneg (mul_nonneg (hc i) (hc i)) (integral_nonneg fun ω => mul_self_nonneg _)
    · exact mul_nonneg (mul_nonneg (hc i) (hc j)) (hP i j h)
  have hdiag : ∀ i, c i ^ 2 * ∫ ω, (Y i ω) ^ 2 = c i * c i * ∫ ω, Y i ω * Y i ω := fun i => by
    simp_rw [sq]
  rw [expand Y c hY]
  have hrow : ∀ i, c i ^ 2 * ∫ ω, (Y i ω) ^ 2 ≤ ∑ j, c i * c j * ∫ ω, Y i ω * Y j ω := fun i => by
    rw [hdiag i]
    exact Finset.single_le_sum (f := fun j => c i * c j * ∫ ω, Y i ω * Y j ω) (fun j _ => hG i j) (mem_univ i)
  exact ⟨sum_le_sum fun i _ => hrow i, fun i =>
    (hrow i).trans (Finset.single_le_sum (f := fun i => ∑ j, c i * c j * ∫ ω, Y i ω * Y j ω)
      (fun i _ => sum_nonneg fun j _ => hG i j) (mem_univ i))⟩

/-- Mean-plus-noise with a common noise level, and Cauchy-Schwarz for the coherent part. -/
theorem mean_noise_moment (g μ : ι → ℝ) (ξ : ι → Ω → ℝ) (s : ℝ) (hξ : PairInt ξ)
    (hI : ∀ i, Integrable (ξ i)) (hO : ∀ i j, i ≠ j → ∫ ω, ξ i ω * ξ j ω = 0) (h0 : ∀ i, ∫ ω, ξ i ω = 0)
    (hvar : ∀ i, ∫ ω, (ξ i ω) ^ 2 = s ^ 2) :
    ∫ ω, (∑ i, g i * (μ i + ξ i ω)) ^ 2 = (∑ i, g i * μ i) ^ 2 + (∑ i, g i ^ 2) * s ^ 2 ∧
      (∑ i, g i * μ i) ^ 2 ≤ (∑ i, g i ^ 2) * ∑ i, μ i ^ 2 := by
  refine ⟨?_, by simpa using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ g μ⟩
  rw [expand_mean_noise g μ ξ hξ hI hO h0]
  simp only [hvar]
  rw [← Finset.sum_mul]

/-- Rows against an independent vector (random linear map at init, backward product, independent update):
    orthogonal W_j of common second moment s^2, vector (W_j)_j independent of (x_j)_j. -/
theorem expand_rows {κ : Type*} [Fintype κ] (W x : κ → Ω → ℝ) (k s : ℝ)
    (h : IndepFun (fun ω j => W j ω) (fun ω j => x j ω)) (hW : ∀ j, MemLp (W j) 2) (hx : ∀ j, MemLp (x j) 2)
    (hO : ∀ j j', j ≠ j' → ∫ ω, W j ω * W j' ω = 0) (hv : ∀ j, ∫ ω, (W j ω) ^ 2 = s ^ 2) :
    ∫ ω, (∑ j, k * (W j ω * x j ω)) ^ 2 = k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, (x j ω) ^ 2) := by
  have hdiag : ∀ j, ∫ ω, (W j ω * x j ω) ^ 2 = s ^ 2 * ∫ ω, (x j ω) ^ 2 := fun j => by
    have := entry_vec_indep W x h hW hx j j
    simp only [sq] at this ⊢
    rw [this]; simp only [← sq, hv]; simp [sq]
  rw [expand_orth (fun j ω => W j ω * x j ω) (fun _ => k) (pairInt_vec_indep W x h hW hx) (fun j j' hjj' => by
    rw [entry_vec_indep W x h hW hx, hO j j' hjj', zero_mul])]
  simp_rw [hdiag]
  rw [← Finset.mul_sum, ← Finset.mul_sum]

/-! ### Boolean masks (m^2 = m): the centred mask m/q - 1. -/

theorem mask_moments {m : Ω → ℝ} {q : ℝ} (hq : 0 < q) (hm : Measurable m) (hb : ∀ ω, m ω = 0 ∨ m ω = 1)
    (hmean : ∫ ω, m ω = q) :
    MemLp (fun ω => m ω / q - 1) 2 ∧ ∫ ω, (m ω / q - 1) = 0 ∧ ∫ ω, (m ω / q - 1) ^ 2 = (1 - q) / q := by
  have hmL : MemLp m 2 := MemLp.of_bound hm.aestronglyMeasurable 1
    (Filter.Eventually.of_forall fun ω => by rcases hb ω with h | h <;> simp [h])
  have hmI : Integrable m := hmL.integrable one_le_two
  have hinv : 0 ≤ 1 / q := by positivity
  refine ⟨?_, ?_, ?_⟩
  · refine MemLp.of_bound ((hm.div_const q).sub_const 1).aestronglyMeasurable (1 / q + 1)
      (Filter.Eventually.of_forall fun ω => ?_)
    rcases hb ω with h | h
    · rw [h, zero_div, zero_sub, norm_neg, norm_one]; linarith
    · rw [h, Real.norm_eq_abs, abs_le]; constructor <;> linarith
  · rw [integral_sub (hmI.div_const q) (integrable_const 1), integral_div, hmean]
    simp [hq.ne']
  · have e : ∀ ω, (m ω / q - 1) ^ 2 = (1 / q ^ 2 - 2 / q) * m ω + 1 := fun ω => by
      have h2 : m ω ^ 2 = m ω := by rcases hb ω with h | h <;> simp [h]
      rw [show (m ω / q - 1) ^ 2 = m ω ^ 2 / q ^ 2 - 2 * m ω / q + 1 by ring, h2]
      ring
    simp_rw [e]
    rw [integral_add (hmI.const_mul _) (integrable_const 1), integral_const_mul, hmean]
    simp
    field_simp
    ring

end TensorEngine.Gram
