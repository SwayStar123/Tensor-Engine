/- Gram calculus: the second moment of a linear form in L² variables expands into pair moments (`expand`);
   entry rules (orthogonal, centred-independent, factorised, row-independent) reduce the Gram matrix to its
   diagonal normal form. Distribution-free: only integrability and the stated pair moments are used. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Integration
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Gram

variable {Ω : Type*} [MeasureSpace Ω] {ι : Type*}

/-- Pair-product integrability: the only analytic side condition of the calculus. -/
def PairInt (Y : ι → Ω → ℝ) : Prop := ∀ i j, Integrable (fun ω => Y i ω * Y j ω)

theorem pairInt_of_memLp {Y : ι → Ω → ℝ} (h : ∀ i, MemLp (Y i) 2) : PairInt Y :=
  fun i j => (h i).integrable_mul (h j)

/-! ### Entry rules: each rewrites one Gram entry E Y_i Y_j. -/

/-- Independent variables factorise (the `Factorised` entry). -/
theorem entry_indep {X Y : Ω → ℝ} (h : IndepFun X Y) (hX : AEStronglyMeasurable X volume)
    (hY : AEStronglyMeasurable Y volume) : ∫ ω, X ω * Y ω = (∫ ω, X ω) * ∫ ω, Y ω :=
  h.integral_mul_eq_mul_integral hX hY

/-- Independent variables have factorised squares: E (X Y)² = E X² · E Y². -/
theorem entry_indep_sq {X Y : Ω → ℝ} (h : IndepFun X Y) (hX : MemLp X 2) (hY : MemLp Y 2) :
    ∫ ω, (X ω * Y ω) ^ 2 = (∫ ω, X ω ^ 2) * ∫ ω, Y ω ^ 2 := by
  have h2 := entry_indep (h.comp (φ := fun x : ℝ => x ^ 2) (ψ := fun y : ℝ => y ^ 2) (by fun_prop) (by fun_prop))
    hX.integrable_sq.aestronglyMeasurable hY.integrable_sq.aestronglyMeasurable
  simpa only [Function.comp_def, mul_pow] using h2

/-- Centred and independent gives an orthogonal pair (the `Orth` entry). -/
theorem entry_orth_of_indep_centred {X Y : Ω → ℝ} (h : IndepFun X Y) (hX : MemLp X 2) (hY : MemLp Y 2)
    (hc : ∫ ω, X ω = 0) : ∫ ω, X ω * Y ω = 0 := by
  rw [entry_indep h hX.aestronglyMeasurable hY.aestronglyMeasurable, hc, zero_mul]

/-- Independent mean-zero terms are pairwise orthogonal (the `Orth` entry of an `iIndepFun` family). -/
theorem orth_of_iIndepFun (B : ι → Ω → ℝ) (hB : ∀ j, MemLp (B j) 2) (hind : iIndepFun B)
    (hmean : ∀ j, ∫ ω, B j ω = 0) : ∀ i j, i ≠ j → ∫ ω, B i ω * B j ω = 0 := fun i j h =>
  entry_orth_of_indep_centred (hind.indepFun h) (hB i) (hB j) (hmean i)

/-- Vector independence makes the pair products independent: (W_j)_j ⟂ (x_j)_j gives W_j W_j' ⟂ x_j x_j'. -/
theorem indepFun_pair {W x : ι → Ω → ℝ} (h : IndepFun (fun ω j => W j ω) (fun ω j => x j ω)) (j j' : ι) :
    IndepFun (fun ω => W j ω * W j' ω) (fun ω => x j ω * x j' ω) :=
  h.comp (φ := fun y : ι → ℝ => y j * y j') (ψ := fun y : ι → ℝ => y j * y j') (by fun_prop) (by fun_prop)

/-- Row independence (the `RowIndep` entry): if (W_j)_j ⟂ (x_j)_j then
    E[(W_j x_j)(W_j' x_j')] = E[W_j W_j'] E[x_j x_j']. -/
theorem entry_vec_indep (W x : ι → Ω → ℝ) (h : IndepFun (fun ω j => W j ω) (fun ω j => x j ω))
    (hW : ∀ j, MemLp (W j) 2) (hx : ∀ j, MemLp (x j) 2) (j j' : ι) :
    ∫ ω, (W j ω * x j ω) * (W j' ω * x j' ω) = (∫ ω, W j ω * W j' ω) * ∫ ω, x j ω * x j' ω := by
  have e : ∀ ω, (W j ω * x j ω) * (W j' ω * x j' ω) = (W j ω * W j' ω) * (x j ω * x j' ω) := fun ω => by ring
  simp_rw [e]
  exact entry_indep (indepFun_pair h j j') ((hW j).integrable_mul (hW j')).aestronglyMeasurable
    ((hx j).integrable_mul (hx j')).aestronglyMeasurable

theorem pairInt_vec_indep (W x : ι → Ω → ℝ) (h : IndepFun (fun ω j => W j ω) (fun ω j => x j ω))
    (hW : ∀ j, MemLp (W j) 2) (hx : ∀ j, MemLp (x j) 2) : PairInt (fun j ω => W j ω * x j ω) := fun j j' => by
  have e : (fun ω => (W j ω * x j ω) * (W j' ω * x j' ω))
      = (fun ω => W j ω * W j' ω) * (fun ω => x j ω * x j' ω) := by
    funext ω; simp only [Pi.mul_apply]; ring
  show Integrable (fun ω => (W j ω * x j ω) * (W j' ω * x j' ω))
  rw [e]
  exact (indepFun_pair h j j').integrable_mul ((hW j).integrable_mul (hW j')) ((hx j).integrable_mul (hx j'))

/-! ### The expansion and its normal forms -/

section Expansion

/-- Bilinear expansion: E[(Σ_l a_l X_l)(Σ_m b_m Y_m)] = Σ_lm a_l b_m E X_l Y_m, over any measure. -/
theorem integral_sum_mul_sum {Ω' : Type*} [MeasurableSpace Ω'] {μ : Measure Ω'} {κ : Type*} [Fintype ι]
    [Fintype κ] (a : ι → ℝ) (b : κ → ℝ) (X : ι → Ω' → ℝ) (Y : κ → Ω' → ℝ)
    (h : ∀ l m, Integrable (fun ω => X l ω * Y m ω) μ) :
    ∫ ω, (∑ l, a l * X l ω) * (∑ m, b m * Y m ω) ∂μ = ∑ l, ∑ m, a l * b m * ∫ ω, X l ω * Y m ω ∂μ := by
  have e : ∀ ω, (∑ l, a l * X l ω) * (∑ m, b m * Y m ω) = ∑ l, ∑ m, a l * b m * (X l ω * Y m ω) := fun ω => by
    rw [Finset.sum_mul_sum]
    exact sum_congr rfl fun l _ => sum_congr rfl fun m _ => by ring
  simp only [e]
  rw [integral_finsetSum _ fun l _ => integrable_finsetSum _ fun m _ => (h l m).const_mul _]
  refine sum_congr rfl fun l _ => ?_
  rw [integral_finsetSum _ fun m _ => (h l m).const_mul _]
  exact sum_congr rfl fun m _ => integral_const_mul _ _

variable [Fintype ι]

/-- E(Σ_i c_i Y_i)² = Σ_ij c_i c_j G_ij with G_ij = E Y_i Y_j. -/
theorem expand (Y : ι → Ω → ℝ) (c : ι → ℝ) (hY : PairInt Y) :
    ∫ ω, (∑ i, c i * Y i ω) ^ 2 = ∑ i, ∑ j, c i * c j * ∫ ω, Y i ω * Y j ω := by
  simp_rw [sq]
  exact integral_sum_mul_sum c c Y Y hY

/-- The unit-coefficient case: E(Σ_i Y_i)² = Σ_ij E Y_i Y_j. -/
theorem expand_sum (Y : ι → Ω → ℝ) (hY : PairInt Y) :
    ∫ ω, (∑ i, Y i ω) ^ 2 = ∑ i, ∑ j, ∫ ω, Y i ω * Y j ω := by
  simpa using expand Y (fun _ => 1) hY

/-- Diagonal normal form: orthogonal pairs leave the squared coefficients times the second moments. -/
theorem expand_orth (Y : ι → Ω → ℝ) (c : ι → ℝ) (hY : PairInt Y)
    (hO : ∀ i j, i ≠ j → ∫ ω, Y i ω * Y j ω = 0) :
    ∫ ω, (∑ i, c i * Y i ω) ^ 2 = ∑ i, c i ^ 2 * ∫ ω, (Y i ω) ^ 2 := by
  classical
  rw [expand Y c hY]
  refine sum_congr rfl fun i _ => ?_
  rw [Finset.sum_eq_single i (fun j _ hj => by rw [hO i j (Ne.symm hj), mul_zero]) (by simp)]
  simp_rw [sq]

/-- E[(Σ_j W_j x_j)²] = s² Σ_j x_j² for fixed x and orthogonal W_j of common second moment s². -/
theorem second_moment_orth (s : ℝ) (W : ι → Ω → ℝ) (x : ι → ℝ) (hL2 : ∀ j, MemLp (W j) 2)
    (horth : ∀ i j, i ≠ j → ∫ ω, W i ω * W j ω = 0) (hvar : ∀ j, ∫ ω, (W j ω) ^ 2 = s ^ 2) :
    ∫ ω, (∑ j, W j ω * x j) ^ 2 = s ^ 2 * ∑ j, x j ^ 2 := by
  have e : ∀ ω, ∑ j, W j ω * x j = ∑ j, x j * W j ω := fun ω => sum_congr rfl fun j _ => mul_comm _ _
  simp_rw [e]
  rw [expand_orth W x (pairInt_of_memLp hL2) horth, Finset.mul_sum]
  exact sum_congr rfl fun j _ => by rw [hvar j]; ring

/-- Equicorrelated terms (common diagonal m, common off-diagonal r): E(Σ_i Y_i)² = n m + n (n - 1) r. -/
theorem expand_equicorr [DecidableEq ι] (Y : ι → Ω → ℝ) (hY : PairInt Y) (m r : ℝ)
    (hd : ∀ i, ∫ ω, Y i ω * Y i ω = m) (ho : ∀ i j, i ≠ j → ∫ ω, Y i ω * Y j ω = r) :
    ∫ ω, (∑ i, Y i ω) ^ 2 = (Fintype.card ι : ℝ) * m + (Fintype.card ι : ℝ) * ((Fintype.card ι : ℝ) - 1) * r := by
  rw [expand_sum Y hY]
  have h : ∀ i, ∑ j, ∫ ω, Y i ω * Y j ω = r * Fintype.card ι + (m - r) := fun i => by
    have hc : ∀ j, ∫ ω, Y i ω * Y j ω = r + (if i = j then m - r else 0) := fun j => by
      by_cases hij : i = j
      · subst hij
        simp only [↓reduceIte, hd]
        ring
      · simp only [hij, ↓reduceIte, ho i j hij, add_zero]
    simp only [hc, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, sum_ite_eq, mem_univ, ↓reduceIte]
    ring
  simp only [h, sum_const, card_univ, nsmul_eq_mul]
  ring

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

/-- Rows against an independent vector (random linear map at init, backward product, independent update):
    pairwise orthogonal W_j, the vector (W_j)_j independent of (x_j)_j. -/
theorem expand_rows_var (W x : ι → Ω → ℝ) (k : ℝ)
    (h : IndepFun (fun ω j => W j ω) (fun ω j => x j ω)) (hW : ∀ j, MemLp (W j) 2) (hx : ∀ j, MemLp (x j) 2)
    (hO : ∀ j j', j ≠ j' → ∫ ω, W j ω * W j' ω = 0) :
    ∫ ω, (∑ j, k * (W j ω * x j ω)) ^ 2 = k ^ 2 * ∑ j, (∫ ω, (W j ω) ^ 2) * ∫ ω, (x j ω) ^ 2 := by
  have hdiag : ∀ j, ∫ ω, (W j ω * x j ω) ^ 2 = (∫ ω, (W j ω) ^ 2) * ∫ ω, (x j ω) ^ 2 := fun j => by
    simpa only [sq] using entry_vec_indep W x h hW hx j j
  rw [expand_orth (fun j ω => W j ω * x j ω) (fun _ => k) (pairInt_vec_indep W x h hW hx) (fun j j' hjj' => by
    rw [entry_vec_indep W x h hW hx, hO j j' hjj', zero_mul])]
  simp_rw [hdiag]
  rw [Finset.mul_sum]

/-- `expand_rows_var` with a common row second moment s². -/
theorem expand_rows (W x : ι → Ω → ℝ) (k s : ℝ)
    (h : IndepFun (fun ω j => W j ω) (fun ω j => x j ω)) (hW : ∀ j, MemLp (W j) 2) (hx : ∀ j, MemLp (x j) 2)
    (hO : ∀ j j', j ≠ j' → ∫ ω, W j ω * W j' ω = 0) (hv : ∀ j, ∫ ω, (W j ω) ^ 2 = s ^ 2) :
    ∫ ω, (∑ j, k * (W j ω * x j ω)) ^ 2 = k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, (x j ω) ^ 2) := by
  rw [expand_rows_var W x k h hW hx hO]
  simp only [hv, Finset.mul_sum]

/-- A random input A against an independent vector B of orthogonal entries: E(Σ_j A_j B_j)² = Σ_j E A_j² E B_j². -/
theorem expand_indep_orth (A B : ι → Ω → ℝ) (hA : ∀ j, MemLp (A j) 2) (hB : ∀ j, MemLp (B j) 2)
    (h : IndepFun (fun ω j => A j ω) (fun ω j => B j ω)) (hO : ∀ j j', j ≠ j' → ∫ ω, B j ω * B j' ω = 0) :
    ∫ ω, (∑ j, A j ω * B j ω) ^ 2 = ∑ j, (∫ ω, (A j ω) ^ 2) * ∫ ω, (B j ω) ^ 2 := by
  have e : ∀ ω, ∑ j, A j ω * B j ω = ∑ j, 1 * (B j ω * A j ω) := fun ω =>
    sum_congr rfl fun j _ => by ring
  simp_rw [e]
  rw [expand_rows_var B A 1 h.symm hB hA hO, one_pow, one_mul]
  exact sum_congr rfl fun j _ => mul_comm _ _

section Constant

variable [IsProbabilityMeasure (volume : Measure Ω)]

/-- With a constant part: E(a + Σ_i c_i Y_i)² = a² + 2a Σ_i c_i E Y_i + Σ_ij c_i c_j G_ij. -/
theorem expand_affine (Y : ι → Ω → ℝ) (c : ι → ℝ) (a : ℝ) (hY : PairInt Y)
    (hI : ∀ i, Integrable (Y i)) :
    ∫ ω, (a + ∑ i, c i * Y i ω) ^ 2
      = a ^ 2 + 2 * a * (∑ i, c i * (∫ ω, Y i ω)) + ∑ i, ∑ j, c i * c j * (∫ ω, Y i ω * Y j ω) := by
  have hS : Integrable (fun ω => ∑ i, c i * Y i ω) := integrable_finsetSum _ fun i _ => (hI i).const_mul _
  have hpt2 : ∀ ω, (∑ i, c i * Y i ω) ^ 2 = ∑ i, ∑ j, c i * c j * (Y i ω * Y j ω) := fun ω => by
    rw [sq, Finset.sum_mul_sum]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
  have hQ : Integrable (fun ω => (∑ i, c i * Y i ω) ^ 2) := by
    simp_rw [hpt2]
    exact integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => (hY i j).const_mul _
  have h2 : Integrable (fun ω => (2 * a) * ∑ i, c i * Y i ω) := hS.const_mul _
  have h3 : Integrable (fun _ : Ω => a ^ 2) := integrable_const _
  have h1 : Integrable (fun ω => a ^ 2 + (2 * a) * ∑ i, c i * Y i ω) := h3.add h2
  have hpt : ∀ ω, (a + ∑ i, c i * Y i ω) ^ 2
      = (a ^ 2 + (2 * a) * ∑ i, c i * Y i ω) + (∑ i, c i * Y i ω) ^ 2 := fun ω => by ring
  simp_rw [hpt]
  rw [integral_add h1 hQ, integral_add h3 h2, integral_const_mul, integral_const,
    integral_finsetSum _ fun i _ => (hI i).const_mul _, expand Y c hY]
  simp [integral_const_mul]

/-- Orthogonal and centred, with a constant part: cross terms with the constant vanish too. -/
theorem expand_affine_orth (Y : ι → Ω → ℝ) (c : ι → ℝ) (a : ℝ) (hY : ∀ i, MemLp (Y i) 2)
    (hO : ∀ i j, i ≠ j → ∫ ω, Y i ω * Y j ω = 0) (h0 : ∀ i, ∫ ω, Y i ω = 0) :
    ∫ ω, (a + ∑ i, c i * Y i ω) ^ 2 = a ^ 2 + ∑ i, c i ^ 2 * ∫ ω, (Y i ω) ^ 2 := by
  have hP := pairInt_of_memLp hY
  rw [expand_affine Y c a hP fun i => (hY i).integrable one_le_two]
  simp only [h0, mul_zero, Finset.sum_const_zero, add_zero]
  rw [← expand_orth Y c hP hO, expand Y c hP]

/-- Mean-plus-noise form (the commonest shape): E(Σ_i g_i (μ_i + ξ_i))² = (Σ_i g_i μ_i)² + Σ_i g_i² E ξ_i²
    for centred pairwise-orthogonal ξ. -/
theorem expand_mean_noise (g μ : ι → ℝ) (ξ : ι → Ω → ℝ) (hξ : ∀ i, MemLp (ξ i) 2)
    (hO : ∀ i j, i ≠ j → ∫ ω, ξ i ω * ξ j ω = 0) (h0 : ∀ i, ∫ ω, ξ i ω = 0) :
    ∫ ω, (∑ i, g i * (μ i + ξ i ω)) ^ 2 = (∑ i, g i * μ i) ^ 2 + ∑ i, g i ^ 2 * ∫ ω, (ξ i ω) ^ 2 := by
  have e : ∀ ω, ∑ i, g i * (μ i + ξ i ω) = (∑ i, g i * μ i) + ∑ i, g i * ξ i ω := fun ω => by
    simp [mul_add, Finset.sum_add_distrib]
  simp_rw [e]
  exact expand_affine_orth ξ g _ hξ hO h0

/-- Mean-plus-noise with a common noise level, and Cauchy-Schwarz for the coherent part. -/
theorem mean_noise_moment (g μ : ι → ℝ) (ξ : ι → Ω → ℝ) (s : ℝ) (hξ : ∀ i, MemLp (ξ i) 2)
    (hO : ∀ i j, i ≠ j → ∫ ω, ξ i ω * ξ j ω = 0) (h0 : ∀ i, ∫ ω, ξ i ω = 0)
    (hvar : ∀ i, ∫ ω, (ξ i ω) ^ 2 = s ^ 2) :
    ∫ ω, (∑ i, g i * (μ i + ξ i ω)) ^ 2 = (∑ i, g i * μ i) ^ 2 + (∑ i, g i ^ 2) * s ^ 2 ∧
      (∑ i, g i * μ i) ^ 2 ≤ (∑ i, g i ^ 2) * ∑ i, μ i ^ 2 := by
  refine ⟨?_, by simpa using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ g μ⟩
  rw [expand_mean_noise g μ ξ hξ hO h0]
  simp only [hvar]
  rw [← Finset.sum_mul]

end Constant

end Expansion

end TensorEngine.Gram
