/- `gram_GJG_moment`: the Gaussian particle Gram G = (1/m) Σ_a v_a v_aᵀ. Its entries' second moments come from
   Isserlis on one column (`StepConstants.isserlis_four`) and independence across columns; contracting them gives
   E[G J G] = (1 + 1/m) J + tr(J) I / m and, at the uniform logits, the exact 1 + K/m factor. -/
import TensorEngine.Generated.KappaKernel
import TensorEngine.Proofs.KappaKernel.Uniform
import TensorEngine.Proofs.StepConstants.Wishart

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine
namespace KappaKernel

open AdamPositions StepConstants

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
variable {K m : ℕ} {v : Fin m → Fin K → Ω → ℝ}

set_option linter.unusedSectionVars false

/-- Two columns' coordinate products: Isserlis on one column, independence across two. -/
lemma column_four (hW : ∀ a, StdNoise (v a)) (hind : iIndepFun (fun a ω i => v a i ω)) (a b : Fin m)
    (i j k l : Fin K) :
    Integrable (fun ω => v a i ω * v a j ω * (v b k ω * v b l ω)) ∧
    ∫ ω, v a i ω * v a j ω * (v b k ω * v b l ω)
      = (if i = j ∧ k = l then 1 else 0)
        + if a = b then (if i = k ∧ j = l then 1 else 0) + (if i = l ∧ j = k then 1 else 0) else 0 := by
  by_cases hab : a = b
  · subst hab
    have e : (fun ω => v a i ω * v a j ω * (v a k ω * v a l ω)) = fun ω => v a i ω * v a j ω * v a k ω * v a l ω := by
      funext ω; ring
    rw [e, isserlis_four (hW a)]
    refine ⟨integrable_four (hW a) i j k l, ?_⟩
    simp only [ite_true]
    ring
  · have hφ : Measurable (fun x : Fin K → ℝ => x i * x j) := by fun_prop
    have hψ : Measurable (fun x : Fin K → ℝ => x k * x l) := by fun_prop
    have hi := (hind.indepFun hab).comp hφ hψ
    refine ⟨hi.integrable_mul (integrable_two (hW a) i j) (integrable_two (hW b) k l), ?_⟩
    have h2 : ∫ ω, v a i ω * v a j ω * (v b k ω * v b l ω) = (∫ ω, v a i ω * v a j ω) * ∫ ω, v b k ω * v b l ω := by
      simpa [Function.comp_def, Pi.mul_apply] using
        hi.integral_mul_eq_mul_integral (integrable_two (hW a) i j).aestronglyMeasurable
          (integrable_two (hW b) k l).aestronglyMeasurable
    rw [h2, std_cross (hW a), std_cross (hW b)]
    simp only [hab, ite_false, add_zero]
    split_ifs <;> simp_all

theorem gram_GJG_moment : gram_GJG_moment_identity := by
  intro Ω _ _ K m v hm hcol hlaw hind G
  have hW : ∀ a, StdNoise (v a) := fun a => ⟨hcol a, hlaw a⟩
  have hmR : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have hG : ∀ ω i j, G ω i j = (m : ℝ)⁻¹ * ∑ a, v a i ω * v a j ω := by
    intro ω i j
    simp [G, Matrix.vecMulVec, Matrix.sum_apply]
  have hGG : ∀ ω i j k l, G ω i j * G ω k l
      = ((m : ℝ)⁻¹ * (m : ℝ)⁻¹) * ∑ a, ∑ b, v a i ω * v a j ω * (v b k ω * v b l ω) := by
    intro ω i j k l
    rw [hG, hG, mul_mul_mul_comm, Finset.sum_mul_sum]
  have hint : ∀ i j k l, Integrable (fun ω => G ω i j * G ω k l) := by
    intro i j k l
    simp only [hGG]
    exact (integrable_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ =>
      (column_four hW hind a b i j k l).1).const_mul _
  have hmean : ∀ i j, ∫ ω, G ω i j = if i = j then 1 else 0 := by
    intro i j
    simp only [hG]
    rw [integral_const_mul, integral_finsetSum _ fun a _ => integrable_two (hW a) i j]
    simp only [std_cross (hW _), Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have hsecond : ∀ i j k l, ∫ ω, G ω i j * G ω k l = (if i = j ∧ k = l then 1 else 0)
      + (m : ℝ)⁻¹ * ((if i = k ∧ j = l then 1 else 0) + (if i = l ∧ j = k then 1 else 0)) := by
    intro i j k l
    simp only [hGG]
    rw [integral_const_mul, integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ =>
      (column_four hW hind a b i j k l).1]
    simp only [integral_finsetSum _ fun b _ => (column_four hW hind _ b i j k l).1,
      fun a b => (column_four hW hind a b i j k l).2, Finset.sum_add_distrib, Finset.sum_ite_eq,
      Finset.mem_univ, ite_true, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have hGJG : ∀ (J : Matrix (Fin K) (Fin K) ℝ) i j, Integrable (fun ω => (G ω * J * G ω) i j) ∧
      ∫ ω, (G ω * J * G ω) i j = ∑ k, ∑ l, J k l * ∫ ω, G ω i k * G ω l j := by
    intro J i j
    have e : ∀ ω, (G ω * J * G ω) i j = ∑ k, ∑ l, J k l * (G ω i k * G ω l j) := by
      intro ω
      simp only [Matrix.mul_apply, Finset.sum_mul]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => by ring
    simp only [e]
    refine ⟨integrable_finsetSum _ fun k _ => integrable_finsetSum _ fun l _ => (hint i k l j).const_mul _, ?_⟩
    rw [integral_finsetSum Finset.univ
      (fun k _ => integrable_finsetSum Finset.univ (fun l _ => (hint i k l j).const_mul (J k l)))]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [integral_finsetSum Finset.univ (fun l _ => (hint i k l j).const_mul (J k l))]
    simp only [integral_const_mul]
  have hthird : ∀ J : Matrix (Fin K) (Fin K) ℝ, J.IsSymm → ∀ i j,
      ∫ ω, (G ω * J * G ω) i j = (1 + (m : ℝ)⁻¹) * J i j + (m : ℝ)⁻¹ * J.trace * (if i = j then 1 else 0) := by
    intro J hJ i j
    rw [(hGJG J i j).2]
    simp only [hsecond, mul_add, Finset.sum_add_distrib, ite_and, mul_ite, mul_one, mul_zero,
      Finset.sum_ite_eq, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    have h1 : (∑ x, ∑ y, if i = x then if y = j then J x y else 0 else 0) = J i j := by
      rw [Finset.sum_eq_single i (fun x _ hx => by simp [Ne.symm hx]) (by simp)]
      simp
    have h2 : (∑ x, ∑ y, if i = j then if x = y then J x y * (m : ℝ)⁻¹ else 0 else 0)
        = if i = j then (m : ℝ)⁻¹ * J.trace else 0 := by
      split_ifs
      · simp [Matrix.trace, Finset.mul_sum, mul_comm]
      · simp
    rw [h1, h2, hJ.apply i j]
    split_ifs <;> ring
  refine ⟨hmean, hsecond, hthird, ?_⟩
  intro hK y u r0 H0
  have hKR : (K : ℝ) ≠ 0 := by exact_mod_cast hK.ne'
  have hGint : ∀ i j, Integrable (fun ω => G ω i j) := by
    intro i j
    simp only [hG]
    exact (integrable_finsetSum _ fun a _ => integrable_two (hW a) i j).const_mul _
  have hform : ∀ (M : Ω → Matrix (Fin K) (Fin K) ℝ) (w : Fin K → ℝ), (∀ i j, Integrable (fun ω => M ω i j)) →
      ∫ ω, w ⬝ᵥ Matrix.mulVec (M ω) w = ∑ i, ∑ j, w i * ((∫ ω, M ω i j) * w j) := by
    intro M w hM
    simp only [dot_mulVec]
    rw [integral_finsetSum Finset.univ (fun i _ => integrable_finsetSum Finset.univ
      (fun j _ => ((hM i j).mul_const (w j)).const_mul (w i)))]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [integral_finsetSum Finset.univ (fun j _ => ((hM i j).mul_const (w j)).const_mul (w i))]
    simp only [integral_const_mul, integral_mul_const]
  have hsplit : ∀ (a c : ℝ) (J : Matrix (Fin K) (Fin K) ℝ) (w : Fin K → ℝ),
      ∑ i, ∑ j, w i * ((a * J i j + c * (if i = j then 1 else 0)) * w j)
        = a * (w ⬝ᵥ Matrix.mulVec J w) + c * (w ⬝ᵥ w) := by
    intro a c J w
    rw [dot_mulVec]
    simp only [dotProduct, add_mul, mul_add, Finset.sum_add_distrib, Finset.mul_sum, mul_ite, ite_mul, mul_one,
      mul_zero, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
    congr 1
    · exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    · exact Finset.sum_congr rfl fun i _ => by ring
  have hr : ∑ i, r0 y i = 0 := sum_r0 hK y
  have hrr : r0 y ⬝ᵥ r0 y = 1 - (K : ℝ)⁻¹ := r0_dot hK y
  have hsym : H0.IsSymm := by
    refine Matrix.IsSymm.ext fun i j => ?_
    simp [H0, u, Matrix.diagonal_apply, Matrix.vecMulVec, eq_comm]
  have htr : H0.trace = 1 - (K : ℝ)⁻¹ := by
    simp [H0, Matrix.trace, Matrix.vecMulVec, u]
    field_simp
  constructor
  · rw [hform _ _ hGint]
    simpa [hmean, dotProduct] using hrr
  · rw [hform _ _ fun i j => (hGJG H0 i j).1]
    have hq : r0 y ⬝ᵥ Matrix.mulVec H0 (r0 y) = (K : ℝ)⁻¹ * (r0 y ⬝ᵥ r0 y) := H0_quad hr
    simp only [hthird H0 hsym, hsplit, hq, hrr, htr]
    field_simp
    ring

end KappaKernel
end TensorEngine
