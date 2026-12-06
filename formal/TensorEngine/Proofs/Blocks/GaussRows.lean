/- Fresh Gaussian rows applied to fixed vectors, for any number of vectors S (general Gram matrix):
   * `rows_gauss`: the image of the standard Gaussian on ℝⁿ under a matrix A (S x n) is the multivariate Gaussian
     N(0, A Aᵀ) (Mathlib's `multivariateGaussian`): two Gaussian measures with the same mean and covariance agree.
   * `map_rows_eq`: hence two matrices A, B with A Aᵀ = B Bᵀ push the iid N(0, 1) vectors to the same law.
   * `gram_chol`: the Gram matrix of any vectors is L Lᵀ with L the Cholesky / Gram-Schmidt coefficients `cholRec`
     (no nondegeneracy needed: a zero pivot kills its column). -/
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.LinearAlgebra.Matrix.BilinearForm
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.MeasureTheory.Measure.LevyConvergence
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import TensorEngine.Proofs.Programs.GS
import TensorEngine.Proofs.Programs.Gauss

open MeasureTheory ProbabilityTheory Matrix Finset Filter Topology
open scoped RealInnerProductSpace

noncomputable section

namespace TensorEngine.Blocks

open Programs

/-! ### Linear images of the standard Gaussian -/

section Gauss

variable {β α : Type*} [Fintype β] [DecidableEq β] [Fintype α] [DecidableEq α]

/-- The continuous linear map of a matrix between Euclidean spaces. -/
def matCLM (A : Matrix β α ℝ) : EuclideanSpace ℝ α →L[ℝ] EuclideanSpace ℝ β :=
  LinearMap.toContinuousLinearMap (Matrix.toEuclideanLin A)

lemma matCLM_adjoint (A : Matrix β α ℝ) :
    (matCLM A).adjoint = LinearMap.toContinuousLinearMap (Matrix.toEuclideanLin A.transpose) := by
  unfold matCLM
  rw [← LinearMap.adjoint_toContinuousLinearMap, ← Matrix.toEuclideanLin_conjTranspose_eq_adjoint]
  rfl

lemma posSemidef_mul_transpose (A : Matrix β α ℝ) : (A * A.transpose).PosSemidef :=
  Matrix.posSemidef_self_mul_conjTranspose A

/-- **The image of the standard Gaussian under A is N(0, A Aᵀ).** -/
theorem rows_gauss (A : Matrix β α ℝ) :
    (stdGaussian (EuclideanSpace ℝ α)).map (matCLM A) = multivariateGaussian 0 (A * A.transpose) := by
  apply IsGaussian.ext
  · rw [integral_id_multivariateGaussian']
    show ∫ y, y ∂((stdGaussian (EuclideanSpace ℝ α)).map (matCLM A)) = 0
    rw [(matCLM A).integral_id_map IsGaussian.integrable_id, integral_id_stdGaussian, map_zero]
  · ext u v
    rw [covarianceBilin_multivariateGaussian (posSemidef_mul_transpose A),
      covarianceBilin_map IsGaussian.memLp_two_id, covarianceBilin_stdGaussian, innerSL_apply_apply,
      ContinuousLinearMap.adjoint_inner_right, matCLM_adjoint]
    simp only [matCLM, LinearMap.coe_toContinuousLinearMap', EuclideanSpace.inner_eq_star_dotProduct]
    rw [Matrix.ofLp_toLpLin, Matrix.ofLp_toLpLin]
    simp only [Matrix.toLin'_apply, Matrix.mulVec_mulVec]
    have hsymm : (A * A.transpose).transpose = A * A.transpose := by
      rw [Matrix.transpose_mul, Matrix.transpose_transpose]
    simp only [star_trivial]
    rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, hsymm, dotProduct_comm]

lemma stdG_map_toLp : (stdG α).map (WithLp.toLp 2) = stdGaussian (EuclideanSpace ℝ α) := map_pi_eq_stdGaussian

/-- Apply a matrix to iid standard Gaussian coordinates. -/
lemma stdG_map_matrix_toLp {α β : Type*} [Fintype α] [Fintype β] [DecidableEq α] [DecidableEq β]
    (A : Matrix β α ℝ) :
    (stdG α).map (fun q => WithLp.toLp 2 (A *ᵥ q)) =
      multivariateGaussian 0 (A * A.transpose) := by
  change (stdG α).map (matCLM A ∘ WithLp.toLp 2) = _
  rw [← Measure.map_map (matCLM A).continuous.measurable (by fun_prop), stdG_map_toLp, rows_gauss]

/-- **Two matrices with the same A Aᵀ push the iid N(0, 1) vector to the same law.** -/
theorem map_rows_eq {γ : Type*} [Fintype γ] [DecidableEq γ] (A : Matrix β α ℝ) (B : Matrix β γ ℝ)
    (h : A * A.transpose = B * B.transpose) :
    (stdG α).map (fun Z => A *ᵥ Z) = (stdG γ).map (fun Z => B *ᵥ Z) := by
  have hA : (fun Z : α → ℝ => A *ᵥ Z) = WithLp.ofLp ∘ matCLM A ∘ WithLp.toLp 2 := by
    funext Z
    rfl
  have hB : (fun Z : γ → ℝ => B *ᵥ Z) = WithLp.ofLp ∘ matCLM B ∘ WithLp.toLp 2 := by
    funext Z
    rfl
  have hmeasA : Measurable (matCLM A) := (matCLM A).continuous.measurable
  have hmeasB : Measurable (matCLM B) := (matCLM B).continuous.measurable
  rw [hA, hB, ← Measure.map_map (by fun_prop) (hmeasA.comp (by fun_prop)),
    ← Measure.map_map hmeasA (by fun_prop), stdG_map_toLp, rows_gauss,
    ← Measure.map_map (by fun_prop) (hmeasB.comp (by fun_prop)), ← Measure.map_map hmeasB (by fun_prop),
    stdG_map_toLp, rows_gauss, h]

lemma measurable_mulVec {α β : Type*} [Fintype α] [Fintype β] (A : Matrix β α ℝ) : Measurable (fun v => A *ᵥ v) :=
  (Matrix.mulVecLin A).continuous_of_finiteDimensional.measurable

/-- **The Gaussian integral of a function of A Z is the N(0, A Aᵀ) integral.** -/
theorem integral_mulVec_stdG (A : Matrix β α ℝ) (G : (β → ℝ) → ℝ) (hG : Measurable G) :
    ∫ Z, G (A *ᵥ Z) ∂(stdG α) = ∫ y, G (WithLp.ofLp y) ∂(multivariateGaussian 0 (A * A.transpose)) := by
  rw [← integral_map (measurable_mulVec A).aemeasurable hG.aestronglyMeasurable]
  have hA' : (fun Z : α → ℝ => A *ᵥ Z) = WithLp.ofLp ∘ matCLM A ∘ WithLp.toLp 2 := by
    funext Z
    rfl
  have hmA : Measurable (matCLM A) := (matCLM A).continuous.measurable
  rw [hA', ← Measure.map_map (by fun_prop) (hmA.comp (by fun_prop)), ← Measure.map_map hmA (by fun_prop),
    stdG_map_toLp, rows_gauss, integral_map (by fun_prop) hG.aestronglyMeasurable]

/-- **An uncorrelated linear functional averages out**: E[f(k_0·ξ, …, k_(t−1)·ξ) (r·ξ)] = 0 when r ⊥ every k_i
    (k_i, r read through an injective coordinate map). -/
theorem integral_mul_perp {t d K : ℕ} (e : Fin d → Fin K) (he : Function.Injective e) (k : Fin t → Fin d → ℝ)
    (r : Fin d → ℝ) (hkr : ∀ i, ∑ b, k i b * r b = 0) (f : (Fin t → ℝ) → ℝ) (hf : Measurable f) :
    ∫ ξ, f (fun i => ∑ b, k i b * ξ (e b)) * ∑ b, r b * ξ (e b) ∂(stdPi K) = 0 := by
  set P : Matrix (Fin d) (Fin K) ℝ := Matrix.of fun b l => if l = e b then 1 else 0
  have hP : ∀ ξ : Fin K → ℝ, P *ᵥ ξ = fun b => ξ (e b) := fun ξ => by
    funext b
    simp [P, Matrix.mulVec, dotProduct]
  have hPP : P * P.transpose = 1 := by
    ext b b'
    simp only [P, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, mul_ite, mul_one, mul_zero,
      Matrix.one_apply]
    rw [sum_eq_single (e b) (fun l _ hl => by simp [hl]) (by simp)]
    simp [he.eq_iff]
  -- the rows k_0, …, k_(t−1), ±r: the sign of r does not change the Gram matrix
  set M : ℝ → Matrix (Option (Fin t)) (Fin d) ℝ := fun σ => Matrix.of fun i b => i.elim (σ * r b) fun j => k j b
  have hM : (M 1 * P) * (M 1 * P).transpose = (M (-1) * P) * (M (-1) * P).transpose := by
    rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc P, hPP, Matrix.one_mul,
      Matrix.mul_assoc, ← Matrix.mul_assoc P, hPP, Matrix.one_mul]
    ext i j
    have hkr' : ∀ j, ∑ b, r b * k j b = 0 := fun j => by simpa only [mul_comm] using hkr j
    cases i <;> cases j <;> simp [M, Matrix.mul_apply, hkr, hkr']
  set G : (Option (Fin t) → ℝ) → ℝ := fun y => f (fun i => y (some i)) * y none
  have hG : Measurable G :=
    (hf.comp (measurable_pi_iff.2 fun i => measurable_pi_apply (some i))).mul (measurable_pi_apply none)
  have h₁ := Blocks.integral_mulVec_stdG (M 1 * P) G hG
  have h₂ := Blocks.integral_mulVec_stdG (M (-1) * P) G hG
  rw [hM, ← h₂] at h₁
  have hv : ∀ (A : Matrix (Option (Fin t)) (Fin d) ℝ) ξ, (A * P) *ᵥ ξ = A *ᵥ fun b => ξ (e b) := fun A ξ => by
    rw [← Matrix.mulVec_mulVec, hP]
  simp only [G, hv, M, Matrix.mulVec, dotProduct, Matrix.of_apply, Option.elim, one_mul, neg_mul,
    sum_neg_distrib, mul_neg, integral_neg] at h₁
  change ∫ ξ, f (fun i => ∑ b, k i b * ξ (e b)) * ∑ b, r b * ξ (e b) ∂(stdG (Fin K))
    = -∫ ξ, f (fun i => ∑ b, k i b * ξ (e b)) * ∑ b, r b * ξ (e b) ∂(stdG (Fin K)) at h₁
  change ∫ ξ, f (fun i => ∑ b, k i b * ξ (e b)) * ∑ b, r b * ξ (e b) ∂(stdG (Fin K)) = 0
  linarith

/-- **Lévy continuity for Gaussians**: the N(0, G) expectation of a bounded continuous function is continuous in the
    covariance G along positive semidefinite matrices (singular ones included). -/
theorem gaussInt_tendsto (H : (β → ℝ) → ℝ) (hH : Continuous H) {B : ℝ} (hB : ∀ y, |H y| ≤ B)
    {G : ℕ → Matrix β β ℝ} {G₀ : Matrix β β ℝ} (hG : ∀ n, (G n).PosSemidef) (hG₀ : G₀.PosSemidef)
    (hlim : ∀ a b, Tendsto (fun n => G n a b) atTop (𝓝 (G₀ a b))) :
    Tendsto (fun n => ∫ y, H (WithLp.ofLp y) ∂(multivariateGaussian 0 (G n))) atTop
      (𝓝 (∫ y, H (WithLp.ofLp y) ∂(multivariateGaussian 0 G₀))) := by
  let μ : ℕ → ProbabilityMeasure (EuclideanSpace ℝ β) := fun n => ⟨multivariateGaussian 0 (G n), inferInstance⟩
  let μ₀ : ProbabilityMeasure (EuclideanSpace ℝ β) := ⟨multivariateGaussian 0 G₀, inferInstance⟩
  have hquad : ∀ v : β → ℝ, Tendsto (fun n => v ⬝ᵥ G n *ᵥ v) atTop (𝓝 (v ⬝ᵥ G₀ *ᵥ v)) := by
    intro v
    simp only [dotProduct, mulVec]
    exact tendsto_finset_sum _ fun a _ => (tendsto_finset_sum _ fun b _ => (hlim a b).mul_const _).const_mul _
  have hμ : Tendsto μ atTop (𝓝 μ₀) := by
    refine ProbabilityMeasure.tendsto_of_tendsto_charFun fun t => ?_
    show Tendsto (fun n => charFun (multivariateGaussian 0 (G n)) t) atTop
      (𝓝 (charFun (multivariateGaussian 0 G₀) t))
    simp_rw [charFun_multivariateGaussian (hG _), charFun_multivariateGaussian hG₀]
    have hc : ∀ c : ℂ, Continuous (fun r : ℝ => Complex.exp (c - (r : ℂ) / 2)) := fun c => by fun_prop
    exact ((hc _).tendsto _).comp (hquad _)
  rw [ProbabilityMeasure.tendsto_iff_forall_integral_tendsto] at hμ
  have hHc : Continuous (fun y : EuclideanSpace ℝ β => H (WithLp.ofLp y)) := hH.comp (by fun_prop)
  let f : BoundedContinuousFunction (EuclideanSpace ℝ β) ℝ :=
    BoundedContinuousFunction.mkOfBound ⟨fun y => H (WithLp.ofLp y), hHc⟩ (2 * B)
    (fun x y => by
      rw [Real.dist_eq]
      have h1 := hB (WithLp.ofLp x)
      have h2 := hB (WithLp.ofLp y)
      show |H (WithLp.ofLp x) - H (WithLp.ofLp y)| ≤ 2 * B
      have := abs_sub (H (WithLp.ofLp x)) (H (WithLp.ofLp y))
      linarith)
  exact hμ f

end Gauss

/-! ### The Gram matrix is L Lᵀ with the Cholesky coefficients -/

section GramChol

variable {n : ℕ} (x : ℕ → Fin n → ℝ)

/-- The single-class labelling. -/
abbrev oneMat : ℕ → Fin 1 := fun _ => 0

/-- The Cholesky coefficients of the Gram matrix ⟨x a, x b⟩_n. -/
def cholG (t s : ℕ) : ℝ := cholRec oneMat (fun a b => ip (x a) (x b)) t s

lemma cholG_eq_coef {t s : ℕ} (h : s < t) : cholG x t s = gsCoef oneMat x t s := ((gs_chol oneMat x t).1 s h).symm

lemma cholG_diag (t : ℕ) : cholG x t t = gsNrm oneMat x t := (gs_chol oneMat x t).2.symm

lemma cholG_gt {t s : ℕ} (h : t < s) : cholG x t s = 0 := cholRec_gt oneMat _ h

/-- Every vector is the combination of the Gram-Schmidt directions with the Cholesky coefficients. -/
lemma x_eq_chol (t : ℕ) {N : ℕ} (hN : t < N) : x t = ∑ s ∈ range N, cholG x t s • gsDir oneMat x s := by
  have h1 : x t = (∑ s ∈ range t, gsCoef oneMat x t s • gsDir oneMat x s) + gsRes oneMat x t := by
    unfold gsRes
    abel
  rw [h1, gsRes_eq]
  have hsplit : range N = range t ∪ ({t} ∪ (Finset.Ico (t + 1) N)) := by
    ext s
    simp only [Finset.mem_union, Finset.mem_range, Finset.mem_singleton, Finset.mem_Ico]
    omega
  rw [hsplit, Finset.sum_union (by
      rw [Finset.disjoint_left]
      intro s hs hs'
      simp only [Finset.mem_range] at hs
      simp only [Finset.mem_union, Finset.mem_singleton, Finset.mem_Ico] at hs'
      omega),
    Finset.sum_union (by
      rw [Finset.disjoint_left]
      intro s hs hs'
      simp only [Finset.mem_singleton] at hs
      simp only [Finset.mem_Ico] at hs'
      omega), Finset.sum_singleton]
  have hzero : ∑ s ∈ Finset.Ico (t + 1) N, cholG x t s • gsDir oneMat x s = 0 :=
    Finset.sum_eq_zero fun s hs => by
      rw [cholG_gt x (by simp only [Finset.mem_Ico] at hs; omega), zero_smul]
  rw [hzero, add_zero, cholG_diag]
  congr 1
  refine Finset.sum_congr rfl fun s hs => ?_
  rw [cholG_eq_coef x (Finset.mem_range.1 hs)]

/-- A zero pivot kills its column. -/
lemma cholG_col_zero {s : ℕ} (h : gsNrm oneMat x s = 0) (t : ℕ) : cholG x t s = 0 := by
  rcases lt_trichotomy s t with hst | rfl | hts
  · rw [cholG_eq_coef x hst, gsCoef_of_lt oneMat x hst rfl, gsDir_of_nrm_zero oneMat x h, ip_zero_right]
  · rw [cholG_diag, h]
  · exact cholG_gt x hts

/-- **The Gram matrix is L Lᵀ**: ⟨x p, x q⟩_n = Σ_s L_ps L_qs (Cholesky coefficients, no nondegeneracy). -/
theorem gram_chol {p q N : ℕ} (hp : p < N) (hq : q < N) :
    ip (x p) (x q) = ∑ s ∈ range N, cholG x p s * cholG x q s := by
  rw [x_eq_chol x p hp, x_eq_chol x q hq, ip_sum_left]
  refine Finset.sum_congr rfl fun s hs => ?_
  rw [ip_smul_left, ip_comm, ip_sum_left]
  rw [Finset.sum_eq_single s]
  · rw [ip_smul_left, ip_dir_self]
    by_cases h0 : gsNrm oneMat x s = 0
    · rw [if_pos h0, cholG_col_zero x h0 p]
      ring
    · rw [if_neg h0]
      ring
  · intro s' _ hne
    rw [ip_smul_left]
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · rw [ip_comm, (gs_orth oneMat x s s' hlt rfl).2, mul_zero]
    · rw [(gs_orth oneMat x s' s hgt rfl).2, mul_zero]
  · intro h
    exact absurd hs h

end GramChol

end TensorEngine.Blocks
