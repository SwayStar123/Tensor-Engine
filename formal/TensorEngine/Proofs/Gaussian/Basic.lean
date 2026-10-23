/- Core lemmas of the Gaussian conditioning trick (stage 1 of the Tensor Programs master theorem).

   * `isGaussian_pi`: a finite product of Gaussian measures is Gaussian; hence `law n m v` (iid N(0, v)
     entries) is a Gaussian measure on `Fin n → Fin m → ℝ`.
   * `covariance_entry`, `covariance_form`: the entries are uncorrelated with variance v, so two linear
     functionals W ↦ Σ α_pq W_pq and W ↦ Σ β_pq W_pq have covariance v Σ α_pq β_pq.
   * `indepFun_forms`: two families of linear functionals of W whose coefficient matrices are pairwise
     orthogonal (Frobenius) are independent (jointly Gaussian + uncorrelated).
   * `indepFun_sandwich`, `indepFun_sandwich_pair`: the same for the matrices U W V (all entries), the
     form every piece of the conditioning decomposition has; orthogonality is U U'ᵀ = 0 or Vᵀ V' = 0.
   * `map_eq_of_indepFun`: if (f, g) are independent, any F(f, g) has the law of F(f, g~) with g~ an
     independent copy (the distributional form of conditioning).
   * projection facts: Xᵀ P^⊥ = 0 and P^⊥ X = 0 when Xᵀ X is invertible.
   * `map_linear_law`: the executed `Ops.linear κ W x` has iid N(0, v κ² Σ x_j²) coordinates.
   * `law_map_transpose`: the transpose of an iid N(0, v) matrix is an iid N(0, v) matrix. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.Analysis.Matrix.MeasurableSpace
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.OpsReal
import TensorEngine.Proofs.Gaussian.Defs

open MeasureTheory ProbabilityTheory Matrix

noncomputable section

namespace TensorEngine.GaussianCond

/-! ### Gaussianity of the product law -/

/-- A finite product of Gaussian measures is Gaussian (independent Gaussians are jointly Gaussian). -/
lemma isGaussian_pi {ι : Type*} [Fintype ι] {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [MeasurableSpace E] [BorelSpace E] [CompleteSpace E] [SecondCountableTopology E]
    (ν : ι → Measure E) [∀ i, IsGaussian (ν i)] : IsGaussian (Measure.pi ν) := by
  have hind : iIndepFun (fun i (x : ι → E) => x i) (Measure.pi ν) :=
    iIndepFun_pi (X := fun _ (y : E) => y) (fun _ => aemeasurable_id)
  have hX : ∀ i, HasGaussianLaw (fun x : ι → E => x i) (Measure.pi ν) := by
    intro i
    have h : (Measure.pi ν).map (fun x : ι → E => x i) = ν i := (measurePreserving_eval ν i).map_eq
    exact { aemeasurable := (measurable_pi_apply i).aemeasurable
            isGaussian_map := by rw [h]; infer_instance }
  have h := (iIndepFun.hasGaussianLaw hX hind).isGaussian_map
  simpa using h

instance (n m : ℕ) (v : NNReal) : IsGaussian (law n m v) := by
  have : IsGaussian (Measure.pi fun _ : Fin m => gaussianReal 0 v) := isGaussian_pi _
  unfold law
  exact isGaussian_pi _

instance (n m : ℕ) (v : NNReal) : IsProbabilityMeasure (law n m v) := by
  unfold law
  infer_instance

lemma hasGaussianLaw_id (n m : ℕ) (v : NNReal) :
    HasGaussianLaw (fun W : Fin n → Fin m → ℝ => W) (law n m v) :=
  IsGaussian.hasGaussianLaw_id

lemma memLp_entry {n m : ℕ} (v : NNReal) (p : Fin n) (q : Fin m) :
    MemLp (fun W : Fin n → Fin m → ℝ => W p q) 2 (law n m v) := by
  have h1 := (hasGaussianLaw_id n m v).eval (X := fun p (W : Fin n → Fin m → ℝ) => W p) p
  exact (h1.eval (X := fun q (W : Fin n → Fin m → ℝ) => W p q) q).memLp_two

/-! ### Covariances -/

/-- Entries of a matrix with iid N(0, v) entries: Cov(W_pq, W_p'q') = v if (p, q) = (p', q'), else 0. -/
lemma covariance_entry {n m : ℕ} (v : NNReal) (p p' : Fin n) (q q' : Fin m) :
    cov[fun W : Fin n → Fin m → ℝ => W p q, fun W => W p' q'; law n m v]
      = if p = p' ∧ q = q' then (v : ℝ) else 0 := by
  by_cases hp : p = p'
  · subst hp
    -- both entries are functions of row p, whose law is a product of Gaussians
    set ρ : Measure (Fin m → ℝ) := Measure.pi fun _ : Fin m => gaussianReal 0 v
    have hrow : (law n m v).map (fun W : Fin n → Fin m → ℝ => W p) = ρ :=
      (measurePreserving_eval (fun _ : Fin n => ρ) p).map_eq
    have hc : cov[fun w : Fin m → ℝ => w q, fun w => w q'; (law n m v).map (fun W => W p)]
        = cov[fun W : Fin n → Fin m → ℝ => W p q, fun W => W p q'; law n m v] :=
      covariance_map (measurable_pi_apply q).aestronglyMeasurable
        (measurable_pi_apply q').aestronglyMeasurable (measurable_pi_apply p).aemeasurable
    rw [← hc, hrow]
    by_cases hq : q = q'
    · subst hq
      simp only [and_self, ite_true]
      rw [covariance_self (measurable_pi_apply q).aemeasurable]
      have h : ρ.map (fun w : Fin m → ℝ => w q) = gaussianReal 0 v :=
        (measurePreserving_eval (fun _ : Fin m => gaussianReal 0 v) q).map_eq
      rw [← variance_id_map (measurable_pi_apply q).aemeasurable, h, variance_id_gaussianReal]
    · simp only [hq, and_false, ite_false]
      have hind : iIndepFun (fun i (x : Fin m → ℝ) => x i) ρ :=
        iIndepFun_pi (X := fun _ (y : ℝ) => y) (fun _ => aemeasurable_id)
      have hmem : ∀ i, MemLp (fun w : Fin m → ℝ => w i) 2 ρ := by
        intro i
        exact (memLp_id_gaussianReal (μ := 0) (v := v) 2).comp_measurePreserving
          (measurePreserving_eval (fun _ : Fin m => gaussianReal 0 v) i)
      exact (hind.indepFun hq).covariance_eq_zero (hmem q) (hmem q')
  · simp only [hp, false_and, ite_false]
    have hind : iIndepFun (fun i (W : Fin n → Fin m → ℝ) => W i) (law n m v) :=
      iIndepFun_pi (X := fun _ (y : Fin m → ℝ) => y) (fun _ => aemeasurable_id)
    have h := (hind.indepFun hp).comp (measurable_pi_apply q) (measurable_pi_apply q')
    exact h.covariance_eq_zero (memLp_entry v p q) (memLp_entry v p' q')

/-- A linear functional of the matrix: Σ_pq α_pq W_pq. -/
def form {n m : ℕ} (α W : Fin n → Fin m → ℝ) : ℝ := ∑ p, ∑ q, α p q * W p q

lemma form_eq_sum_prod {n m : ℕ} (α W : Fin n → Fin m → ℝ) :
    form α W = ∑ pq : Fin n × Fin m, α pq.1 pq.2 * W pq.1 pq.2 := by
  rw [form, Fintype.sum_prod_type]

/-- Cov(Σ α_pq W_pq, Σ β_pq W_pq) = v Σ α_pq β_pq. -/
lemma covariance_form {n m : ℕ} (v : NNReal) (α β : Fin n → Fin m → ℝ) :
    cov[form α, form β; law n m v] = v * ∑ p, ∑ q, α p q * β p q := by
  have hf : ∀ γ : Fin n → Fin m → ℝ,
      form γ = fun W => ∑ pq : Fin n × Fin m, γ pq.1 pq.2 * W pq.1 pq.2 := by
    intro γ; funext W; exact form_eq_sum_prod γ W
  rw [hf α, hf β, covariance_fun_sum_fun_sum
    (X := fun (pq : Fin n × Fin m) (W : Fin n → Fin m → ℝ) => α pq.1 pq.2 * W pq.1 pq.2)
    (Y := fun (pq : Fin n × Fin m) (W : Fin n → Fin m → ℝ) => β pq.1 pq.2 * W pq.1 pq.2)
    (fun pq => (memLp_entry v pq.1 pq.2).const_mul _) (fun pq => (memLp_entry v pq.1 pq.2).const_mul _)]
  simp_rw [covariance_const_mul_left, covariance_const_mul_right, covariance_entry]
  rw [← Fintype.sum_prod_type' (f := fun p q => α p q * β p q), Finset.mul_sum]
  refine Finset.sum_congr rfl fun pq _ => ?_
  rw [Finset.sum_eq_single pq]
  · simp; ring
  · intro b _ hb
    have : ¬ (pq.1 = b.1 ∧ pq.2 = b.2) := fun h => hb (Prod.ext h.1 h.2).symm
    simp [this]
  · simp

/-! ### Independence of orthogonal linear functionals -/

/-- Two families of linear functionals of W (iid N(0, v) entries) with pairwise orthogonal coefficient
    matrices (Σ_pq α_i,pq β_j,pq = 0) are independent: they are jointly Gaussian (a linear image of W) and
    uncorrelated (`covariance_form`). -/
lemma indepFun_forms {n m : ℕ} (v : NNReal) {ι κ : Type*} [Fintype ι] [Fintype κ]
    (α : ι → Fin n → Fin m → ℝ) (β : κ → Fin n → Fin m → ℝ)
    (h : ∀ i j, ∑ p, ∑ q, α i p q * β j p q = 0) :
    IndepFun (fun W i => form (α i) W) (fun W j => form (β j) W) (law n m v) := by
  let L : (Fin n → Fin m → ℝ) →ₗ[ℝ] (ι → ℝ) × (κ → ℝ) :=
    { toFun := fun W => (fun i => form (α i) W, fun j => form (β j) W)
      map_add' := by
        intro W W'
        ext <;> simp [form, mul_add, Finset.sum_add_distrib]
      map_smul' := by
        intro c W
        ext <;> simp [form, Finset.mul_sum, mul_left_comm] }
  have hL : HasGaussianLaw (fun W => (fun i => form (α i) W, fun j => form (β j) W)) (law n m v) :=
    (hasGaussianLaw_id n m v).map_fun (LinearMap.toContinuousLinearMap L)
  exact hL.indepFun_of_covariance_eval (X := fun i => form (α i)) (Y := fun j => form (β j))
    fun i j => by rw [covariance_form, h, mul_zero]

/-- The matrix U W V, for W : `Fin n → Fin m → ℝ`. -/
def sandwich {n m : ℕ} {ι κ : Type*} [Fintype ι] [Fintype κ] (U : Matrix ι (Fin n) ℝ)
    (V : Matrix (Fin m) κ ℝ) (W : Fin n → Fin m → ℝ) : Matrix ι κ ℝ :=
  U * Matrix.of W * V

lemma sandwich_eq {n m : ℕ} {ι κ : Type*} [Fintype ι] [Fintype κ] (U : Matrix ι (Fin n) ℝ)
    (V : Matrix (Fin m) κ ℝ) : sandwich U V = fun W => U * Matrix.of W * V := rfl

lemma measurable_sandwich {n m : ℕ} {ι κ : Type*} [Fintype ι] [Fintype κ] (U : Matrix ι (Fin n) ℝ)
    (V : Matrix (Fin m) κ ℝ) : Measurable (sandwich U V) := by
  refine Measurable.of_eval_matrix _ fun i j => ?_
  simp only [sandwich, Matrix.mul_apply, Matrix.of_apply]
  fun_prop

lemma sandwich_eq_form {n m : ℕ} {ι κ : Type*} [Fintype ι] [Fintype κ] (U : Matrix ι (Fin n) ℝ)
    (V : Matrix (Fin m) κ ℝ) (W : Fin n → Fin m → ℝ) (i : ι) (j : κ) :
    sandwich U V W i j = form (fun p q => U i p * V q j) W := by
  simp only [sandwich, form, Matrix.mul_apply, Matrix.of_apply, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => ?_
  ring

lemma sandwich_orth {n m : ℕ} {ι κ ι' κ' : Type*} [Fintype ι] [Fintype κ] [Fintype ι'] [Fintype κ']
    (U : Matrix ι (Fin n) ℝ) (V : Matrix (Fin m) κ ℝ) (U' : Matrix ι' (Fin n) ℝ)
    (V' : Matrix (Fin m) κ' ℝ) (h : U * U'ᵀ = 0 ∨ Vᵀ * V' = 0) (i : ι) (j : κ) (i' : ι') (j' : κ') :
    ∑ p, ∑ q, (U i p * V q j) * (U' i' p * V' q j') = 0 := by
  have hs : ∑ p, ∑ q, (U i p * V q j) * (U' i' p * V' q j')
      = (U * U'ᵀ) i i' * (Vᵀ * V') j j' := by
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Finset.sum_mul_sum]
    refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => ?_
    ring
  rw [hs]
  rcases h with h | h <;> simp [h]

/-- Pieces U₁ W V₁, U₂ W V₂ of W (iid N(0, v) entries) are jointly independent of a third piece
    U₃ W V₃ when each is orthogonal to it: Uₖ U₃ᵀ = 0 or Vₖᵀ V₃ = 0. -/
lemma indepFun_sandwich_pair {n m : ℕ} (v : NNReal) {ι₁ κ₁ ι₂ κ₂ ι₃ κ₃ : Type*} [Fintype ι₁]
    [Fintype κ₁] [Fintype ι₂] [Fintype κ₂] [Fintype ι₃] [Fintype κ₃]
    (U₁ : Matrix ι₁ (Fin n) ℝ) (V₁ : Matrix (Fin m) κ₁ ℝ) (U₂ : Matrix ι₂ (Fin n) ℝ)
    (V₂ : Matrix (Fin m) κ₂ ℝ) (U₃ : Matrix ι₃ (Fin n) ℝ) (V₃ : Matrix (Fin m) κ₃ ℝ)
    (h₁ : U₁ * U₃ᵀ = 0 ∨ V₁ᵀ * V₃ = 0) (h₂ : U₂ * U₃ᵀ = 0 ∨ V₂ᵀ * V₃ = 0) :
    IndepFun (fun W => (sandwich U₁ V₁ W, sandwich U₂ V₂ W)) (sandwich U₃ V₃) (law n m v) := by
  let α : (ι₁ × κ₁) ⊕ (ι₂ × κ₂) → Fin n → Fin m → ℝ :=
    Sum.elim (fun ij p q => U₁ ij.1 p * V₁ q ij.2) (fun ij p q => U₂ ij.1 p * V₂ q ij.2)
  let β : ι₃ × κ₃ → Fin n → Fin m → ℝ := fun ij p q => U₃ ij.1 p * V₃ q ij.2
  have hind := indepFun_forms v α β (by
    intro i j
    rcases i with ij | ij
    · exact sandwich_orth U₁ V₁ U₃ V₃ h₁ ij.1 ij.2 j.1 j.2
    · exact sandwich_orth U₂ V₂ U₃ V₃ h₂ ij.1 ij.2 j.1 j.2)
  let Φ : ((ι₁ × κ₁) ⊕ (ι₂ × κ₂) → ℝ) → Matrix ι₁ κ₁ ℝ × Matrix ι₂ κ₂ ℝ :=
    fun f => (Matrix.of fun i j => f (Sum.inl (i, j)), Matrix.of fun i j => f (Sum.inr (i, j)))
  let Ψ : (ι₃ × κ₃ → ℝ) → Matrix ι₃ κ₃ ℝ := fun g => Matrix.of fun i j => g (i, j)
  have hΦ : Measurable Φ := by unfold Φ; fun_prop
  have hΨ : Measurable Ψ := by unfold Ψ; fun_prop
  have h := hind.comp hΦ hΨ
  have e1 : (fun W => (sandwich U₁ V₁ W, sandwich U₂ V₂ W)) = Φ ∘ fun W i => form (α i) W := by
    funext W
    simp only [Function.comp_apply, Φ, α, Sum.elim_inl, Sum.elim_inr]
    ext i j <;> simp [sandwich_eq_form]
  have e2 : sandwich U₃ V₃ = Ψ ∘ fun W j => form (β j) W := by
    funext W i j
    simp [Ψ, β, sandwich_eq_form]
  rw [e1, e2]
  exact h

/-- One piece U W V against another U' W V' (orthogonal: U U'ᵀ = 0 or Vᵀ V' = 0): independent. -/
lemma indepFun_sandwich {n m : ℕ} (v : NNReal) {ι κ ι' κ' : Type*} [Fintype ι] [Fintype κ]
    [Fintype ι'] [Fintype κ'] (U : Matrix ι (Fin n) ℝ) (V : Matrix (Fin m) κ ℝ)
    (U' : Matrix ι' (Fin n) ℝ) (V' : Matrix (Fin m) κ' ℝ) (h : U * U'ᵀ = 0 ∨ Vᵀ * V' = 0) :
    IndepFun (sandwich U V) (sandwich U' V') (law n m v) := by
  have h2 := (indepFun_sandwich_pair v U V U V U' V' h h).comp (measurable_fst) measurable_id
  exact h2

/-! ### Conditioning in distributional form -/

/-- If f and g are independent, then F(f, g) has the law of F(f, g~) where g~ is an independent copy
    (on the product space: f reads the first coordinate, g the second). -/
lemma map_eq_of_indepFun {Ω α β γ : Type*} [MeasurableSpace Ω] [MeasurableSpace α] [MeasurableSpace β]
    [MeasurableSpace γ] {μ : Measure Ω} [IsProbabilityMeasure μ] {f : Ω → α} {g : Ω → β}
    (hf : Measurable f) (hg : Measurable g) (hfg : IndepFun f g μ) {F : α × β → γ} (hF : Measurable F) :
    μ.map (fun ω => F (f ω, g ω)) = (μ.prod μ).map (fun p => F (f p.1, g p.2)) := by
  have h1 : μ.map (fun ω => F (f ω, g ω)) = (μ.map (fun ω => (f ω, g ω))).map F :=
    (Measure.map_map hF (hf.prodMk hg)).symm
  have h2 : (μ.prod μ).map (fun p => F (f p.1, g p.2)) = ((μ.prod μ).map (Prod.map f g)).map F :=
    (Measure.map_map hF (hf.prodMap hg)).symm
  rw [h1, h2, (indepFun_iff_map_prod_eq_prod_map_map hf.aemeasurable hg.aemeasurable).1 hfg,
    Measure.map_prod_map μ μ hf hg]

/-! ### Projections -/

/-- Xᵀ P^⊥ = 0 (the complement projection kills the column span of X), when Xᵀ X is invertible. -/
lemma transpose_mul_perp {m k : ℕ} (X : Matrix (Fin m) (Fin k) ℝ) (hX : IsUnit (Xᵀ * X).det) :
    Xᵀ * perp X = 0 := by
  rw [perp, Matrix.mul_sub, Matrix.mul_one, ← Matrix.mul_assoc, ← Matrix.mul_assoc,
    Matrix.mul_nonsing_inv _ hX, Matrix.one_mul, sub_self]

/-- P^⊥ X = 0, when Xᵀ X is invertible. -/
lemma perp_mul {m k : ℕ} (X : Matrix (Fin m) (Fin k) ℝ) (hX : IsUnit (Xᵀ * X).det) :
    perp X * X = 0 := by
  rw [perp, Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc (X * (Xᵀ * X)⁻¹), Matrix.mul_assoc X,
    Matrix.nonsing_inv_mul _ hX, Matrix.mul_one, sub_self]

/-! ### Marginal law of one product W x -/

/-- For a fixed vector a, the functional w ↦ (Σ_j w_j a_j) k of iid N(0, v) entries has law
    N(0, v k² Σ_j a_j²) (characteristic functions; the Limits area's `map_row_gaussian` is v = 1). -/
lemma map_row_gaussian_var {d : ℕ} (v : NNReal) (k : ℝ) (a : Fin d → ℝ) :
    (Measure.pi fun _ : Fin d => gaussianReal 0 v).map (fun w => (∑ j, w j * a j) * k)
      = gaussianReal 0 (v * k ^ 2 * ∑ j, a j ^ 2).toNNReal := by
  have hmeas : Measurable (fun w : Fin d → ℝ => (∑ j, w j * a j) * k) := by fun_prop
  apply Measure.ext_of_charFun
  funext t
  rw [charFun_apply_real, integral_map hmeas.aemeasurable (by fun_prop), charFun_gaussianReal]
  have hprod : ∀ w : Fin d → ℝ, Complex.exp (↑t * ↑((∑ j, w j * a j) * k) * Complex.I)
      = ∏ j, Complex.exp (↑(t * k * a j) * ↑(w j) * Complex.I) := by
    intro w
    rw [← Complex.exp_sum]
    congr 1
    push_cast
    rw [Finset.sum_mul, Finset.mul_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  simp_rw [hprod]
  rw [integral_fintype_prod_eq_prod (𝕜 := ℂ) (fun j (x : ℝ) => Complex.exp (↑(t * k * a j) * ↑x * Complex.I))]
  simp_rw [← charFun_apply_real, charFun_gaussianReal, ← Complex.exp_sum]
  congr 1
  have hV : (((v * k ^ 2 * ∑ j, a j ^ 2 : ℝ).toNNReal : ℝ) : ℂ) = ((v * k ^ 2 * ∑ j, a j ^ 2 : ℝ) : ℂ) := by
    rw [Real.coe_toNNReal _ (by positivity)]
  rw [hV]
  push_cast
  rw [Finset.mul_sum, Finset.sum_mul, Finset.sum_div]
  simp only [mul_zero, zero_mul, zero_sub]
  rw [← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

/-- The executed linear op on a fixed vector x with iid N(0, v) weights: the outputs are iid
    N(0, v κ² Σ_j x_j²). -/
lemma map_linear_law {n m : ℕ} (v : NNReal) (κ : ℝ) (x : Fin m → ℝ) :
    (law n m v).map (fun W => Ops.linear κ W x)
      = Measure.pi fun _ : Fin n => gaussianReal 0 (v * κ ^ 2 * ∑ j, x j ^ 2).toNNReal := by
  have hfun : (fun W : Fin n → Fin m → ℝ => Ops.linear κ W x)
      = fun W i => (fun w : Fin m → ℝ => (∑ j, w j * x j) * κ) (W i) := by
    funext W i
    simp [Ops.linear_apply]
  have hmeas : Measurable (fun w : Fin m → ℝ => (∑ j, w j * x j) * κ) := by fun_prop
  have h := Measure.pi_map_pi (μ := fun _ : Fin n => Measure.pi fun _ : Fin m => gaussianReal 0 v)
    (f := fun _ w => (∑ j, w j * x j) * κ) (fun _ => hmeas.aemeasurable)
  rw [hfun, law]
  refine h.trans ?_
  simp_rw [map_row_gaussian_var]

/-! ### Transpose invariance -/

/-- Any linear reshaping of the matrix (here: reading entries in another order) is Gaussian. -/
lemma hasGaussianLaw_linear {n m : ℕ} (v : NNReal) {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]
    (L : (Fin n → Fin m → ℝ) →ₗ[ℝ] E) :
    HasGaussianLaw (fun W => L W) (law n m v) :=
  (hasGaussianLaw_id n m v).map_fun (LinearMap.toContinuousLinearMap L)

/-- Law of one entry: N(0, v). -/
lemma map_entry {n m : ℕ} (v : NNReal) (i : Fin n) (j : Fin m) :
    (law n m v).map (fun W : Fin n → Fin m → ℝ => W i j) = gaussianReal 0 v := by
  have h1 : (law n m v).map (fun W : Fin n → Fin m → ℝ => W i)
      = Measure.pi fun _ : Fin m => gaussianReal 0 v :=
    (measurePreserving_eval (fun _ : Fin n => Measure.pi fun _ : Fin m => gaussianReal 0 v) i).map_eq
  have h2 : (Measure.pi fun _ : Fin m => gaussianReal 0 v).map (fun w : Fin m → ℝ => w j)
      = gaussianReal 0 v :=
    (measurePreserving_eval (fun _ : Fin m => gaussianReal 0 v) j).map_eq
  rw [← h2, ← h1, Measure.map_map (measurable_pi_apply j) (measurable_pi_apply i)]
  rfl

/-- The transpose of a matrix with iid N(0, v) entries has iid N(0, v) entries (columns are independent
    Gaussian vectors with independent entries: jointly Gaussian and uncorrelated). -/
lemma law_map_transpose (n m : ℕ) (v : NNReal) :
    (law n m v).map (fun W : Fin n → Fin m → ℝ => fun j i => W i j) = law m n v := by
  have hcol : ∀ j : Fin m, (law n m v).map (fun W : Fin n → Fin m → ℝ => fun i => W i j)
      = Measure.pi fun _ : Fin n => gaussianReal 0 v := by
    intro j
    let L : (Fin n → Fin m → ℝ) →ₗ[ℝ] (Fin n → ℝ) :=
      { toFun := fun W i => W i j
        map_add' := fun _ _ => rfl
        map_smul' := fun _ _ => rfl }
    have hG : HasGaussianLaw (fun W : Fin n → Fin m → ℝ => fun i => W i j) (law n m v) :=
      hasGaussianLaw_linear v L
    have hind : iIndepFun (fun i (W : Fin n → Fin m → ℝ) => W i j) (law n m v) :=
      hG.iIndepFun_of_covariance_eq_zero (X := fun i (W : Fin n → Fin m → ℝ) => W i j) fun i i' hii' => by
        rw [covariance_entry]
        simp [hii']
    rw [(iIndepFun_iff_map_fun_eq_pi_map fun i => (measurable_pi_apply i).eval.aemeasurable).1 hind]
    congr 1
    funext i
    exact map_entry v i j
  let L : (Fin n → Fin m → ℝ) →ₗ[ℝ] (Fin m → Fin n → ℝ) :=
    { toFun := fun W j i => W i j
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl }
  have hG : HasGaussianLaw (fun W : Fin n → Fin m → ℝ => fun j i => W i j) (law n m v) :=
    hasGaussianLaw_linear v L
  have hind : iIndepFun (fun j (W : Fin n → Fin m → ℝ) => fun i => W i j) (law n m v) :=
    hG.iIndepFun_of_covariance_eval (X := fun j i (W : Fin n → Fin m → ℝ) => W i j) fun j j' hjj' i i' => by
      rw [covariance_entry]
      simp [hjj']
  rw [(iIndepFun_iff_map_fun_eq_pi_map fun j => (by fun_prop : Measurable
      fun (W : Fin n → Fin m → ℝ) (i : Fin n) => W i j).aemeasurable).1 hind, law]
  congr 1
  funext j
  exact hcol j

end TensorEngine.GaussianCond
