/- Gaussian facts for the Programs area (a self-contained version of the rank-one conditioning step):
   an iid N(0, 1) family indexed by a finite type is a Gaussian measure; two linear maps of it with
   orthogonal coefficient vectors are independent; a linear map with orthonormal coefficient vectors has the
   standard Gaussian law. Consequence (`rank_one`): for a unit vector v and one matrix w0 of the family,
   W_w0 v is a standard Gaussian vector independent of (W_w0 (I − v vᵀ), the other matrices). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.ProductMeasure
import Mathlib.Probability.Moments.Basic
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Defs

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs

/-- The iid N(0, 1) family indexed by a finite type. -/
def stdG (A : Type*) [Fintype A] : Measure (A → ℝ) := Measure.pi fun _ => gaussianReal 0 1

/-- Currying a flat iid Gaussian array preserves the product law. -/
lemma stdG_curry (I J : Type*) [Fintype I] [Fintype J] :
    MeasurePreserving (MeasurableEquiv.curry I J ℝ) (stdG (I × J))
      (Measure.pi fun _ : I => stdG J) := by
  refine ⟨(MeasurableEquiv.curry I J ℝ).measurable, ?_⟩
  simpa only [stdG, Measure.infinitePi_eq_pi] using
    Measure.infinitePi_map_curry (fun (_ : I) (_ : J) => ProbabilityTheory.gaussianReal 0 1)

variable {A : Type*} [Fintype A]

instance : IsProbabilityMeasure (stdG A) := by
  unfold stdG
  infer_instance

instance (M n : ℕ) : IsProbabilityMeasure (matsLaw M n) := by
  unfold matsLaw
  infer_instance

lemma stdG_fin (k : ℕ) : stdG (Fin k) = stdPi k := rfl

lemma stdG_idx (M n : ℕ) : stdG (Idx M n) = matsLaw M n := rfl

instance isGaussian_stdG : IsGaussian (stdG A) := by
  have hind : iIndepFun (fun i (x : A → ℝ) => x i) (stdG A) :=
    iIndepFun_pi (X := fun _ (y : ℝ) => y) (fun _ => aemeasurable_id)
  have hX : ∀ i, HasGaussianLaw (fun x : A → ℝ => x i) (stdG A) := by
    intro i
    have h : (stdG A).map (fun x : A → ℝ => x i) = gaussianReal 0 1 :=
      (measurePreserving_eval (fun _ : A => gaussianReal 0 1) i).map_eq
    exact { aemeasurable := (measurable_pi_apply i).aemeasurable
            isGaussian_map := by rw [h]; infer_instance }
  have h := (iIndepFun.hasGaussianLaw hX hind).isGaussian_map
  simpa using h

lemma map_coord (a : A) : (stdG A).map (fun x : A → ℝ => x a) = gaussianReal 0 1 :=
  (measurePreserving_eval (fun _ : A => gaussianReal 0 1) a).map_eq

lemma integral_stdPi_coord {k : ℕ} (j : Fin k) {f : ℝ → ℝ} (hf : Measurable f) :
    ∫ ξ, f (ξ j) ∂(stdPi k) = ∫ x, f x ∂(gaussianReal 0 1) := by
  have h := measurePreserving_eval (fun _ : Fin k => gaussianReal 0 1) j
  conv_rhs => rw [← h.map_eq]
  rw [integral_map (measurable_pi_apply j).aemeasurable hf.aestronglyMeasurable]
  rfl

lemma memLp_coord (a : A) : MemLp (fun x : A → ℝ => x a) 2 (stdG A) :=
  (memLp_id_gaussianReal (μ := 0) (v := 1) 2).comp_measurePreserving
    (measurePreserving_eval (fun _ : A => gaussianReal 0 1) a)

lemma cov_coord [DecidableEq A] (a b : A) :
    cov[fun x : A → ℝ => x a, fun x => x b; stdG A] = if a = b then 1 else 0 := by
  by_cases h : a = b
  · subst h
    simp only [ite_true]
    have hm : (stdG A).map (fun x : A → ℝ => x a) = gaussianReal 0 1 :=
      (measurePreserving_eval (fun _ : A => gaussianReal 0 1) a).map_eq
    rw [covariance_self (measurable_pi_apply a).aemeasurable,
      ← variance_id_map (measurable_pi_apply a).aemeasurable, hm, variance_id_gaussianReal]
    simp
  · simp only [h, ite_false]
    have hind : iIndepFun (fun i (x : A → ℝ) => x i) (stdG A) :=
      iIndepFun_pi (X := fun _ (y : ℝ) => y) (fun _ => aemeasurable_id)
    exact (hind.indepFun h).covariance_eq_zero (memLp_coord a) (memLp_coord b)

/-- The coefficient vector of a component of a linear map. -/
def coefOf [DecidableEq A] {ι : Type*} (L : (A → ℝ) →ₗ[ℝ] (ι → ℝ)) (i : ι) (a : A) : ℝ :=
  L (Pi.single a 1) i

lemma linear_eq_sum [DecidableEq A] {ι : Type*} (L : (A → ℝ) →ₗ[ℝ] (ι → ℝ)) (x : A → ℝ) (i : ι) :
    L x i = ∑ a, coefOf L i a * x a := by
  conv_lhs => rw [pi_eq_sum_univ' x]
  rw [map_sum, Finset.sum_apply]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [map_smul, Pi.smul_apply, smul_eq_mul, coefOf, mul_comm]

lemma memLp_linear [DecidableEq A] {ι : Type*} (L : (A → ℝ) →ₗ[ℝ] (ι → ℝ)) (i : ι) :
    MemLp (fun x => L x i) 2 (stdG A) := by
  have : (fun x => L x i) = fun x => ∑ a, coefOf L i a * x a := funext fun x => linear_eq_sum L x i
  rw [this]
  exact memLp_finsetSum (f := fun a (x : A → ℝ) => coefOf L i a * x a) _
    fun a _ => (memLp_coord a).const_mul _

/-- Cov(L₁ x i, L₂ x j) = Σ_a (coefficient of x_a in L₁ x i)(coefficient of x_a in L₂ x j). -/
lemma cov_linear [DecidableEq A] {ι κ : Type*} (L₁ : (A → ℝ) →ₗ[ℝ] (ι → ℝ))
    (L₂ : (A → ℝ) →ₗ[ℝ] (κ → ℝ)) (i : ι) (j : κ) :
    cov[fun x => L₁ x i, fun x => L₂ x j; stdG A] = ∑ a, coefOf L₁ i a * coefOf L₂ j a := by
  have h1 : (fun x => L₁ x i) = fun x => ∑ a, coefOf L₁ i a * x a := funext fun x => linear_eq_sum L₁ x i
  have h2 : (fun x => L₂ x j) = fun x => ∑ a, coefOf L₂ j a * x a := funext fun x => linear_eq_sum L₂ x j
  rw [h1, h2, covariance_fun_sum_fun_sum (X := fun a (x : A → ℝ) => coefOf L₁ i a * x a)
    (Y := fun a (x : A → ℝ) => coefOf L₂ j a * x a)
    (fun a => (memLp_coord a).const_mul _) (fun a => (memLp_coord a).const_mul _)]
  simp_rw [covariance_const_mul_left, covariance_const_mul_right, cov_coord]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Finset.sum_eq_single a]
  · simp only [ite_true]
    ring
  · intro b _ hb
    simp [Ne.symm hb]
  · simp

/-- Two linear maps of an iid N(0, 1) family with orthogonal coefficient vectors are independent. -/
lemma indepFun_linear [DecidableEq A] {ι κ : Type*} [Fintype ι] [Fintype κ]
    (L₁ : (A → ℝ) →ₗ[ℝ] (ι → ℝ)) (L₂ : (A → ℝ) →ₗ[ℝ] (κ → ℝ))
    (h : ∀ i j, ∑ a, coefOf L₁ i a * coefOf L₂ j a = 0) :
    IndepFun L₁ L₂ (stdG A) := by
  let L : (A → ℝ) →ₗ[ℝ] (ι → ℝ) × (κ → ℝ) := L₁.prod L₂
  have hL : HasGaussianLaw (fun x => (fun i => L₁ x i, fun j => L₂ x j)) (stdG A) :=
    (IsGaussian.hasGaussianLaw_id (μ := stdG A)).map_fun (LinearMap.toContinuousLinearMap L)
  exact hL.indepFun_of_covariance_eval (X := fun i x => L₁ x i) (Y := fun j x => L₂ x j)
    fun i j => by rw [cov_linear, h]

/-- A linear map of an iid N(0, 1) family with orthonormal coefficient vectors has the iid N(0, 1) law. -/
lemma map_linear_orthonormal [DecidableEq A] {ι : Type*} [Fintype ι] [DecidableEq ι]
    (L : (A → ℝ) →ₗ[ℝ] (ι → ℝ))
    (h : ∀ i j, ∑ a, coefOf L i a * coefOf L j a = if i = j then 1 else 0) :
    (stdG A).map L = stdG ι := by
  have hG : HasGaussianLaw (fun x i => L x i) (stdG A) :=
    (IsGaussian.hasGaussianLaw_id (μ := stdG A)).map_fun (LinearMap.toContinuousLinearMap L)
  have hind : iIndepFun (fun i x => L x i) (stdG A) :=
    hG.iIndepFun_of_covariance_eq_zero fun i j hij => by rw [cov_linear, h, if_neg hij]
  have hmeas : ∀ i, AEMeasurable (fun x => L x i) (stdG A) := fun i =>
    ((continuous_apply i).comp (LinearMap.continuous_of_finiteDimensional L)).measurable.aemeasurable
  rw [show (L : (A → ℝ) → ι → ℝ) = fun x i => L x i from rfl,
    (iIndepFun_iff_map_fun_eq_pi_map hmeas).1 hind]
  show _ = Measure.pi fun _ : ι => gaussianReal 0 1
  congr 1
  funext i
  rw [(hG.eval i).map_eq_gaussianReal]
  have hmean : (stdG A)[fun x => L x i] = 0 := by
    have : (fun x => L x i) = fun x => ∑ a, coefOf L i a * x a := funext fun x => linear_eq_sum L x i
    rw [this, integral_finsetSum _ fun a _ => ((memLp_coord a).const_mul _).integrable one_le_two]
    refine Finset.sum_eq_zero fun a _ => ?_
    rw [integral_const_mul]
    have h0 : ∫ x : A → ℝ, x a ∂(stdG A) = 0 := by
      have := integral_map (μ := stdG A) (φ := fun x : A → ℝ => x a) (f := id)
        (measurable_pi_apply a).aemeasurable aestronglyMeasurable_id
      rw [map_coord] at this
      simpa using this.symm
    rw [h0, mul_zero]
  have hvar : Var[fun x => L x i; stdG A] = 1 := by
    rw [← covariance_self (hmeas i), cov_linear, h, if_pos rfl]
  rw [hmean, hvar]
  simp

/-! ### Rank-one conditioning for one matrix of the family -/

/-- x ↦ W_w0 v (row i: Σ_j W(w0, i, j) v_j), as a linear map. -/
def rowMap {M n : ℕ} (w0 : Fin M) (v : Fin n → ℝ) : (Idx M n → ℝ) →ₗ[ℝ] (Fin n → ℝ) where
  toFun W i := ∑ j, W (w0, i, j) * v j
  map_add' W W' := by
    funext i
    simp [add_mul, Finset.sum_add_distrib]
  map_smul' c W := by
    funext i
    simp [Finset.mul_sum, mul_assoc]

/-- The projection I − v vᵀ. -/
def projPerp {n : ℕ} (v : Fin n → ℝ) (l j : Fin n) : ℝ := (if l = j then 1 else 0) - v l * v j

/-- x ↦ the family with matrix w0 replaced by W_w0 (I − v vᵀ), as a linear map. -/
def restMap {M n : ℕ} (w0 : Fin M) (v : Fin n → ℝ) : (Idx M n → ℝ) →ₗ[ℝ] (Idx M n → ℝ) where
  toFun W c := if c.1 = w0 then ∑ l, W (w0, c.2.1, l) * projPerp v l c.2.2 else W c
  map_add' W W' := by
    funext c
    split_ifs <;> simp [*, add_mul, Finset.sum_add_distrib]
  map_smul' c' W := by
    funext c
    split_ifs <;> simp [*, Finset.mul_sum, mul_assoc]

lemma coefOf_rowMap {M n : ℕ} (w0 : Fin M) (v : Fin n → ℝ) (i : Fin n) (a : Idx M n) :
    coefOf (rowMap w0 v) i a = if a.1 = w0 ∧ a.2.1 = i then v a.2.2 else 0 := by
  obtain ⟨w, i', l⟩ := a
  simp only [coefOf, rowMap, LinearMap.coe_mk, AddHom.coe_mk]
  by_cases hc : w = w0 ∧ i' = i
  · obtain ⟨rfl, rfl⟩ := hc
    simp only [and_self, ite_true]
    rw [Finset.sum_eq_single l]
    · simp
    · intro j _ hj
      simp [Pi.single_apply, Prod.ext_iff, hj]
    · simp
  · rw [if_neg hc]
    refine Finset.sum_eq_zero fun j _ => ?_
    have : ((w0, i, j) : Idx M n) ≠ (w, i', l) := by
      intro he
      simp only [Prod.mk.injEq] at he
      exact hc ⟨he.1.symm, he.2.1.symm⟩
    simp [Pi.single_apply, this]

lemma coefOf_restMap {M n : ℕ} (w0 : Fin M) (v : Fin n → ℝ) (c a : Idx M n) :
    coefOf (restMap w0 v) c a = if c.1 = w0 then (if a.1 = w0 ∧ a.2.1 = c.2.1 then projPerp v a.2.2 c.2.2
      else 0) else (if a = c then 1 else 0) := by
  obtain ⟨w, i', l⟩ := a
  obtain ⟨wc, ic, jc⟩ := c
  simp only [coefOf, restMap, LinearMap.coe_mk, AddHom.coe_mk]
  by_cases hw : wc = w0
  · simp only [hw, ite_true]
    by_cases hc : w = w0 ∧ i' = ic
    · obtain ⟨rfl, rfl⟩ := hc
      simp only [and_self, ite_true]
      rw [Finset.sum_eq_single l]
      · simp
      · intro j _ hj
        simp [Pi.single_apply, Prod.ext_iff, hj]
      · simp
    · rw [if_neg hc]
      refine Finset.sum_eq_zero fun j _ => ?_
      have : ((w0, ic, j) : Idx M n) ≠ (w, i', l) := by
        intro he
        simp only [Prod.mk.injEq] at he
        exact hc ⟨he.1.symm, he.2.1.symm⟩
      simp [Pi.single_apply, this]
  · simp only [hw, ite_false]
    simp [Pi.single_apply, eq_comm]

/-- Rank-one conditioning: for a unit vector v, W_w0 v is a standard Gaussian vector, independent of the
    family with W_w0 replaced by W_w0 (I − v vᵀ). -/
theorem rank_one {M n : ℕ} (w0 : Fin M) (v : Fin n → ℝ) (hv : ∑ j, v j ^ 2 = 1) :
    (matsLaw M n).map (fun W => (rowMap w0 v W, restMap w0 v W))
      = (stdPi n).prod ((matsLaw M n).map (restMap w0 v)) := by
  rw [← stdG_idx, ← stdG_fin]
  have hind : IndepFun (rowMap w0 v) (restMap w0 v) (stdG (Idx M n)) := by
    refine indepFun_linear _ _ fun i c => ?_
    simp_rw [coefOf_rowMap, coefOf_restMap]
    obtain ⟨wc, ic, jc⟩ := c
    rw [Fintype.sum_prod_type, Finset.sum_eq_single w0]
    · rw [Fintype.sum_prod_type, Finset.sum_eq_single i]
      · by_cases hw : wc = w0
        · subst hw
          by_cases hi : i = ic
          · subst hi
            simp only [and_self, ite_true, projPerp]
            simp_rw [mul_sub, mul_ite, mul_one, mul_zero, Finset.sum_sub_distrib, Finset.sum_ite_eq',
              Finset.mem_univ, ite_true]
            rw [show ∑ x, v x * (v x * v jc) = (∑ x, v x ^ 2) * v jc by
              rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun x _ => by ring, hv]
            ring
          · simp [hi]
        · simp [hw, Ne.symm hw]
      · intro b _ hb
        refine Finset.sum_eq_zero fun l _ => ?_
        simp [hb]
      · simp
    · intro b _ hb
      refine Finset.sum_eq_zero fun x _ => ?_
      simp [hb]
    · simp
  have hrow : (stdG (Idx M n)).map (rowMap w0 v) = stdG (Fin n) := by
    refine map_linear_orthonormal _ fun i i' => ?_
    simp_rw [coefOf_rowMap]
    rw [Fintype.sum_prod_type, Finset.sum_eq_single w0]
    · rw [Fintype.sum_prod_type, Finset.sum_eq_single i]
      · by_cases hi : i = i'
        · subst hi
          simp only [and_self, ite_true]
          simpa [sq] using hv
        · simp [hi, Ne.symm hi]
      · intro b _ hb
        refine Finset.sum_eq_zero fun l _ => ?_
        simp [hb]
      · simp
    · intro b _ hb
      refine Finset.sum_eq_zero fun x _ => ?_
      simp [hb]
    · simp
  have hm1 : Measurable (rowMap w0 v) := (LinearMap.continuous_of_finiteDimensional _).measurable
  have hm2 : Measurable (restMap w0 v) := (LinearMap.continuous_of_finiteDimensional _).measurable
  rw [(indepFun_iff_map_prod_eq_prod_map_map hm1.aemeasurable hm2.aemeasurable).1 hind, hrow]

end TensorEngine.Programs
