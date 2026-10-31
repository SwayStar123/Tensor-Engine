/- The Haar-orthogonal law of the engine's orthogonal init (task 41): `nn.init.orthogonal_` is the Q of the QR of an
   iid N(0, 1) matrix with diag(R) > 0, i.e. the Gram-Schmidt `gsCols` of its columns.

   `gsCols` is measurable and equivariant under every orthogonal U (`gsCols_mul`); `haarLaw n` is the law of
   `gsCols G` for G with iid N(0, 1) entries (`gaussMat n`, which has independent N(0, I) columns:
   `gaussMat_eq_cols`). -/
import Mathlib.Analysis.InnerProductSpace.GramSchmidtOrtho
import Mathlib.Analysis.Matrix.MeasurableSpace
import Mathlib.MeasureTheory.Function.SpecialFunctions.Inner
import Mathlib.LinearAlgebra.UnitaryGroup
import Mathlib.Probability.Distributions.Gaussian.Multivariate

open MeasureTheory ProbabilityTheory InnerProductSpace WithLp
open scoped Matrix

noncomputable section

namespace TensorEngine.Programs.Univ.Haar

variable {n : ℕ}

/-- Euclidean ℝⁿ. -/
abbrev E (n : ℕ) := EuclideanSpace ℝ (Fin n)

/-- The matrix with columns C j. -/
def ofCols (C : Fin n → E n) : Matrix (Fin n) (Fin n) ℝ := Matrix.of fun i j => C j i

/-- The columns of G. -/
def cols (G : Matrix (Fin n) (Fin n) ℝ) : Fin n → E n := fun j => toLp 2 fun i => G i j

/-- Gram-Schmidt of the columns (the Q of torch's QR, with the sign fix diag(R) > 0). -/
def gsCols (G : Matrix (Fin n) (Fin n) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  ofCols (gramSchmidtNormed ℝ (cols G))

/-- The matrix with iid N(0, 1) entries. -/
def gaussMat (n : ℕ) : Measure (Matrix (Fin n) (Fin n) ℝ) :=
  (Measure.pi fun _ : Fin n × Fin n => gaussianReal 0 1).map fun x => Matrix.of fun i j => x (i, j)

/-- The law of the orthogonal init. -/
def haarLaw (n : ℕ) : Measure (Matrix (Fin n) (Fin n) ℝ) := (gaussMat n).map gsCols

@[simp] lemma cols_ofCols (C : Fin n → E n) : cols (ofCols C) = C := rfl

@[simp] lemma ofCols_cols (G : Matrix (Fin n) (Fin n) ℝ) : ofCols (cols G) = G := rfl

section GramSchmidt

variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] {ι : Type*} [LinearOrder ι]
  [LocallyFiniteOrderBot ι] [WellFoundedLT ι]

lemma gramSchmidt_eq (f : ι → F) (i : ι) : gramSchmidt ℝ f i =
    f i - ∑ j ∈ Finset.Iio i, (inner ℝ (gramSchmidt ℝ f j) (f i) / ‖gramSchmidt ℝ f j‖ ^ 2) •
      gramSchmidt ℝ f j := by
  simpa using eq_sub_of_add_eq (gramSchmidt_def'' ℝ f i).symm

/-- Gram-Schmidt commutes with linear isometries. -/
lemma gramSchmidt_map {G : Type*} [NormedAddCommGroup G] [InnerProductSpace ℝ G] (T : F →ₗᵢ[ℝ] G)
    (f : ι → F) (i : ι) : gramSchmidt ℝ (T ∘ f) i = T (gramSchmidt ℝ f i) := by
  induction i using WellFoundedLT.induction with
  | _ i ih =>
    rw [gramSchmidt_eq, gramSchmidt_eq, map_sub, map_sum]
    congr 1
    refine Finset.sum_congr rfl fun j hj => ?_
    rw [ih j (Finset.mem_Iio.1 hj), Function.comp_apply, map_smul, LinearIsometry.inner_map_map,
      LinearIsometry.norm_map]

lemma gramSchmidtNormed_map {G : Type*} [NormedAddCommGroup G] [InnerProductSpace ℝ G] (T : F →ₗᵢ[ℝ] G)
    (f : ι → F) (i : ι) : gramSchmidtNormed ℝ (T ∘ f) i = T (gramSchmidtNormed ℝ f i) := by
  simp [gramSchmidtNormed, gramSchmidt_map]

lemma measurable_gramSchmidt {Ω : Type*} [MeasurableSpace Ω] [MeasurableSpace F] [BorelSpace F]
    [SecondCountableTopology F] {f : Ω → ι → F} (hf : ∀ i, Measurable fun ω => f ω i) (i : ι) :
    Measurable fun ω => gramSchmidt ℝ (f ω) i := by
  induction i using WellFoundedLT.induction with
  | _ i ih =>
    rw [funext fun ω => gramSchmidt_eq (f ω) i]
    refine (hf i).sub (Finset.measurable_sum _ fun j hj => ?_)
    have := ih j (Finset.mem_Iio.1 hj)
    exact (((this.inner (hf i)).div (this.norm.pow_const 2))).smul this

end GramSchmidt

lemma measurable_cols : Measurable (cols (n := n)) := by
  refine measurable_pi_iff.2 fun j => ?_
  exact (PiLp.continuous_toLp 2 _).measurable.comp (measurable_pi_iff.2 fun i =>
    (measurable_pi_apply j).comp (measurable_pi_apply i))

lemma measurable_ofCols : Measurable (ofCols (n := n)) := by
  refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_
  exact ((measurable_pi_apply i).comp (PiLp.continuous_ofLp 2 _).measurable).comp (measurable_pi_apply j)

lemma measurable_gsCols : Measurable (gsCols (n := n)) := by
  refine measurable_ofCols.comp (measurable_pi_iff.2 fun j => ?_)
  simp_rw [gramSchmidtNormed]
  have := measurable_gramSchmidt (f := cols (n := n)) (fun i => (measurable_pi_apply i).comp measurable_cols) j
  exact (this.norm.inv).smul this

section Rotation

variable {U : Matrix (Fin n) (Fin n) ℝ}

lemma mulVec_dotProduct (hU : U ∈ Matrix.orthogonalGroup (Fin n) ℝ) (v w : Fin n → ℝ) :
    (U *ᵥ v) ⬝ᵥ (U *ᵥ w) = v ⬝ᵥ w := by
  rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec,
    (Matrix.mem_orthogonalGroup_iff' _ _).1 hU, Matrix.one_mulVec]

/-- x ↦ U x as an isometry of ℝⁿ. -/
def rot (hU : U ∈ Matrix.orthogonalGroup (Fin n) ℝ) : E n →ₗᵢ[ℝ] E n where
  toLinearMap := Matrix.toEuclideanLin U
  norm_map' x := by
    have h : inner ℝ (Matrix.toEuclideanLin U x) (Matrix.toEuclideanLin U x) = inner ℝ x x := by
      rw [EuclideanSpace.inner_eq_star_dotProduct, EuclideanSpace.inner_eq_star_dotProduct]
      simpa [Matrix.toLpLin_apply, dotProduct_comm] using mulVec_dotProduct hU x.ofLp x.ofLp
    rw [real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq] at h
    exact (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).1 h

lemma mul_ofCols (hU : U ∈ Matrix.orthogonalGroup (Fin n) ℝ) (C : Fin n → E n) :
    U * ofCols C = ofCols fun j => rot hU (C j) := by
  ext i j
  simp [ofCols, rot, Matrix.toLpLin_apply, Matrix.mul_apply, Matrix.mulVec, dotProduct]

lemma cols_mul (hU : U ∈ Matrix.orthogonalGroup (Fin n) ℝ) (G : Matrix (Fin n) (Fin n) ℝ) :
    cols (U * G) = fun j => rot hU (cols G j) := by
  rw [← ofCols_cols G, mul_ofCols, cols_ofCols, ofCols_cols]

/-- Gram-Schmidt of the columns is equivariant under left multiplication by any orthogonal U. -/
theorem gsCols_mul (hU : U ∈ Matrix.orthogonalGroup (Fin n) ℝ) (G : Matrix (Fin n) (Fin n) ℝ) :
    gsCols (U * G) = U * gsCols G := by
  rw [gsCols, gsCols, mul_ofCols hU, cols_mul hU]
  exact congrArg ofCols (funext fun j => gramSchmidtNormed_map (rot hU) (cols G) j)

end Rotation

/-- The Gaussian matrix has independent N(0, I) columns. -/
theorem gaussMat_eq_cols (n : ℕ) :
    gaussMat n = (Measure.pi fun _ : Fin n => stdGaussian (E n)).map ofCols := by
  let Ψ : (Fin n → E n) → Fin n × Fin n → ℝ := fun C a => C a.2 a.1
  have hΨ : Measurable Ψ := measurable_pi_iff.2 fun a =>
    ((measurable_pi_apply a.1).comp (PiLp.continuous_ofLp 2 _).measurable).comp (measurable_pi_apply a.2)
  have key : (Measure.pi fun _ : Fin n => stdGaussian (E n)).map Ψ =
      Measure.pi fun _ : Fin n × Fin n => gaussianReal 0 1 := by
    refine (Measure.pi_eq fun s hs => ?_).symm
    have hpre : Ψ ⁻¹' Set.pi Set.univ s =
        Set.pi Set.univ fun j => ofLp ⁻¹' Set.pi Set.univ fun i => s (i, j) := by
      ext C
      simp only [Ψ, Set.mem_pi, Set.mem_univ, true_implies, Set.mem_preimage, Prod.forall]
      exact forall_comm
    rw [Measure.map_apply hΨ (MeasurableSet.univ_pi hs), hpre, Measure.pi_pi]
    have hγ (j : Fin n) : stdGaussian (E n) (ofLp ⁻¹' Set.pi Set.univ fun i => s (i, j)) =
        ∏ i, gaussianReal 0 1 (s (i, j)) := by
      rw [← map_pi_eq_stdGaussian, Measure.map_apply (PiLp.continuous_toLp 2 _).measurable
        (measurableSet_preimage (PiLp.continuous_ofLp 2 _).measurable (MeasurableSet.univ_pi fun i => hs _))]
      exact Measure.pi_pi _ _
    simp_rw [hγ]
    rw [Fintype.prod_prod_type, Finset.prod_comm]
  rw [gaussMat, ← key, Measure.map_map (by fun_prop) hΨ]
  rfl

instance (n : ℕ) : IsProbabilityMeasure (gaussMat n) := by
  rw [gaussMat_eq_cols]
  infer_instance

instance (n : ℕ) : IsProbabilityMeasure (haarLaw n) := by
  rw [haarLaw]
  infer_instance

end TensorEngine.Programs.Univ.Haar
