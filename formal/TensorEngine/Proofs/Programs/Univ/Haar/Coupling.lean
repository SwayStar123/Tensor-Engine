/- The Gaussian-Haar coupling of one matrix (task 41). The K inputs X, followed by the standard basis (`fam`), are
   orthonormalised into an orthonormal-or-zero basis u (`adapted`) whose first K vectors span the inputs. For a matrix
   A, Gram-Schmidt of the images A u_j (`gsImages`, ĝ) gives the coupled matrix `couple A X = Σ_j ĝ_j u_jᵀ`:
   * `couple_mul`: equivariant under left multiplication by an orthogonal U;
   * `norm_couple_sq_le`: a contraction; `couple_mem_orthogonalGroup`: orthogonal when A is injective;
   * `map_couple`: for every X, its law under a Gaussian A is `haarLaw n` (`eq_haarLaw`);
   * `norm_couple_sub_sq_le`: on an input, ‖O x_k − c A x_k‖² ≤ D ‖x_k‖², D the Gram-Schmidt defect of the first K
     images at scale c (`gsDefect`). -/
import TensorEngine.Proofs.Programs.Univ.Haar.Family
import TensorEngine.Proofs.Programs.Univ.Haar.Right

open MeasureTheory InnerProductSpace WithLp Finset
open scoped Matrix

noncomputable section

namespace TensorEngine.Programs.Univ.Haar

variable {n K : ℕ}

/-- The inputs followed by the standard basis. -/
def fam (X : Fin K → E n) : Fin (K + n) → E n := Fin.append X fun i => EuclideanSpace.single i 1

/-- Gram-Schmidt of the inputs and the standard basis: an orthonormal-or-zero basis adapted to the inputs. -/
def adapted (X : Fin K → E n) : Fin (K + n) → E n := gramSchmidtNormed ℝ (fam X)

/-- The images A u_j of the adapted basis. -/
def images (A : Matrix (Fin n) (Fin n) ℝ) (X : Fin K → E n) : Fin (K + n) → E n :=
  fun j => Matrix.toEuclideanLin A (adapted X j)

/-- Gram-Schmidt of the images. -/
def gsImages (A : Matrix (Fin n) (Fin n) ℝ) (X : Fin K → E n) : Fin (K + n) → E n :=
  gramSchmidtNormed ℝ (images A X)

/-- The coupled matrix Σ_j ĝ_j u_jᵀ. -/
def couple (A : Matrix (Fin n) (Fin n) ℝ) (X : Fin K → E n) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i k => ∑ j, gsImages A X j i * adapted X j k

/-- The Gram-Schmidt defect Σ_{j<K} ‖ĝ_j − c A u_j‖² of the first K images at scale c. -/
def gsDefect (c : ℝ) (A : Matrix (Fin n) (Fin n) ℝ) (X : Fin K → E n) : ℝ :=
  ∑ j : Fin K, ‖gsImages A X (Fin.castAdd n j) - c • images A X (Fin.castAdd n j)‖ ^ 2

variable (A : Matrix (Fin n) (Fin n) ℝ) (X : Fin K → E n)

lemma orthZ_adapted : OrthZ (adapted X) := orthZ_gramSchmidtNormed _

lemma orthZ_gsImages : OrthZ (gsImages A X) := orthZ_gramSchmidtNormed _

lemma mem_span_adapted (v : E n) : v ∈ Submodule.span ℝ (Set.range (adapted X)) := by
  have htop : Submodule.span ℝ (Set.range (fam X)) = ⊤ := by
    rw [eq_top_iff, ← (EuclideanSpace.basisFun (Fin n) ℝ).toBasis.span_eq]
    refine Submodule.span_mono ?_
    rintro _ ⟨i, rfl⟩
    exact ⟨Fin.natAdd K i, by simp [fam]⟩
  rw [adapted, span_gramSchmidtNormed_range, span_gramSchmidt, htop]
  trivial

lemma sum_inner_adapted (v : E n) : ∑ j, ⟪adapted X j, v⟫_ℝ • adapted X j = v :=
  (orthZ_adapted X).sum_inner_smul (mem_span_adapted X v)

lemma toEuclideanLin_couple (v : E n) :
    Matrix.toEuclideanLin (couple A X) v = ∑ j, ⟪adapted X j, v⟫_ℝ • gsImages A X j := by
  ext i
  simp only [Matrix.toLpLin_apply, Matrix.mulVec, dotProduct, couple, Matrix.of_apply, PiLp.inner_apply,
    RCLike.inner_apply, conj_trivial, WithLp.ofLp_sum, WithLp.ofLp_smul, Finset.sum_apply, Pi.smul_apply,
    smul_eq_mul, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun k _ => by ring

/-- The coupled matrix is a contraction. -/
lemma norm_couple_sq_le (v : E n) : ‖Matrix.toEuclideanLin (couple A X) v‖ ^ 2 ≤ ‖v‖ ^ 2 := by
  rw [toEuclideanLin_couple, ← (orthZ_adapted X).sum_inner_sq (mem_span_adapted X v)]
  exact (orthZ_gsImages A X).norm_sum_sq_le _

/-! ### Equivariance and orthogonality -/

variable {A}

lemma gsImages_mul {U : Matrix (Fin n) (Fin n) ℝ} (hU : U ∈ Matrix.orthogonalGroup (Fin n) ℝ) :
    gsImages (U * A) X = rot hU ∘ gsImages A X := by
  have : images (U * A) X = rot hU ∘ images A X := by
    funext j
    simp [images, rot, Matrix.toLpLin_apply, Matrix.mulVec_mulVec]
  funext j
  rw [gsImages, this, gramSchmidtNormed_map]
  rfl

/-- The coupling is equivariant under left multiplication by an orthogonal matrix. -/
theorem couple_mul {U : Matrix (Fin n) (Fin n) ℝ} (hU : U ∈ Matrix.orthogonalGroup (Fin n) ℝ) :
    couple (U * A) X = U * couple A X := by
  ext i k
  simp only [couple, gsImages_mul X hU, Matrix.of_apply, Matrix.mul_apply, Function.comp_apply, rot,
    LinearIsometry.coe_mk, Matrix.toLpLin_apply, Matrix.mulVec, dotProduct, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact sum_congr rfl fun l _ => sum_congr rfl fun j _ => by ring

variable (hA : Function.Injective (Matrix.toEuclideanLin A))
include hA

/-- For injective A, Gram-Schmidt of the images vanishes only where the basis does. -/
lemma adapted_eq_zero (j : Fin (K + n)) (h : gsImages A X j = 0) : adapted X j = 0 := by
  have hr : gramSchmidt ℝ (images A X) j = 0 := by
    simpa [gsImages, gramSchmidtNormed] using h
  have hmem := mem_span_of_gramSchmidt_eq_zero hr
  rw [show images A X '' Set.Iio j = Matrix.toEuclideanLin A '' (adapted X '' Set.Iio j) from
    (Set.image_image (Matrix.toEuclideanLin A) (adapted X) _).symm, Submodule.span_image] at hmem
  obtain ⟨y, hy, hyj⟩ := Submodule.mem_map.1 hmem
  rw [hA hyj] at hy
  have hperp : ∀ z ∈ Submodule.span ℝ (adapted X '' Set.Iio j), ⟪adapted X j, z⟫_ℝ = 0 := by
    intro z hz
    induction hz using Submodule.span_induction with
    | mem z hz =>
        obtain ⟨i, hi, rfl⟩ := hz
        exact (orthZ_adapted X).1 (ne_of_gt (Set.mem_Iio.1 hi))
    | zero => exact inner_zero_right _
    | add x y _ _ hx hy => rw [inner_add_right, hx, hy, add_zero]
    | smul c x _ hx => rw [real_inner_smul_right, hx, mul_zero]
  exact inner_self_eq_zero.1 (hperp _ hy)

/-- For injective A the coupled matrix preserves inner products. -/
lemma inner_couple (v w : E n) :
    ⟪Matrix.toEuclideanLin (couple A X) v, Matrix.toEuclideanLin (couple A X) w⟫_ℝ = ⟪v, w⟫_ℝ := by
  have hu := orthZ_adapted X
  have hc : ∀ j, adapted X j = 0 → ⟪adapted X j, v⟫_ℝ * ⟪adapted X j, w⟫_ℝ = 0 := fun j hj => by simp [hj]
  conv_rhs => rw [← sum_inner_adapted X v, ← sum_inner_adapted X w]
  rw [toEuclideanLin_couple, toEuclideanLin_couple, (orthZ_gsImages A X).inner_sum, hu.inner_sum]
  refine sum_congr rfl fun j _ => ?_
  rw [(orthZ_gsImages A X).mul_norm_sq (fun j hj => hc j (adapted_eq_zero X hA j hj)) j, hu.mul_norm_sq hc j]

/-- For injective A the coupled matrix is orthogonal. -/
theorem couple_mem_orthogonalGroup : couple A X ∈ Matrix.orthogonalGroup (Fin n) ℝ := by
  rw [Matrix.mem_orthogonalGroup_iff']
  ext k k'
  have h := inner_couple X hA (EuclideanSpace.single k 1) (EuclideanSpace.single k' 1)
  rw [EuclideanSpace.inner_single_left, PiLp.single_apply] at h
  rw [map_one, one_mul] at h
  rw [Matrix.mul_apply, Matrix.one_apply, ← h]
  simp only [Matrix.toLpLin_apply, PiLp.inner_apply, RCLike.inner_apply, conj_trivial, Matrix.transpose_apply,
    EuclideanSpace.single, PiLp.ofLp_single, Matrix.mulVec_single_one, Matrix.col_apply]
  exact sum_congr rfl fun i _ => mul_comm _ _

omit hA

/-! ### The law of the coupled matrix -/

/-- All Gram-Schmidt residuals of the columns nonzero ⇒ the matrix is injective. -/
lemma injective_of_gramSchmidt_ne_zero (h : ∀ i, gramSchmidt ℝ (cols A) i ≠ 0) :
    Function.Injective (Matrix.toEuclideanLin A) := by
  have hli : LinearIndependent ℝ (gramSchmidt ℝ (cols A)) :=
    linearIndependent_of_ne_zero_of_inner_eq_zero h fun i j hij => gramSchmidt_orthogonal ℝ _ hij
  have htop : Submodule.span ℝ (Set.range (cols A)) = ⊤ := by
    rw [← span_gramSchmidt ℝ]
    exact hli.span_eq_top_of_card_eq_finrank' (by simp)
  have hcol : LinearIndependent ℝ A.col :=
    (linearIndependent_of_top_le_span_of_card_eq_finrank htop.ge (by simp)).map'
      (WithLp.linearEquiv 2 ℝ (Fin n → ℝ)).toLinearMap (LinearEquiv.ker _)
  intro v w hvw
  simp only [Matrix.toLpLin_apply] at hvw
  exact WithLp.ofLp_injective 2 (Matrix.mulVec_injective_iff.2 hcol (WithLp.toLp_injective 2 hvw))

lemma measurable_coord {α : Type*} [MeasurableSpace α] {g : α → E n} (hg : Measurable g) (i : Fin n) :
    Measurable fun a => g a i :=
  ((measurable_pi_apply i).comp (PiLp.continuous_ofLp 2 _).measurable).comp hg

lemma measurable_of_coord {α : Type*} [MeasurableSpace α] {g : α → E n} (hg : ∀ i, Measurable fun a => g a i) :
    Measurable g :=
  (PiLp.continuous_toLp 2 _).measurable.comp (measurable_pi_iff.2 hg)

lemma measurable_gramSchmidtNormed {Ω ι : Type*} [MeasurableSpace Ω] [LinearOrder ι] [LocallyFiniteOrderBot ι]
    [WellFoundedLT ι] {f : Ω → ι → E n} (hf : ∀ i, Measurable fun ω => f ω i) (i : ι) :
    Measurable fun ω => gramSchmidtNormed ℝ (f ω) i := by
  simp_rw [gramSchmidtNormed]
  have := measurable_gramSchmidt hf i
  exact (this.norm.inv).smul this

section Measurable

/-- The pairs (matrix, inputs). -/
local notation "Pair" => Matrix (Fin n) (Fin n) ℝ × (Fin K → E n)

lemma measurable_adapted (j : Fin (K + n)) : Measurable fun p : Pair => adapted p.2 j := by
  have hfam : ∀ j, Measurable fun X : Fin K → E n => fam X j := fun j => by
    refine Fin.addCases (fun k => ?_) (fun i => ?_) j
    · simpa [fam] using measurable_pi_apply k
    · simp [fam]
  exact (measurable_gramSchmidtNormed hfam j).comp measurable_snd

lemma measurable_images (j : Fin (K + n)) : Measurable fun p : Pair => images p.1 p.2 j := by
  refine measurable_of_coord fun i => ?_
  have hentry : ∀ k, Measurable fun p : Pair => p.1 i k := fun k =>
    (show Measurable fun A : Matrix (Fin n) (Fin n) ℝ => A i k from
      (measurable_pi_apply k).comp (measurable_pi_apply i)).comp measurable_fst
  simp only [images, Matrix.toLpLin_apply, Matrix.mulVec, dotProduct]
  exact Finset.measurable_sum _ fun k _ => (hentry k).mul (measurable_coord (measurable_adapted j) k)

lemma measurable_gsImages (j : Fin (K + n)) : Measurable fun p : Pair => gsImages p.1 p.2 j :=
  measurable_gramSchmidtNormed measurable_images j

lemma measurable_couple : Measurable fun p : Pair => couple p.1 p.2 := by
  refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun k => ?_
  simp only [couple, Matrix.of_apply]
  exact Finset.measurable_sum _ fun j _ =>
    (measurable_coord (measurable_gsImages j) i).mul (measurable_coord (measurable_adapted j) k)

lemma measurable_gsDefect (c : ℝ) : Measurable fun p : Pair => gsDefect c p.1 p.2 :=
  Finset.measurable_sum _ fun j _ =>
    ((measurable_gsImages (Fin.castAdd n j)).sub ((measurable_images (Fin.castAdd n j)).const_smul c)).norm.pow_const 2

end Measurable

lemma measurable_couple_left : Measurable fun A : Matrix (Fin n) (Fin n) ℝ => couple A X := by
  have h1 := measurable_couple (n := n) (K := K)
  have h2 : Measurable fun A : Matrix (Fin n) (Fin n) ℝ => (A, X) := measurable_id.prodMk measurable_const
  have h3 := h1.comp h2
  exact h3

/-- **The coupled matrix is Haar.** For any inputs X, the law of `couple A X` under a Gaussian A is `haarLaw n`. -/
theorem map_couple : (gaussMat n).map (couple · X) = haarLaw n := by
  have hm := measurable_couple_left X
  refine eq_haarLaw ((ae_map_iff hm.aemeasurable measurableSet_orthogonalGroup).2 ?_) fun U hU => ?_
  · filter_upwards [gramSchmidt_cols_ne_zero_ae n] with A hA
    exact couple_mem_orthogonalGroup X (injective_of_gramSchmidt_ne_zero hA)
  · rw [Measure.map_map (measurable_const_mul U) hm,
      show ((U * ·) ∘ (couple · X)) = (couple · X) ∘ (U * ·) from funext fun A => (couple_mul X hU).symm,
      ← Measure.map_map hm (measurable_const_mul U), gaussMat_map_mul hU]

/-! ### Closeness on the inputs -/

variable (A)

lemma inner_adapted_input (k : Fin K) {j : Fin (K + n)} (h : Fin.castAdd n k < j) : ⟪adapted X j, X k⟫_ℝ = 0 := by
  have := gramSchmidt_inv_triangular ℝ (fam X) h
  rw [show fam X (Fin.castAdd n k) = X k from Fin.append_left _ _ _] at this
  simp [adapted, gramSchmidtNormed, real_inner_smul_left, this]

/-- On input k, the coupled matrix is c A up to the Gram-Schmidt defect: ‖O x_k − c A x_k‖² ≤ D ‖x_k‖². -/
theorem norm_couple_sub_sq_le (c : ℝ) (k : Fin K) :
    ‖Matrix.toEuclideanLin (couple A X) (X k) - c • Matrix.toEuclideanLin A (X k)‖ ^ 2
      ≤ gsDefect c A X * ‖X k‖ ^ 2 := by
  have htail : ∀ i : Fin n, ⟪adapted X (Fin.natAdd K i), X k⟫_ℝ = 0 := fun i =>
    inner_adapted_input X k (Fin.lt_def.2 (by simp; omega))
  have hAx : Matrix.toEuclideanLin A (X k) = ∑ j, ⟪adapted X j, X k⟫_ℝ • images A X j := by
    conv_lhs => rw [← sum_inner_adapted X (X k)]
    simp [map_sum, map_smul, images]
  have hexp : Matrix.toEuclideanLin (couple A X) (X k) - c • Matrix.toEuclideanLin A (X k)
      = ∑ j : Fin K, ⟪adapted X (Fin.castAdd n j), X k⟫_ℝ
          • (gsImages A X (Fin.castAdd n j) - c • images A X (Fin.castAdd n j)) := by
    rw [toEuclideanLin_couple, hAx, smul_sum, ← sum_sub_distrib, Fin.sum_univ_add]
    simp only [htail, zero_smul, smul_zero, sub_zero, sum_const_zero, add_zero, smul_sub, smul_comm c]
  have hpars : ∑ j : Fin K, ⟪adapted X (Fin.castAdd n j), X k⟫_ℝ ^ 2 ≤ ‖X k‖ ^ 2 := by
    rw [← (orthZ_adapted X).sum_inner_sq (mem_span_adapted X (X k)), Fin.sum_univ_add]
    exact le_add_of_nonneg_right (sum_nonneg fun _ _ => sq_nonneg _)
  have hcs := sum_mul_sq_le_sq_mul_sq univ (fun j : Fin K => |⟪adapted X (Fin.castAdd n j), X k⟫_ℝ|)
    fun j => ‖gsImages A X (Fin.castAdd n j) - c • images A X (Fin.castAdd n j)‖
  simp only [sq_abs] at hcs
  rw [hexp]
  calc _ ≤ (∑ j : Fin K, |⟪adapted X (Fin.castAdd n j), X k⟫_ℝ|
          * ‖gsImages A X (Fin.castAdd n j) - c • images A X (Fin.castAdd n j)‖) ^ 2 := by
        refine pow_le_pow_left₀ (norm_nonneg _) ((norm_sum_le _ _).trans (le_of_eq ?_)) 2
        exact sum_congr rfl fun j _ => by rw [norm_smul, Real.norm_eq_abs]
    _ ≤ _ := hcs
    _ ≤ ‖X k‖ ^ 2 * gsDefect c A X := mul_le_mul_of_nonneg_right hpars (sum_nonneg fun _ _ => sq_nonneg _)
    _ = _ := mul_comm _ _

end TensorEngine.Programs.Univ.Haar
