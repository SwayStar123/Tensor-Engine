/- P51 §2.2 (Lemma 3 input): for an orthogonal projection `P` of rank `D` and a unit vector `c`, the column
   `P (E c)` of a standard Gaussian table `E` has squared norm distributed as χ²_D. -/
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.Analysis.Matrix.Spectrum
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.Limits.Defs

open MeasureTheory ProbabilityTheory Matrix

noncomputable section

namespace TensorEngine.TransposeBounds

/-- The squared norm of `D` coordinates of a standard Gaussian vector has the χ²_D law. -/
lemma pi_sumSq_subset {d D : ℕ} (S : Finset (Fin d)) (hS : S.card = D) :
    (Measure.pi fun _ : Fin d => gaussianReal 0 1).map (fun y => ∑ i ∈ S, y i ^ 2)
      = (Measure.pi fun _ : Fin D => gaussianReal 0 1).map (fun z => ∑ i, z i ^ 2) := by
  classical
  let e : Fin D ≃ S := (S.equivFinOfCardEq hS).symm
  have h1 := (measurePreserving_piEquivPiSubtypeProd (fun _ : Fin d => gaussianReal 0 1) (· ∈ S)).map_eq
  have h2 := Measure.pi_map_piCongrLeft e (β := fun _ : S => ℝ) (fun _ => gaussianReal 0 1)
  have hfst : (fun y : Fin d → ℝ => ∑ i ∈ S, y i ^ 2)
      = (fun w : S → ℝ => ∑ i, w i ^ 2) ∘ Prod.fst ∘ (MeasurableEquiv.piEquivPiSubtypeProd (fun _ : Fin d => ℝ) (· ∈ S)) := by
    funext y
    simp only [Function.comp, MeasurableEquiv.piEquivPiSubtypeProd, MeasurableEquiv.coe_mk, Equiv.piEquivPiSubtypeProd_apply]
    exact (Finset.sum_attach S fun i => y i ^ 2).symm
  have hsum : (fun w : S → ℝ => ∑ i, w i ^ 2) ∘ (MeasurableEquiv.piCongrLeft (fun _ : S => ℝ) e)
      = fun z : Fin D → ℝ => ∑ i, z i ^ 2 := by
    funext z
    simp only [Function.comp]
    rw [← Equiv.sum_comp e]
    simp [MeasurableEquiv.coe_piCongrLeft, Equiv.piCongrLeft_apply_apply]
  rw [hfst, ← Measure.map_map (by fun_prop) (by fun_prop), ← Measure.map_map (by fun_prop) (by fun_prop),
    h1, Measure.map_fst_prod]
  simp only [measure_univ, one_smul]
  have h3 : (Measure.pi fun _ : S => gaussianReal 0 1)
      = (Measure.pi fun _ : Fin D => gaussianReal 0 1).map (MeasurableEquiv.piCongrLeft (fun _ : S => ℝ) e) := h2.symm
  convert (congrArg (Measure.map fun w : S → ℝ => ∑ i, w i ^ 2) h3).trans
    (by rw [Measure.map_map (by fun_prop) (by fun_prop), hsum])

/-- The coordinates of a standard Gaussian vector in any orthonormal basis are again standard Gaussian. -/
lemma pi_map_repr {d : ℕ} (b : OrthonormalBasis (Fin d) ℝ (EuclideanSpace ℝ (Fin d))) :
    (Measure.pi fun _ : Fin d => gaussianReal 0 1).map (fun g => ⇑(b.repr (WithLp.toLp 2 g)))
      = Measure.pi fun _ : Fin d => gaussianReal 0 1 := by
  have h := map_pi_eq_stdGaussian (ι := Fin d)
  have h2 := stdGaussian_map b.repr.symm.symm
  rw [← h, Measure.map_map (by fun_prop) (by fun_prop)] at h2
  have h3 := congrArg (Measure.map (WithLp.ofLp : EuclideanSpace ℝ (Fin d) → Fin d → ℝ)) h2
  rw [Measure.map_map (by fun_prop) (by fun_prop), Measure.map_map (by fun_prop) (by fun_prop)] at h3
  simpa [Function.comp_def] using h3

/-- `E c` has iid standard Gaussian coordinates for a unit vector `c`. -/
lemma col_law {d r : ℕ} (c : Fin r → ℝ) (hc : ∑ l, c l ^ 2 = 1) :
    (Limits.weightLaw d r).map (fun E j => ∑ l, E j l * c l)
      = Measure.pi fun _ : Fin d => gaussianReal 0 1 := by
  have h := Measure.pi_map_pi (μ := fun _ : Fin d => Measure.pi fun _ : Fin r => gaussianReal 0 1)
    (f := fun _ w => ∑ l, w l * c l) (fun _ => (by fun_prop : Measurable _).aemeasurable)
  simp only [Programs.Stab.map_sum_gaussian, hc, Real.toNNReal_one] at h
  exact h

/-- A projected Gaussian table column `P (E c)` has squared norm with the χ²_D law (P51 §2.2). -/
theorem proj_sq_law {d r D : ℕ} (P : Fin d → Fin d → ℝ) (hPt : ∀ i j, P i j = P j i)
    (hPP : ∀ i j, ∑ k, P i k * P k j = P i j) (htr : ∑ i, P i i = D)
    (c : Fin r → ℝ) (hc : ∑ l, c l ^ 2 = 1) :
    (Limits.weightLaw d r).map (fun E => ∑ i, (∑ j, P i j * ∑ l, E j l * c l) ^ 2)
      = (Measure.pi fun _ : Fin D => gaussianReal 0 1).map (fun z => ∑ i, z i ^ 2) := by
  classical
  let M : Matrix (Fin d) (Fin d) ℝ := Matrix.of P
  have hH : M.IsHermitian := Matrix.IsHermitian.ext fun i j => (hPt i j).symm
  have hMM : M * M = M := by
    ext i j
    exact hPP i j
  let b := hH.eigenvectorBasis
  have hlam : ∀ i, hH.eigenvalues i = 0 ∨ hH.eigenvalues i = 1 := by
    intro i
    have hv := hH.mulVec_eigenvectorBasis i
    have h2 : M *ᵥ (M *ᵥ ⇑(b i)) = M *ᵥ ⇑(b i) := by rw [Matrix.mulVec_mulVec, hMM]
    rw [hv, Matrix.mulVec_smul, hv, smul_smul] at h2
    have hne : (⇑(b i) : Fin d → ℝ) ≠ 0 := (WithLp.ofLp_eq_zero 2).ne.2 (b.orthonormal.ne_zero i)
    have h3 : (hH.eigenvalues i * hH.eigenvalues i - hH.eigenvalues i) • (⇑(b i) : Fin d → ℝ) = 0 := by
      rw [sub_smul, h2, sub_self]
    have h4 := (smul_eq_zero.mp h3).resolve_right hne
    rcases mul_eq_zero.mp (show hH.eigenvalues i * (hH.eigenvalues i - 1) = 0 by linarith) with h | h
    · exact Or.inl h
    · exact Or.inr (by linarith)
  let S : Finset (Fin d) := Finset.univ.filter fun i => hH.eigenvalues i = 1
  have hS : S.card = D := by
    have h := hH.trace_eq_sum_eigenvalues
    simp only [RCLike.ofReal_real_eq_id, id] at h
    have htr' : M.trace = D := htr
    have : (S.card : ℝ) = ∑ i, hH.eigenvalues i := by
      rw [Finset.card_filter, Nat.cast_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      rcases hlam i with h | h <;> simp [h]
    exact_mod_cast (this.trans (h.symm.trans htr')).symm.symm
  have key : ∀ g : Fin d → ℝ, ∑ i, (∑ j, P i j * g j) ^ 2 = ∑ i ∈ S, (b.repr (WithLp.toLp 2 g) i) ^ 2 := by
    intro g
    have hsym := Matrix.isSymmetric_toEuclideanLin_iff.mpr hH
    have hcoord : ∀ i, b.repr (WithLp.toLp 2 (M *ᵥ g)) i = hH.eigenvalues i * b.repr (WithLp.toLp 2 g) i := by
      intro i
      rw [OrthonormalBasis.repr_apply_apply, OrthonormalBasis.repr_apply_apply]
      have h1 : WithLp.toLp 2 (M *ᵥ g) = Matrix.toEuclideanLin M (WithLp.toLp 2 g) := by simp
      rw [h1, ← hsym]
      have h2 : Matrix.toEuclideanLin M (b i) = hH.eigenvalues i • b i := by
        ext k
        simpa using congrFun (hH.mulVec_eigenvectorBasis i) k
      rw [h2, real_inner_smul_left]
    have h2 : ∑ i, (∑ j, P i j * g j) ^ 2 = ∑ i, (b.repr (WithLp.toLp 2 (M *ᵥ g)) i) ^ 2 := by
      rw [← EuclideanSpace.real_norm_sq_eq, b.repr.norm_map, EuclideanSpace.real_norm_sq_eq]
      rfl
    rw [h2]
    simp_rw [hcoord, mul_pow]
    rw [Finset.sum_filter]
    refine Finset.sum_congr rfl fun i _ => ?_
    rcases hlam i with h | h <;> simp [h]
  have hcomp : (fun E : Fin d → Fin r → ℝ => ∑ i, (∑ j, P i j * ∑ l, E j l * c l) ^ 2)
      = (fun y : Fin d → ℝ => ∑ i ∈ S, y i ^ 2) ∘ (fun g => ⇑(b.repr (WithLp.toLp 2 g)))
        ∘ (fun E j => ∑ l, E j l * c l) := by
    funext E
    exact key _
  rw [hcomp, ← Measure.map_map (by fun_prop) (by fun_prop), ← Measure.map_map (by fun_prop) (by fun_prop),
    col_law c hc, pi_map_repr b, pi_sumSq_subset S hS]

end TensorEngine.TransposeBounds
