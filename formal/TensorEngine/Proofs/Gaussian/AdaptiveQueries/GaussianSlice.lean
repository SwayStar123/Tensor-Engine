import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Gaussian.AdaptiveQueries.Innovations
import TensorEngine.Proofs.Gaussian.AdaptiveQueries.AdaptiveKernel

open MeasureTheory ProbabilityTheory
open TensorEngine.Programs (stdG coefOf indepFun_linear map_linear_orthonormal map_coord)
open scoped Matrix ProbabilityTheory

noncomputable section

namespace TensorEngine.Gaussian.AdaptiveQueries

variable {A : Type*} [Fintype A] [DecidableEq A]

/-- One fixed unit direction in the residual space splits off an independent scalar Gaussian. -/
lemma gaussian_orthogonal_split (Q : Matrix A A ℝ) (_hQ : Q.transpose = Q) (_hQQ : Q * Q = Q)
    (u : A → ℝ) (hu : Q.mulVec u = u) (hunit : dotProduct u u = 1) :
    (fun G => dotProduct u G) ⟂ᵢ[stdG A] (fun G => (Q - Matrix.vecMulVec u u).mulVec G) ∧
      (stdG A).map (dotProduct u) = gaussianReal 0 1 := by
  let L : (A → ℝ) →ₗ[ℝ] (Fin 1 → ℝ) :=
    (Matrix.of (fun (_ : Fin 1) (j : A) => u j)).mulVecLin
  let B : Matrix A A ℝ := Q - Matrix.vecMulVec u u
  let T := B.mulVecLin
  have hL (i : Fin 1) (j : A) : coefOf L i j = u j := by
    simp [L, coefOf, Matrix.mulVec, dotProduct, Pi.single_apply, mul_ite]
  have hT (i j : A) : coefOf T i j = B i j := by
    simp [T, coefOf, Matrix.mulVec, dotProduct, Pi.single_apply, mul_ite]
  have hmeas : Measurable (L : (A → ℝ) → Fin 1 → ℝ) :=
    (LinearMap.continuous_of_finiteDimensional L).measurable
  have heval : (dotProduct u : (A → ℝ) → ℝ) = (fun w : Fin 1 → ℝ => w 0) ∘ L := rfl
  have hBu (j : A) : ∑ i, u i * B j i = 0 := by
    simp_rw [mul_comm (u _) (B _ _)]
    change B.mulVec u j = 0
    rw [show B = Q - Matrix.vecMulVec u u from rfl, Matrix.sub_mulVec,
      hu, Matrix.vecMulVec_mulVec, hunit]
    simp
  constructor
  · have h := indepFun_linear L T (fun i j => by simpa only [hL,hT] using hBu j)
    rw [heval]
    exact h.comp (measurable_pi_apply (0 : Fin 1)) measurable_id
  · rw [heval, ← Measure.map_map (measurable_pi_apply _) hmeas,
      map_linear_orthonormal L (fun i j => by
        simp_rw [hL, ite_eq_left (Subsingleton.elim i j)]
        exact hunit)]
    exact map_coord 0

/-- Disintegrate one scalar observation on a fixed affine Gaussian slice. -/
lemma affine_gaussian_step (Q : Matrix A A ℝ) (hQ : Q.transpose = Q) (hQQ : Q * Q = Q)
    (d g : A → ℝ) (hd : Q.mulVec d = d) (r₀ b : ℝ) (hb : b ≠ 0) :
    let J := Q - (dotProduct d d)⁻¹ • Matrix.vecMulVec d d
    let r := fun Z => r₀ + b * dotProduct d Z
    (stdG A).map (fun Z => (r Z, g + Q.mulVec Z)) =
      (stdG A).map r ⊗ₘ mapParam (Kernel.const ℝ (stdG A)) (fun z : ℝ × (A → ℝ) =>
        g + (((z.1-r₀)/b)/dotProduct d d) • d + J.mulVec z.2) := by
  let J := Q - (dotProduct d d)⁻¹ • Matrix.vecMulVec d d
  let r := fun Z => r₀ + b * dotProduct d Z
  let U := fun ρ : ℝ => g + (((ρ-r₀)/b)/dotProduct d d) • d
  have hr : Measurable r := measurable_const.add ((measurable_dot measurable_const measurable_id).const_mul _)
  have hJ : Measurable J.mulVec := measurable_mv (fun _ _ => measurable_const) measurable_id
  have hU : Measurable U :=
    measurable_const.add ((((measurable_id.sub_const _).div_const _).div_const _).smul measurable_const)
  have hind : r ⟂ᵢ[stdG A] J.mulVec := by
    by_cases hz : d = 0
    · have he : r = fun _ => r₀ := by simp [r,hz]
      rw [he]
      exact indepFun_const_left _ _
    let s := Real.sqrt (dotProduct d d)
    have hdd : 0 < dotProduct d d := by
      have hn : 0 ≤ dotProduct d d := Finset.sum_nonneg fun i _ => mul_self_nonneg _
      exact lt_of_le_of_ne hn (Ne.symm fun he => hz (dotProduct_self_eq_zero.1 he))
    have hs : 0 < s := Real.sqrt_pos.2 hdd
    have hss : s^2 = dotProduct d d := Real.sq_sqrt hdd.le
    let u := s⁻¹ • d
    have hu : Q.mulVec u = u := by simp [u,Matrix.mulVec_smul,hd]
    have huu : dotProduct u u = 1 := by
      rw [show u = s⁻¹ • d from rfl, smul_dotProduct,dotProduct_smul,smul_eq_mul,smul_eq_mul,←hss]
      field_simp
    have hR : Matrix.vecMulVec u u = (dotProduct d d)⁻¹ • Matrix.vecMulVec d d := by
      ext i j
      change (s⁻¹ * d i) * (s⁻¹ * d j) = (dotProduct d d)⁻¹ * (d i * d j)
      rw [← hss]
      field_simp
    have h := (gaussian_orthogonal_split Q hQ hQQ u hu huu).1
    rw [hR] at h
    let v := fun t : ℝ => r₀ + b * (s*t)
    have vmeas : Measurable v := by fun_prop
    have he : v ∘ dotProduct u = r := by
      funext Z
      change r₀ + b * (s * dotProduct (s⁻¹ • d) Z) = _
      have ht : s * dotProduct (s⁻¹ • d) Z = dotProduct d Z := by
        rw [smul_dotProduct, smul_eq_mul, ←mul_assoc, mul_inv_cancel₀ hs.ne', one_mul]
      rw [ht]
    rw [← he]
    exact h.comp vmeas measurable_id
  have hdecomp (Z : A → ℝ) : U (r Z) + J.mulVec Z = g + Q.mulVec Z := by
    have hr' : (r Z - r₀) / b = dotProduct d Z := by
      simp only [r, add_sub_cancel_left, mul_div_cancel_left₀ _ hb]
    change g + (((r Z-r₀)/b)/dotProduct d d) • d + J.mulVec Z = _
    rw [hr', show J = _ from rfl, Matrix.sub_mulVec, innovation_mulVec]
    abel
  let T : ℝ × (A → ℝ) → ℝ × (A → ℝ) := fun z => (z.1, U z.1 + z.2)
  have hT : Measurable T := measurable_fst.prodMk ((hU.comp measurable_fst).add measurable_snd)
  let N := (stdG A).map r
  have : IsProbabilityMeasure N := (Measure.isProbabilityMeasure_map_iff hr.aemeasurable).2 inferInstance
  calc
    _ = ((stdG A).map fun Z => (r Z,J.mulVec Z)).map T := by
      rw [Measure.map_map hT (hr.prodMk hJ)]
      exact Measure.map_congr (ae_of_all _ fun Z => Prod.ext rfl (hdecomp Z).symm)
    _ = (N.prod ((stdG A).map J.mulVec)).map T := by
      rw [hind.map_prod_eq_prod_map_map hr.aemeasurable hJ.aemeasurable]
    _ = (N.prod (stdG A)).map (fun z : ℝ × (A → ℝ) => (z.1, U z.1 + J.mulVec z.2)) := by
      have heq : N.prod ((stdG A).map J.mulVec) = (N.prod (stdG A)).map (Prod.map id J.mulVec) := by
        simpa only [Measure.map_id] using Measure.map_prod_map N (stdG A) measurable_id hJ
      rw [heq, Measure.map_map hT (measurable_id.prodMap hJ)]
      rfl
    _ = _ := by
      rw [← Measure.compProd_const]
      exact joint_mapParam N (Kernel.const ℝ (stdG A)) ((hU.comp measurable_fst).add (hJ.comp measurable_snd))

end TensorEngine.Gaussian.AdaptiveQueries
