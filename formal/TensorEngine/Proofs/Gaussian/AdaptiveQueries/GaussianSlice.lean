import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Gaussian.AdaptiveQueries.Innovations
import TensorEngine.Proofs.Gaussian.AdaptiveQueries.AdaptiveKernel

open MeasureTheory ProbabilityTheory
open TensorEngine.Programs (stdG coefOf indepFun_linear)
open scoped Matrix ProbabilityTheory

noncomputable section

namespace TensorEngine.Gaussian.AdaptiveQueries

variable {A : Type*} [Fintype A] [DecidableEq A]

/-- A scalar query is independent of a linear image annihilating its direction. -/
lemma gaussian_orthogonal_split (J : Matrix A A ℝ) (d : A → ℝ) (hd : J.mulVec d = 0) :
    (fun G => dotProduct d G) ⟂ᵢ[stdG A] J.mulVec := by
  let L : (A → ℝ) →ₗ[ℝ] (Fin 1 → ℝ) :=
    (Matrix.of fun (_ : Fin 1) j => d j).mulVecLin
  have hL (i : Fin 1) (j : A) : coefOf L i j = d j := by
    simp [L, coefOf, Matrix.mulVec, dotProduct, Pi.single_apply, mul_ite]
  have hJ (i j : A) : coefOf J.mulVecLin i j = J i j := by
    simp [coefOf, Matrix.mulVec, dotProduct, Pi.single_apply, mul_ite]
  have h := indepFun_linear L J.mulVecLin fun i j => by
    simp_rw [hL, hJ, mul_comm (d _)]
    exact congrFun hd j
  exact h.comp (measurable_pi_apply (0 : Fin 1)) measurable_id

/-- Disintegrate one scalar observation on a fixed affine Gaussian slice. -/
lemma affine_gaussian_step (Q : Matrix A A ℝ)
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
  have hJd : J.mulVec d = 0 := by
    rw [show J = _ from rfl, Matrix.sub_mulVec, innovation_mulVec, hd]
    by_cases hn : dotProduct d d = 0
    · simp [dotProduct_self_eq_zero.mp hn]
    · simp [div_self hn]
  have hind : r ⟂ᵢ[stdG A] J.mulVec := by
    have hf : Measurable (fun t : ℝ => r₀ + b * t) := by fun_prop
    exact (gaussian_orthogonal_split J d hJd).comp hf measurable_id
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
