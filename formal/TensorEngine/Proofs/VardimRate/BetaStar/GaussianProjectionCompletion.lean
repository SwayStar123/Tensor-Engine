-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.GaussianMatrixRows
import TensorEngine.Proofs.Programs.Gauss

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- The sum of independent Gaussian components in complementary orthogonal ranges is standard. -/
theorem gaussian_projection_completion (n : ℕ) (P : Matrix (Fin n) (Fin n) ℝ)
    (hSym : P.transpose=P) (hId : P*P=P) :
    MeasurePreserving (fun z : (Fin n → ℝ) × (Fin n → ℝ) =>
      (1-P).mulVec z.1+P.mulVec z.2)
      ((Programs.stdPi n).prod (Programs.stdPi n)) (Programs.stdPi n) := by
  let μ := Programs.stdPi n
  let f (z : Fin n → ℝ) := (1-P).mulVec z
  let g (z : Fin n → ℝ) := P.mulVec z
  have hf : Measurable f := by
    refine Measurable.of_eval fun i => ?_
    simp only [f,Matrix.mulVec_apply_eq_sum]
    exact measurable_sum _ fun j _ => (measurable_pi_apply j).const_mul _
  have hg : Measurable g := by
    refine Measurable.of_eval fun i => ?_
    simp only [g,Matrix.mulVec_apply_eq_sum]
    exact measurable_sum _ fun j _ => (measurable_pi_apply j).const_mul _
  have ho : (1-P)*P.transpose = 0 := by
    rw [hSym,Matrix.sub_mul,Matrix.one_mul,hId,sub_self]
  have hInd : IndepFun f g μ := by
    apply Programs.indepFun_linear (Matrix.toLin' (1-P)) (Matrix.toLin' P)
    intro i j
    have hh := congrFun (congrFun ho i) j
    simp only [Programs.coefOf,Matrix.toLin'_apply,Matrix.mulVec_single,mul_one,
      MulOpposite.op_one,one_smul]
    change (∑ l, (1-P) i l * P j l) = 0
    simpa only [Matrix.mul_apply,Matrix.transpose_apply,Matrix.zero_apply] using hh
  have h1 : μ.map (fun z => (f z,g z)) = (μ.map f).prod (μ.map g) :=
    (indepFun_iff_map_prod_eq_prod_map_map hf.aemeasurable hg.aemeasurable).1 hInd
  have h2 := Measure.map_prod_map μ μ hf hg
  let add (z : (Fin n → ℝ) × (Fin n → ℝ)) := z.1+z.2
  have ha : Measurable add := measurable_fst.add measurable_snd
  refine ⟨ha.comp (hf.prodMap hg),?_⟩
  change (μ.prod μ).map (add ∘ Prod.map f g) = μ
  rw [← Measure.map_map ha (hf.prodMap hg),← h2,← h1,Measure.map_map ha (hf.prodMk hg)]
  have he : add ∘ (fun z => (f z,g z)) = id := by
    funext z
    unfold add f g
    rw [Function.comp_apply,Matrix.sub_mulVec,Matrix.one_mulVec,sub_add_cancel]
    rfl
  rw [he,Measure.map_id]

/-- An unscaled Gaussian matrix query in a unit direction yields standard independent rows. -/
theorem gaussian_unit_block (m n : ℕ) (u : Fin n → ℝ) (hu : ∑ i, u i^2=1) :
    MeasurePreserving (fun W : Matrix (Fin m) (Fin n) ℝ => W.mulVec u)
      (Measure.pi fun _ : Fin m => Programs.stdPi n) (Programs.stdPi m) := by
  have h := gaussian_matrix_vector_law m n 1 u
  simpa only [one_smul,one_mul,hu,Real.toNNReal_one,Programs.stdPi] using h

end TensorEngine.VardimReal.BetaStar
