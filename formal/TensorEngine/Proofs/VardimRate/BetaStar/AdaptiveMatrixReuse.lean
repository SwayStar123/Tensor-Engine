-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.MatrixMeasurable
import TensorEngine.Proofs.Gaussian.AdaptiveQueries.Matrix

open MeasureTheory ProbabilityTheory
open scoped Matrix ProbabilityTheory

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

open Gaussian.AdaptiveQueries

variable {M N X : Type*} [Fintype M] [Fintype N] [DecidableEq M] [DecidableEq N]
  [MeasurableSpace X]

/-- Use the shared matrix posterior to replace the unread sandwich by an independent matrix draw. -/
theorem adaptive_matrix_residual_copy (q : MatrixQueries M N X) (x : X) (k : ℕ) :
    let μ := matrixLaw M N
    let s := q.transcript x k
    let R := fun (y : Fin (k*matrixWidth M N) → ℝ) (Z : Matrix M N ℝ) =>
      (1-q.outputProjection x y)*Z*(1-q.inputProjection x y)
    (μ.prod μ).map (fun (z : Matrix M N ℝ × Matrix M N ℝ) => (s z.1,R (s z.1) z.1)) =
      (μ.prod μ).map (fun (z : Matrix M N ℝ × Matrix M N ℝ) => (s z.1,R (s z.1) z.2)) := by
  let μ := matrixLaw M N
  let S := Fin (k*matrixWidth M N) → ℝ
  let s := q.transcript x k
  let l (y : S) := 1-q.outputProjection x y
  let r (y : S) := 1-q.inputProjection x y
  let R (z : S × Matrix M N ℝ) := l z.1*z.2*r z.1
  let K := condDistrib id s μ
  let K₀ := Kernel.const S μ
  have hs : Measurable s := q.measurable_transcript x k
  have hl : Measurable l := measurable_const.sub ((q.measurable_outputProjection_joint k).comp (measurable_const.prodMk measurable_id))
  have hr : Measurable r := measurable_const.sub ((q.measurable_inputProjection_joint k).comp (measurable_const.prodMk measurable_id))
  have hR : Measurable R := by
    exact (((hl.comp measurable_fst).matrix_mul measurable_snd).matrix_mul (hr.comp measurable_fst))
  have hK : μ.map s ⊗ₘ K = μ.map (fun W => (s W,W)) := by
    simpa only [K,id_eq] using compProd_map_condDistrib (μ := μ) hs.aemeasurable
      (show AEMeasurable (id : Matrix M N ℝ → Matrix M N ℝ) μ from measurable_id.aemeasurable)
  have hK₀ : μ.map s ⊗ₘ K₀ = (μ.prod μ).map (fun z => (s z.1,z.2)) := by
    calc
      _ = (μ.map s).prod μ := Measure.compProd_const
      _ = (μ.map s).prod (μ.map id) := by rw [Measure.map_id]
      _ = _ := Measure.map_prod_map μ μ hs measurable_id
  have hlI (y : S) : l y*l y = l y := by
    have h := (q.outputProjection_spec x (k := k) y).2.1
    unfold l
    simp only [sub_mul,mul_sub,one_mul,mul_one,h,sub_self,sub_zero]
  have hrI (y : S) : r y*r y = r y := by
    have h := (q.inputProjection_spec x (k := k) y).2.1
    unfold r
    simp only [sub_mul,mul_sub,one_mul,mul_one,h,sub_self,sub_zero]
  have hId (y : S) (Z : Matrix M N ℝ) : R (y,R (y,Z)) = R (y,Z) := by
    change l y*(l y*Z*r y)*r y = l y*Z*r y
    calc
      _ = (l y*l y)*Z*(r y*r y) := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [hlI,hrI]
  have hObs (W : Matrix M N ℝ) : R (s W,q.knownPart x (s W)) = 0 := by
    have h : q.knownPart x (s W) + R (s W,W) = W := by
      have he := q.affineKnownPart_add_residual x 0 (b := 1) zero_lt_one k W
      simpa only [sub_zero] using he
    have hh := congrArg (fun Z => R (s W,Z)) h
    have he (y : S) (A B : Matrix M N ℝ) : R (y,A+B) = R (y,A)+R (y,B) := by
      unfold R
      rw [Matrix.mul_add,Matrix.add_mul]
    change R (s W,q.knownPart x (s W) + R (s W,W)) = _ at hh
    rw [he,hId] at hh
    exact add_right_cancel (hh.trans (zero_add (R (s W,W))).symm)
  have hKnown : ∀ᵐ y ∂μ.map s, R (y,q.knownPart x y) = 0 := by
    have he : MeasurableSet {y : S | R (y,q.knownPart x y) = 0} :=
      measurableSet_eq_fun (hR.comp (measurable_id.prodMk ((q.measurable_affineKnownPart_joint (0 : Matrix M N ℝ) 1 k).comp
        (measurable_const.prodMk measurable_id)))) measurable_const
    exact (ae_map_iff hs.aemeasurable he).2 (ae_of_all _ hObs)
  have hMap : mapParam K R =ᵐ[μ.map s] mapParam K₀ R := by
    filter_upwards [adaptive_matrix_gaussian q x k,hKnown] with y hy hzero
    rw [mapParam_apply K hR,mapParam_apply K₀ hR,Kernel.const_apply]
    let f (Z : Matrix M N ℝ) := R (y,Z)
    let a (Z : Matrix M N ℝ) := q.knownPart x y+R (y,Z)
    have hf : Measurable f := hR.comp measurable_prodMk_left
    have ha : Measurable a := measurable_const.add hf
    change (condDistrib id s μ y).map f = μ.map f
    have h : condDistrib id s μ y = μ.map a := hy
    rw [h,Measure.map_map hf ha]
    congr 1
    funext Z
    change R (y,q.knownPart x y+R (y,Z)) = R (y,Z)
    have he : R (y,q.knownPart x y+R (y,Z)) = R (y,q.knownPart x y)+R (y,R (y,Z)) := by
      unfold R
      rw [Matrix.mul_add,Matrix.add_mul]
    rw [he,hzero,hId,zero_add]
  have hEq : (μ.map (fun W => (s W,W))).map (fun z => (z.1,R z)) =
      ((μ.prod μ).map (fun z => (s z.1,z.2))).map (fun z => (z.1,R z)) := by
    rw [← hK,← hK₀,joint_mapParam _ K hR,joint_mapParam _ K₀ hR]
    letI : IsMarkovKernel (mapParam K R) := mapParam_markov K hR
    letI : IsMarkovKernel (mapParam K₀ R) := mapParam_markov K₀ hR
    exact Measure.compProd_congr hMap
  have hPair : Measurable (fun W : Matrix M N ℝ => (s W,W)) := hs.prodMk measurable_id
  have hPair' : Measurable (fun z : Matrix M N ℝ × Matrix M N ℝ => (s z.1,z.2)) :=
    (hs.comp measurable_fst).prodMk measurable_snd
  rw [Measure.map_map (measurable_fst.prodMk hR) hPair,
    Measure.map_map (measurable_fst.prodMk hR) hPair'] at hEq
  have hF : Measurable (fun W : Matrix M N ℝ => (s W,R (s W,W))) :=
    hs.prodMk (hR.comp (hs.prodMk measurable_id))
  change (μ.prod μ).map ((fun W => (s W,R (s W,W))) ∘ Prod.fst) =
    (μ.prod μ).map (fun z => (s z.1,R (s z.1,z.2)))
  rw [← Measure.map_map hF measurable_fst,measurePreserving_fst.map_eq]
  exact hEq

end TensorEngine.VardimReal.BetaStar
