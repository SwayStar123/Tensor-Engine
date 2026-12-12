import Mathlib.Algebra.Order.Star.Real
import TensorEngine.Proofs.BorelFeedback.Envelope
import TensorEngine.Proofs.Programs.K4
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.Programs.Univ.Layered.Interp

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

variable {N m : ℕ}

abbrev PairedDraw (N : ℕ) := Idx 2 N → ℝ

def pairedRows (v : Row N) (W : PairedDraw N) : Row N × Row N :=
  (rowMap 1 v W,rowMap 0 v W)

lemma measurable_pairedRows (v : Row N) : Measurable (pairedRows v) :=
  (LinearMap.continuous_of_finiteDimensional (rowMap (M := 2) 1 v)).measurable.prodMk
    (LinearMap.continuous_of_finiteDimensional (rowMap (M := 2) 0 v)).measurable

/-- Two independent columns together with the projection of the reused matrix. -/
lemma paired_rows_residual (v : Row N) (hv : ∑ j, v j ^ 2 = 1) :
    let R := fun W : PairedDraw N => blk (restMap 0 v W) 0
    (matsLaw 2 N).map (fun W => (pairedRows v W,R W)) =
      ((stdPi N).prod (stdPi N)).prod ((matsLaw 2 N).map R) := by
  intro R
  let μ := matsLaw 2 N
  let ν := stdPi N
  let X (i : Fin 2) (W : PairedDraw N) := (rowMap i v W,restMap i v W)
  have hX (i) : Measurable (X i) :=
    (LinearMap.continuous_of_finiteDimensional (rowMap i v)).measurable.prodMk
      (LinearMap.continuous_of_finiteDimensional (restMap i v)).measurable
  let b := fun W : PairedDraw N => blk W 0
  have hb : Measurable b := measurable_blk _
  let Y := fun W : PairedDraw N => (rowMap 0 v W,R W)
  have hY : Measurable Y :=
    (measurable_id.prodMap hb).comp (hX 0)
  have h1 : μ.map Y = ν.prod (μ.map R) := by
    have hr : Measurable (restMap (M := 2) 0 v) :=
      (LinearMap.continuous_of_finiteDimensional _).measurable
    change μ.map (Prod.map id b ∘ X 0) = _
    rw [← Measure.map_map (measurable_id.prodMap hb) (hX 0),
      show μ.map (X 0) = ν.prod (μ.map (restMap 0 v)) from rank_one _ _ hv,
      ← Measure.map_prod_map _ _ measurable_id hb,Measure.map_id,Measure.map_map hb hr]
    rfl
  have h2 : (fun W => (pairedRows v W,R W)) =
      MeasurableEquiv.prodAssoc.symm ∘ Prod.map id Y ∘ X 1 := by
    funext W
    change ((rowMap 1 v W,rowMap 0 v W),R W) =
      ((rowMap 1 v W,rowMap 0 v (restMap 1 v W)), R (restMap 1 v W))
    rfl
  have h3 : Y ∘ restMap 1 v = Y := by
    funext W
    rfl
  have hr : Measurable (restMap (M := 2) 1 v) :=
    (LinearMap.continuous_of_finiteDimensional _).measurable
  rw [h2,← Measure.map_map MeasurableEquiv.prodAssoc.symm.measurable
    ((measurable_id.prodMap hY).comp (hX 1)),← Measure.map_map (measurable_id.prodMap hY) (hX 1),
    show (matsLaw 2 N).map (X 1) = ν.prod (μ.map (restMap 1 v)) from rank_one _ _ hv,
    ← Measure.map_prod_map _ _ measurable_id hY,Measure.map_id,Measure.map_map hY hr,h3,h1]
  exact (measurePreserving_prodAssoc ν ν (μ.map R)).symm.map_eq

lemma paired_rows_law (v : Row N) (hv : ∑ j, v j ^ 2 = 1) :
    (matsLaw 2 N).map (pairedRows v) = (stdPi N).prod (stdPi N) := by
  let R := fun W : PairedDraw N => blk (restMap 0 v W) 0
  have hr : Measurable R := (measurable_blk _).comp
    (LinearMap.continuous_of_finiteDimensional (restMap 0 v)).measurable
  have : IsProbabilityMeasure ((matsLaw 2 N).map R) :=
    (Measure.isProbabilityMeasure_map_iff hr.aemeasurable).2 inferInstance
  have h := paired_rows_residual v hv
  change (matsLaw 2 N).map (Prod.fst ∘ fun W => (pairedRows v W,R W)) = _
  rw [← Measure.map_map measurable_fst ((measurable_pairedRows v).prodMk hr),h,
    Measure.map_fst_prod,measure_univ,one_smul]

def residualRead (g : Row N × Row N → Row N) (j : Fin N)
    (x : (Row N × Row N) × (Fin N → Row N)) : ℝ :=
  (∑ i, x.2 i j * g x.1 i) / √(N:ℝ)

private lemma projPerp_energy (v : Row N) (hv : ∑ j, v j ^ 2 = 1) (j : Fin N) :
    ∑ i, projPerp v i j ^ 2 ≤ 1 := by
  simp only [projPerp,sub_sq,ite_pow,one_pow,zero_pow two_ne_zero,mul_pow,
    Finset.sum_add_distrib,Finset.sum_sub_distrib,mul_ite,mul_zero,ite_mul,
    zero_mul,Finset.sum_ite_eq',Finset.mem_univ,ite_true]
  rw [← Finset.sum_mul,hv]
  nlinarith [sq_nonneg (v j)]

private lemma residual_fixed (v : Row N) (hv : ∑ j, v j ^ 2 = 1)
    (g : Row N) (hg : ∀ i, |g i| ≤ 2) (j : Fin N) {s : ℝ} (hs : 0 ≤ s) :
    matsLaw 2 N {W | (∑ i, restMap 0 v W (0,i,j) * g i) / √(N:ℝ) ≤ -(2*s)} ≤
      ENNReal.ofReal (Real.exp (-(s^2)/2)) := by
  have hN : 0 < (N:ℝ) := Nat.cast_pos.2 (Fin.pos j)
  let a (i) := -(g i) / (2*√(N:ℝ))
  have ha : ∑ i, a i^2 ≤ 1 := by
    have h (i) : a i ^ 2 ≤ 1/(N:ℝ) := by
      unfold a
      rw [div_pow,mul_pow,Real.sq_sqrt hN.le,neg_sq]
      have hsq := pow_le_pow_left₀ (abs_nonneg _) (hg i) 2
      rw [sq_abs] at hsq
      field_simp
      nlinarith
    exact (Finset.sum_le_sum (fun i _ => h i)).trans_eq (by simp [hN.ne'])
  have he := Stab.bilinear_tail (M := 2) 0 a (fun i => projPerp v i j)
    ((mul_le_of_le_one_left (by positivity) ha).trans (projPerp_energy v hv j)) hs
  refine (measure_mono ?_).trans he
  intro W h
  change (∑ i, restMap 0 v W (0,i,j) * g i) / √(N:ℝ) ≤ -(2*s) at h
  change s ≤ ∑ i, ∑ l, a i * W (0,i,l) * projPerp v l j
  have hEq (i) : ∑ l, a i * W (0,i,l) * projPerp v l j =
      -(restMap 0 v W (0,i,j) * g i) / (2*√(N:ℝ)) := by
    change _ = -((∑ l, W (0,i,l) * projPerp v l j) * g i) / _
    rw [Finset.sum_mul,← Finset.sum_neg_distrib,Finset.sum_div]
    unfold a
    exact Finset.sum_congr rfl fun _ _ => by ring
  simp_rw [hEq]
  rw [← Finset.sum_div,Finset.sum_neg_distrib]
  linarith [show -(∑ i, restMap 0 v W (0,i,j)*g i)/(2*√(N:ℝ)) =
    -((∑ i, restMap 0 v W (0,i,j)*g i)/√(N:ℝ))/2 by ring]

lemma residual_tail (v : Row N) (hv : ∑ j, v j ^ 2 = 1)
    {g : Row N × Row N → Row N} (hm : Measurable g) (hg : ∀ u i, |g u i| ≤ 2)
    (j : Fin N) {s : ℝ} (hs : 0 ≤ s) :
    matsLaw 2 N {W | residualRead g j (pairedRows v W,blk (restMap 0 v W) 0) ≤ -(2*s)} ≤
      ENNReal.ofReal (Real.exp (-(s^2)/2)) := by
  let R := fun W : PairedDraw N => blk (restMap 0 v W) 0
  have hr : Measurable R := (measurable_blk _).comp
    (LinearMap.continuous_of_finiteDimensional (restMap 0 v)).measurable
  let T := {x | residualRead g j x ≤ -(2*s)}
  have hT : MeasurableSet T :=
    measurableSet_le (by
      unfold residualRead
      fun_prop) measurable_const
  have h := paired_rows_residual v hv
  refine (Measure.le_map_apply ((measurable_pairedRows v).prodMk hr).aemeasurable T).trans ?_
  rw [h,Measure.prod_apply hT]
  refine (lintegral_mono (g := fun _ => ENNReal.ofReal (Real.exp (-(s^2)/2))) ?_).trans_eq (by simp)
  intro x
  have hx : MeasurableSet (Prod.mk x ⁻¹' T) := hT.preimage (measurable_const.prodMk measurable_id)
  change (matsLaw 2 N).map R (Prod.mk x ⁻¹' T) ≤ _
  rw [Measure.map_apply hr hx]
  exact residual_fixed v hv (g x) (hg x) j hs

end TensorEngine.BorelFeedback.VarDim
