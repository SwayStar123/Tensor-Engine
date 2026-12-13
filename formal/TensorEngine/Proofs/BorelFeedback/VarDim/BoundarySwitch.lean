import Mathlib.MeasureTheory.Measure.Portmanteau
import TensorEngine.Proofs.BorelFeedback.VarDim.SpikeMoments
import TensorEngine.Proofs.CLT.Iid

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

/-- The boundary schedule approaches the endpoint (2,1) from within the box. -/
def profile6A (j : ℕ) := twoWidths (2*j+2) (j+1)

private lemma lower_quantile {s : NNReal} (hs : s ≠ 0) :
    ∃ b : ℝ, b < 0 ∧ (1/3 : ℝ≥0∞) < gaussianReal 0 s (Set.Iio b) := by
  let μ := gaussianReal 0 s
  have : NullSingletonClass μ := nullSingletonClass_gaussianReal hs
  have hsym : μ (Set.Ioi 0) = μ (Set.Iio 0) := by
    have hh : μ.map (fun x => -x) = μ := by simp [μ,gaussianReal_map_neg]
    have h := congrArg (fun ν : Measure ℝ => ν (Set.Iio 0)) hh
    rw [Measure.map_apply (by fun_prop) measurableSet_Iio] at h
    simpa [Set.preimage,Set.Iio,Set.Ioi] using h
  have hlt : (1/3 : ℝ≥0∞) < μ (Set.Iio 0) := by
    by_contra! h
    have hn := measure_union_le (μ := μ) (Set.Iio (0:ℝ)) (Set.Ioi 0)
    rw [hsym,show Set.Iio (0:ℝ) ∪ Set.Ioi 0 = ({0}:Set ℝ)ᶜ by
      ext x
      change x < 0 ∨ 0 < x ↔ x ≠ 0
      exact ne_iff_lt_or_gt.symm,prob_compl_eq_one_sub (measurableSet_singleton _),
      measure_singleton,tsub_zero] at hn
    have hbad := hn.trans (add_le_add h h)
    have h' := ENNReal.toReal_mono (by norm_num) hbad
    rw [ENNReal.toReal_add (by norm_num) (by norm_num)] at h'
    norm_num at h'
  obtain ⟨K,hK,hc,hp⟩ := measurableSet_Iio.exists_lt_isCompact hlt
  have hne : K.Nonempty := by
    by_contra hn
    rw [Set.not_nonempty_iff_eq_empty.1 hn,measure_empty] at hp
    exact (not_lt_of_ge bot_le) hp
  obtain ⟨x,hx,hmax⟩ := hc.exists_isMaxOn hne continuousOn_id
  have hx0 : x < 0 := hK hx
  refine ⟨x/2,by linarith,hp.trans_le (measure_mono ?_)⟩
  intro z hz
  exact lt_of_le_of_lt (show z ≤ x from hmax hz) (by linarith)

private lemma chi_lower :
    ∀ᶠ n : ℕ in atTop, (1/3 : ℝ≥0∞) ≤
      stdPi n {y | (∑ i, y i ^ 2) < (n:ℝ) - 1/2} := by
  let ν := gaussianReal 0 1
  let f (z : ℝ) := z ^ 2
  have h := CLT.iid_clt ν (ψ := f) (by
    unfold f
    fun_prop) (Limits.memLp_sq_gaussianReal 1)
  have hv : variance f ν = 2 := by simp [f,ν,Limits.variance_sq_gaussianReal]
  have hμ : ∫ z, f z ∂ν = 1 := integral_sq_std
  obtain ⟨b,hb,hp⟩ := lower_quantile (s := (variance f ν).toNNReal) (by
    rw [hv]
    norm_num)
  have ht := ProbabilityMeasure.le_liminf_measure_open_of_tendsto h.tendsto (isOpen_Iio (a := b))
  change ((gaussianReal 0 (variance f ν).toNNReal).map id) (Set.Iio b) ≤
    liminf (fun n => ((stdPi n).map (CLT.fluctuation ν f n)) (Set.Iio b)) atTop at ht
  rw [Measure.map_id] at ht
  have hn := (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop).const_mul_atTop (neg_pos.2 hb)
  filter_upwards [eventually_lt_of_lt_liminf (hp.trans_le ht),hn.eventually_gt_atTop (1/2),
    eventually_gt_atTop 0] with n hh hlarge hn'
  rw [Measure.map_apply_of_aemeasurable (show AEMeasurable (CLT.fluctuation ν f n)
      (stdPi n) from h.forall_aemeasurable n) measurableSet_Iio] at hh
  refine hh.le.trans (measure_mono ?_)
  intro y hy
  change CLT.fluctuation ν f n y < b at hy
  rw [CLT.fluctuation,hμ,mul_one,inv_mul_lt_iff₀ (by positivity : 0 < √(n:ℝ))] at hy
  change (∑ i, f (y i)) < (n:ℝ) - 1/2
  change 1/2 < -b * √(n:ℝ) at hlarge
  linarith

def boundaryMatrix (n : PosProfile (Fin 2)) (w : Fin 3) (W : Draw 3 n)
    (i : Fin (n.1 1)) (j : Fin (n.1 0)) := W (w,Fin.castLE (le_outerWidth n.1 1) i,
      Fin.castLE (le_outerWidth n.1 0) j)

def boundaryMean (n : PosProfile (Fin 2)) (W : Draw 3 n) :=
  Blocks.RectangularTranspose.avg (boundaryMatrix n 0 W)

/-- The half-unit lattice correction is negligible compared with the chi-square fluctuation. -/
lemma boundary_switch :
    ∀ᶠ j in atTop, let n := profile6A j
      (1/3 : ℝ≥0∞) ≤ matsLaw 3 (Width n) {W | boundaryMean n W < 1/2} := by
  have htop : Tendsto (fun j => (profile6A j).1 1) atTop atTop :=
    tendsto_atTop_mono (fun j => by
      change j ≤ j+1+1
      omega) tendsto_id
  filter_upwards [htop.eventually chi_lower] with j hj
  let n := profile6A j
  let m := n.1 0
  let d := n.1 1
  have hm : 0 < (m:ℝ) := Nat.cast_pos.2 (n.2 _)
  have hd : 0 < (d:ℝ) := Nat.cast_pos.2 (n.2 _)
  let crop (W : Draw 3 n) (i : Idx 2 (Width n)) := W (Fin.castLE (by decide : 2 ≤ 3) i.1,i.2)
  have hcrop : (matsLaw 3 (Width n)).map crop = matsLaw 2 (Width n) := by
    apply stdG_map_comp (g := fun i : Idx 2 (Width n) => (Fin.castLE (by decide : 2 ≤ 3) i.1,i.2))
    rintro ⟨w,a⟩ ⟨w',b⟩ h
    simp only [Prod.mk.injEq] at h
    exact Prod.ext (Fin.castLE_injective _ h.1) h.2
  let A : Draw 3 n → Fin d → Row m := boundaryMatrix n 0
  have hA : (matsLaw 3 (Width n)).map A = Limits.weightLaw d m := by
    have hC : Measurable crop := measurable_pi_iff.2 fun _ => measurable_pi_apply _
    have hs : Measurable (spikeMatrix n) :=
      measurable_pi_iff.2 fun _ => measurable_pi_iff.2 fun _ => measurable_pi_apply _
    change (matsLaw 3 (Width n)).map (spikeMatrix n ∘ crop) = _
    rw [← Measure.map_map hs hC,hcrop,spikeMatrix_law]
  let Y (W : Draw 3 n) := Ops.linear (1/√(m:ℝ)) (A W) (fun _ => 1)
  have hmA : Measurable A := measurable_pi_iff.2 fun _ => measurable_pi_iff.2 fun _ => measurable_pi_apply _
  have hmY : Measurable (fun B : Fin d → Row m => Ops.linear (1/√(m:ℝ)) B (fun _ => 1)) := by
    refine measurable_pi_iff.2 fun i => ?_
    simp only [Ops.linear_apply]
    fun_prop
  have hY : (matsLaw 3 (Width n)).map Y = stdPi d := by
    change (matsLaw 3 (Width n)).map ((fun B => Ops.linear (1/√(m:ℝ)) B (fun _ => 1)) ∘ A) = _
    rw [← Measure.map_map hmY hmA,hA,Limits.map_linear_gaussian]
    have he : (1/√(m:ℝ))^2 * (∑ _ : Fin m, (1:ℝ)^2) = 1 := by
      simp [Real.sq_sqrt hm.le,hm.ne']
    rw [he,Real.toNNReal_one]
    rfl
  change (1/3 : ℝ≥0∞) ≤ stdPi d {y | (∑ i, y i ^ 2) < (d:ℝ)-1/2} at hj
  have hset : MeasurableSet {y : Row d | (∑ i, y i ^ 2) < (d:ℝ)-1/2} :=
    measurableSet_lt (Finset.measurable_sum _ fun i _ => (measurable_pi_apply i).pow_const 2) measurable_const
  rw [← hY,Measure.map_apply (show Measurable Y from hmY.comp hmA) hset] at hj
  refine hj.trans (measure_mono ?_)
  intro W hW
  change (∑ i, (Y W i)^2) < (d:ℝ)-1/2 at hW
  change Blocks.RectangularTranspose.avg (A W) < 1/2
  rw [Blocks.RectangularTranspose.avg_eq (n.2 1),Ops.meanSquare_eq]
  change (d:ℝ)/m * ((∑ i, (Y W i)^2) / d) < 1/2
  have hr : (m:ℝ) = 2*(d:ℝ)-1 := by
    change ((2*j+2+1 : ℕ):ℝ) = 2*((j+1+1 : ℕ):ℝ)-1
    push_cast
    ring
  rw [show (d:ℝ)/m * ((∑ i, (Y W i)^2) / d) = (∑ i, (Y W i)^2) / m by field_simp,div_lt_iff₀ hm]
  linarith

end TensorEngine.BorelFeedback.VarDim
