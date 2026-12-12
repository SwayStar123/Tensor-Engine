import Mathlib.Basic.Real.Sign
import Mathlib.Topology.MetricSpace.Thickening
import TensorEngine.Proofs.TrainingNoAtom.Measure
import TensorEngine.Proofs.BorelFeedback.GaussianColumn

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs

variable {n : ℕ}

/-- A finite family of arbitrarily small translations cannot move every point out of a positive set. -/
private lemma simultaneous_translate {ι : Type} [Fintype ι] [Nonempty ι]
    {B : Set (Row n)} (hm : MeasurableSet B) (hp : 0 < volume B)
    (v : ℕ → ι → Row n) (hv : ∀ i, Tendsto (fun k => v k i) atTop (𝓝 0)) :
    ∀ᶠ k in atTop, ∃ x ∈ B, ∀ i, x + v k i ∈ B := by
  obtain ⟨K,hKB,hK,hpK⟩ := hm.exists_lt_isCompact hp
  have hc : (Fintype.card ι : ℝ≥0∞) ≠ 0 := by positivity
  obtain ⟨U,hKU,hU,_,hs⟩ := hK.measurableSet.exists_isOpen_sdiff_lt (μ := volume) hK.measure_lt_top.ne
    (ENNReal.div_pos hpK.ne' (ENNReal.natCast_ne_top (Fintype.card ι))).ne'
  obtain ⟨δ,hδ,hsub⟩ := hK.exists_thickening_subset_open hU hKU
  have hall : ∀ᶠ k in atTop, ∀ i, dist (v k i) 0 < δ :=
    eventually_all.2 fun i => (hv i).eventually (Metric.ball_mem_nhds _ hδ)
  filter_upwards [hall] with k hk
  by_contra! h
  have hcov : K ⊆ ⋃ i, (fun x => x + v k i) ⁻¹' (U \ K) := by
    intro x hx
    obtain ⟨i,hi⟩ := h x (hKB hx)
    refine Set.mem_iUnion.2 ⟨i,hsub (Metric.mem_thickening_iff.2 ⟨x,hx,?_⟩),fun h => hi (hKB h)⟩
    simpa [dist_eq_norm] using hk i
  have hle := (measure_mono (μ := volume) hcov).trans (measure_iUnion_fintype_le _ _)
  simp only [measure_preimage_add_right,Finset.sum_const,Finset.card_univ,nsmul_eq_mul] at hle
  exact (not_le_of_gt hs) ((ENNReal.div_le_iff hc (ENNReal.natCast_ne_top _)).2
    (by simpa only [mul_comm] using hle))

private def quarter : Fin 4 → ℝ := ![0,Real.pi,Real.pi/2,-(Real.pi/2)]

private lemma quarter_hit (z : ℝ) : ∃ i, 1/2 < Real.sin (z + quarter i) := by
  by_contra! h
  have h₀ : Real.sin z ≤ 1/2 := by simpa [quarter] using h 0
  have h₁ : -Real.sin z ≤ 1/2 := by simpa [quarter,Real.sin_add] using h 1
  have h₂ : Real.cos z ≤ 1/2 := by simpa [quarter,Real.sin_add] using h 2
  have h₃ : -Real.cos z ≤ 1/2 := by simpa [quarter,Real.sin_add] using h 3
  nlinarith [Real.sin_sq_add_cos_sq z]

/-- Every orthant is hit by arbitrarily high integer frequencies for almost every Gaussian sample. -/
lemma sine_hits (n N : ℕ) :
    ∀ᵐ u ∂stdPi n, ∃ k : ℕ, N < k ∧ ∀ i, 1/2 < Real.sin (u i * k) := by
  let B : Set (Row n) := {u | ¬ ∃ k : ℕ, N < k ∧ ∀ i, 1/2 < Real.sin (u i * k)}
  have hm : MeasurableSet B := by
    change MeasurableSet {u : Row n | ∃ k : ℕ, N < k ∧ ∀ i, 1/2 < Real.sin (u i * k)}ᶜ
    simp only [Set.ofPred_exists,Set.ofPred_and,Set.ofPred_forall]
    exact (MeasurableSet.iUnion fun k => (MeasurableSet.const _).inter
      (MeasurableSet.iInter fun i => measurableSet_lt measurable_const
        (Real.continuous_sin.measurable.comp ((measurable_pi_apply i).mul_const _)))).compl
  apply ae_iff.2
  apply (TrainNoAtom.stdPi_ac n).1
  change volume B = 0
  by_contra h
  let v (k : ℕ) (s : Fin n → Fin 4) : Row n := fun i => quarter (s i) / k
  have hv (s) : Tendsto (fun k => v k s) atTop (𝓝 0) :=
    tendsto_pi_nhds.2 fun i => tendsto_const_div_atTop_nhds_zero_nat _
  obtain ⟨k,hk,x,_,hx⟩ := ((eventually_gt_atTop N).and
    (simultaneous_translate hm (pos_of_ne_zero h) v hv)).exists
  choose s hs using fun i => quarter_hit (x i * k)
  have hk' : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Nat.zero_lt_of_lt hk).ne'
  apply hx s
  refine ⟨k,hk,fun i => ?_⟩
  rw [Pi.add_apply,add_mul,show v k s i * (k:ℝ) = quarter (s i) from div_mul_cancel₀ _ hk']
  exact hs i

private def flip (s : Fin n → Bool) (x : Row n) : Row n :=
  fun i => if s i then x i else -x i

private lemma flip_law (s : Fin n → Bool) : (stdPi n).map (flip s) = stdPi n := by
  let f (i : Fin n) (x : ℝ) := if s i then x else -x
  have hm (i) : Measurable (f i) := by
    unfold f
    split <;> fun_prop
  have he (i) : (gaussianReal 0 1).map (f i) = gaussianReal 0 1 := by
    by_cases h : s i = true
    · simp [f,h]
    · simp [f,h,gaussianReal_map_neg]
  have : ∀ i, SigmaFinite ((gaussianReal 0 1).map (f i)) := by
    intro i
    rw [he]
    infer_instance
  have hl := Measure.pi_map_pi (μ := fun _ => gaussianReal 0 1) (f := f) (fun i => (hm i).aemeasurable)
  simp only [he] at hl
  exact hl

private lemma sample_injective_ae (hn : 0 < n) :
    ∀ᵐ u ∂stdPi n, Function.Injective u := by
  rw [← gaussianColumn_law (M := 1) 0 hn]
  have hm : MeasurableSet {u : Row n | Function.Injective u} := by
    rw [show {u : Row n | Function.Injective u} =
        ⋂ i : Fin n, ⋂ j : Fin n, {u | u i ≠ u j ∨ i = j} by
          ext u
          simp [Function.Injective,imp_iff_not_or]]
    exact MeasurableSet.iInter fun i => MeasurableSet.iInter fun j =>
      (measurableSet_eq_fun (measurable_pi_apply i) (measurable_pi_apply j)).compl.union (MeasurableSet.const _)
  exact (ae_map_iff (measurable_gaussianColumn _).aemeasurable hm).2 (gaussianColumn_injective_ae _)

/-- Encode the signed input instead of the pair; sine is odd. -/
lemma signed_sine_sample (hn : 0 < n) : ∀ᵐ z ∂(stdPi n).prod (stdPi n),
    let y := fun i => z.1 i * Real.sign (z.2 i)
    Function.Injective y ∧ ∃ k : ℕ, n < k ∧ ∀ i, 1/2 < Real.sin (y i * k) := by
  let good (y : Row n) := Function.Injective y ∧ ∃ k : ℕ, n < k ∧ ∀ i, 1/2 < Real.sin (y i * k)
  have hall : ∀ᵐ x ∂stdPi n, ∀ s : Fin n → Bool, good (flip s x) := by
    apply ae_all_iff.2
    intro s
    have hm : Measurable (flip s) := by
      refine measurable_pi_iff.2 fun i => ?_
      unfold flip
      split_ifs <;> fun_prop
    apply ae_of_ae_map hm.aemeasurable (p := good)
    rw [flip_law]
    exact (sample_injective_ae hn).and (sine_hits n n)
  have hnz : ∀ᵐ x ∂stdPi n, ∀ i, x i ≠ 0 := by
    apply ae_all_iff.2
    intro i
    have hi : Measurable (fun x : Row n => x i) := measurable_pi_apply _
    apply ae_of_ae_map hi.aemeasurable (p := fun u : ℝ => u ≠ 0)
    rw [← stdG_fin,map_coord]
    haveI : NullSingletonClass (gaussianReal 0 1) := nullSingletonClass_gaussianReal one_ne_zero
    simp [ae_iff]
  filter_upwards [Measure.quasiMeasurePreserving_fst.ae hall,
    Measure.quasiMeasurePreserving_snd.ae hnz] with z h h'
  let s := fun i => decide (0 < z.2 i)
  have he : (fun i => z.1 i * Real.sign (z.2 i)) = flip s z.1 := by
    funext i
    rcases (show z.2 i ≠ 0 from h' i).lt_or_gt with hi | hi
    · simp [flip,s,not_lt_of_ge hi.le,Real.sign_of_neg hi]
    · simp [flip,s,hi,Real.sign_of_pos hi]
  change good (fun i => z.1 i * Real.sign (z.2 i))
  rw [he]
  exact h s

end TensorEngine.BorelFeedback.VarDim
