import Mathlib.Probability.ProductMeasure
import TensorEngine.Proofs.Blocks.RectangularTranspose
import TensorEngine.Proofs.BorelFeedback.VarDim.Model
import TensorEngine.Proofs.VardimRate.BorelBox

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
open Blocks.RectangularTranspose (output)

/-- A two-class profile with class-zero width a and class-one width b. -/
def twoWidths (a b : ℕ) : PosProfile (Fin 2) :=
  ⟨![a+1,b+1], fun i => by fin_cases i <;> simp⟩

/-- The spike schedule approaches the pivot change ρ = 3/2 from above. -/
def profile6B (j : ℕ) := twoWidths (2*j+1) (3*j+3)

private def returnSpec : Spec (Fin 2) where
  M := 1
  mat _ := 0
  tr k := decide (k = 1)
  source _ := 0
  target _ := 1
  σ _ := 1
  φ k _ x := if k = 0 then 1 else eg x 0
  ψ _ _ _ := 0
  momentClass _ := 0

def spikeMatrix (n : PosProfile (Fin 2)) (W : Draw 2 n) (i : Fin (n.1 1)) (j : Fin (n.1 0)) :=
  W (0,Fin.castLE (le_outerWidth n.1 1) i,Fin.castLE (le_outerWidth n.1 0) j)

private def crop (n : PosProfile (Fin 2)) (W : Draw 2 n) (a : WIdx returnSpec n.1) :=
  spikeMatrix n W a.2.1 a.2.2

private lemma crop_law (n : PosProfile (Fin 2)) :
    (matsLaw 2 (Width n)).map (crop n) = law returnSpec n.1 := by
  let κ (a : WIdx returnSpec n.1) : Idx 2 (Width n) :=
    (0,Fin.castLE (le_outerWidth n.1 1) a.2.1,Fin.castLE (le_outerWidth n.1 0) a.2.2)
  have hk : Function.Injective κ := by
    rintro ⟨w,i,j⟩ ⟨w',i',j'⟩ h
    obtain rfl : w = w' := Subsingleton.elim (α := Fin 1) _ _
    simp only [κ,Prod.mk.injEq,true_and] at h
    exact congrArg (Sigma.mk w) (Prod.ext (Fin.castLE_injective _ h.1) (Fin.castLE_injective _ h.2))
  exact stdG_map_comp hk

lemma spikeMatrix_law (n : PosProfile (Fin 2)) :
    (matsLaw 2 (Width n)).map (spikeMatrix n) = Limits.weightLaw (n.1 1) (n.1 0) := by
  let κ (a : Fin (n.1 1) × Fin (n.1 0)) : Idx 2 (Width n) :=
    (0,Fin.castLE (le_outerWidth n.1 1) a.1,Fin.castLE (le_outerWidth n.1 0) a.2)
  have hk : Function.Injective κ := by
    rintro ⟨i,j⟩ ⟨i',j'⟩ h
    simp only [κ,Prod.mk.injEq,true_and] at h
    exact Prod.ext (Fin.castLE_injective _ h.1) (Fin.castLE_injective _ h.2)
  let E := MeasurableEquiv.curry (Fin (n.1 1)) (Fin (n.1 0)) ℝ
  let B (W : Draw 2 n) a := W (κ a)
  have hB : Measurable B := measurable_pi_iff.2 fun _ => measurable_pi_apply _
  have hb : (matsLaw 2 (Width n)).map B = stdG _ := stdG_map_comp hk
  change (matsLaw 2 (Width n)).map (E ∘ B) = _
  rw [← Measure.map_map E.measurable hB,hb]
  unfold stdG Limits.weightLaw
  rw [← Measure.infinitePi_eq_pi]
  simpa only [Measure.infinitePi_eq_pi] using
    Measure.infinitePi_map_curry (fun (_ : Fin (n.1 1)) (_ : Fin (n.1 0)) => gaussianReal 0 1)

private lemma returnSpec_execution (n : PosProfile (Fin 2)) (W : Draw 2 n) :
    executedAverage returnSpec n.1 0 (fun x : Row 2 => x 1 ^ 4) (crop n W) =
      (∑ i, output (spikeMatrix n W) i ^ 4) / (n.1 0 : ℝ) := by
  let A := spikeMatrix n W
  let y := Ops.linear (1 / √(n.1 0 : ℝ)) A (fun _ => 1)
  have hfirst (j : Fin (n.1 1)) : execute returnSpec n.1 (crop n W) 1 0 j = y j := by
    rw [execute]
    change Fin.snoc (α := fun _ => ℕ → ℝ) _ _ (Fin.last 0) j = _
    rw [Fin.snoc_last]
    change eg (Ops.linear (1 / √(n.1 0 : ℝ)) A (fun _ => 1 * 1)) j.val = _
    simp [eg,j.isLt,y]
  have hi (j : Fin (n.1 1)) :
      input returnSpec n.1 (execute returnSpec n.1 (crop n W) 1) j = y j := by
    change 1 * execute returnSpec n.1 (crop n W) 1 0 j = _
    rw [one_mul,hfirst]
  change (∑ i : Fin (n.1 0), (execute returnSpec n.1 (crop n W) 2 1 i)^4) / _ = _
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  rw [execute]
  change (Fin.snoc (α := fun _ => ℕ → ℝ) _ _ (Fin.last 1) i)^4 = _
  rw [Fin.snoc_last]
  change (eg (Ops.linearT (1 / √(n.1 0 : ℝ)) A (fun j => input returnSpec n.1
    (execute returnSpec n.1 (crop n W) 1) j)) i.val)^4 = _
  rw [show (fun j : Fin (n.1 1) => input returnSpec n.1 (execute returnSpec n.1 (crop n W) 1) j)
      = y from funext hi]
  simp only [eg,dite_eq_left i.isLt]
  rfl

lemma spike_width : Tendsto (fun j => (profile6B j).1 0) atTop atTop :=
  tendsto_atTop_mono (fun j => by
    change j ≤ 2*j+1+1
    omega) tendsto_id

lemma spike_ratio (j : ℕ) : ((profile6B j).1 1 : ℝ) / (profile6B j).1 0 =
    3/2 + 1 / ((profile6B j).1 0 : ℝ) := by
  change ((3*j+3+1 : ℕ) : ℝ) / ((2*j+1+1 : ℕ) : ℝ) =
    3/2 + 1 / ((2*j+1+1 : ℕ) : ℝ)
  push_cast
  field_simp
  ring

/-- Apply the Borel master only to the feedback-free two-use prefix. -/
lemma spike_fourth_bound :
    ∃ B : ℝ, 0 < B ∧ Tendsto (fun j => let n := profile6B j
      matsLaw 2 (Width n) {W | B ≤ (∑ i, output (spikeMatrix n W) i ^ 4)/(n.1 0:ℝ)}) atTop (𝓝 0) := by
  let f (x : Row 2) := x 1 ^ 4
  let ρ : Fin 2 → ℝ := ![1,3/2]
  have hs : MeasProgram returnSpec 2 := by
    refine ⟨fun _ _ _ _ _ => rfl,?_⟩
    intro k hk
    interval_cases k
    · change Measurable (fun _ : Row 0 => (1:ℝ)*1)
      exact measurable_const
    · change Measurable (fun u : Row 1 => (1:ℝ)*eg u 0)
      exact measurable_const.mul (measurable_eg 1 0)
  have hg (k : ℕ) (hk : k < 2) : PolyBounded fun u => returnSpec.σ k * returnSpec.φ k 0 u := by
    interval_cases k
    · exact PolyBounded.const (1*1)
    · exact (PolyBounded.const 1).mul (polyBounded_eg 0)
  have hf : PolyBounded f := by
    refine ⟨1,4,fun u => ?_⟩
    rw [one_mul]
    unfold f
    rw [abs_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) ((by simpa only [Real.norm_eq_abs] using norm_le_pi_norm u 1 :
      |u 1| ≤ ‖u‖).trans (le_add_of_nonneg_left zero_le_one)) _
  have hρ (i) : 0 < ρ i := by fin_cases i <;> norm_num [ρ]
  have hn (i : Fin 2) : Tendsto (fun j => ((profile6B j).1 i : ℝ) / (profile6B j).1 0) atTop (𝓝 (ρ i)) := by
    fin_cases i
    · exact tendsto_const_nhds.congr (fun j => (div_self (Nat.cast_pos.2 ((profile6B j).2 0)).ne').symm)
    · change Tendsto (fun j => ((profile6B j).1 1 : ℝ) / (profile6B j).1 0) atTop (𝓝 (3/2))
      simp_rw [spike_ratio]
      simpa only [add_zero,Function.comp_apply] using
        ((tendsto_const_div_atTop_nhds_zero_nat (1:ℝ)).comp spike_width).const_add (3/2)
  let a := returnSpec.realLimit ρ 0 f
  have hh := (vardim_borel_ratio_tendsto.{0} returnSpec hs hg 0 ((measurable_pi_apply 1).pow_const 4) hf
    hρ (fun j => (profile6B j).1) hn).1 (tendsto_natCast_atTop_atTop.comp spike_width) 1 one_pos
  refine ⟨1+|a|,by positivity,tendsto_of_tendsto_of_tendsto_of_le_of_le'
    tendsto_const_nhds hh (Eventually.of_forall fun _ => bot_le) ?_⟩
  refine Eventually.of_forall fun j => ?_
  let n := profile6B j
  have hm : Measurable (crop n) := measurable_pi_iff.2 fun _ => measurable_pi_apply _
  change matsLaw 2 (Width n) _ ≤ law returnSpec n.1 _
  rw [← crop_law n]
  refine (measure_mono ?_).trans (Measure.le_map_apply hm.aemeasurable _)
  intro W hW
  change 1+|a| ≤ (∑ i, output (spikeMatrix n W) i ^ 4)/(n.1 0:ℝ) at hW
  change 1 ≤ |executedAverage returnSpec n.1 0 (fun x : Row 2 => x 1 ^ 4) (crop n W) - a|
  rw [returnSpec_execution]
  exact le_abs.mpr (Or.inl (by linarith [le_abs_self a]))

private def score {d m : ℕ} (B : ℝ) (W : Fin d → Row m) : ℝ :=
  (2*(Blocks.RectangularTranspose.avg W - (d:ℝ)/m)^2 + 2*(1/(m:ℝ))^2)*√((m:ℝ)*B)

private lemma score_tail {B : ℝ} (hB : 0 < B) (n : PosProfile (Fin 2)) :
    matsLaw 2 (Width n) {W | 1 ≤ score B (spikeMatrix n W)} ≤
      ENNReal.ofReal ((2*((n.1 1 : ℝ)/n.1 0) + 1/(n.1 0:ℝ)) * (2*√B) / √(n.1 0:ℝ)) := by
  let d := n.1 1
  let m := n.1 0
  let μ := Limits.weightLaw d m
  have hd : 0 < (d:ℝ) := Nat.cast_pos.2 (n.2 _)
  have hm : 0 < (m:ℝ) := Nat.cast_pos.2 (n.2 _)
  have hs : Measurable (spikeMatrix n) :=
    measurable_pi_iff.2 fun _ => measurable_pi_iff.2 fun _ => measurable_pi_apply _
  refine (Measure.le_map_apply hs.aemeasurable {W | 1 ≤ score B W}).trans ?_
  rw [spikeMatrix_law]
  have he : (∫ W, (Blocks.RectangularTranspose.avg W - (d:ℝ)/m)^2 ∂Limits.weightLaw d m)
      = 2*(d:ℝ)/(m:ℝ)^2 := Blocks.RectangularTranspose.mse (n.2 1) (n.2 0)
  have hi : Integrable (fun W => (Blocks.RectangularTranspose.avg W - (d:ℝ)/m)^2) μ :=
    Integrable.of_integral_ne_zero (he.symm ▸ (by positivity : 2*(d:ℝ)/(m:ℝ)^2 ≠ 0))
  have hi' : Integrable (score B) μ :=
    ((hi.const_mul 2).add (integrable_const (2*(1/(m:ℝ))^2))).mul_const _
  refine (Programs.Univ.meas_ge_le_ofReal_integral hi' (fun W => by
    unfold score
    positivity)
    one_pos).trans_eq ?_
  congr 1
  change (∫ W, score B W ∂Limits.weightLaw d m) / 1 =
    (2*((d:ℝ)/m)+1/(m:ℝ))*(2*√B)/√(m:ℝ)
  unfold score
  rw [integral_mul_const,integral_add (hi.const_mul 2) (integrable_const _),
    integral_const_mul,integral_const,probReal_univ,one_smul,he,Real.sqrt_mul hm.le]
  field_simp [Real.sqrt_ne_zero'.2 hm]
  simp only [Real.sq_sqrt hm.le]

private lemma score_vanishes {B : ℝ} (hB : 0 < B) :
    Tendsto (fun j => let n := profile6B j
      matsLaw 2 (Width n) {W | 1 ≤ score B (spikeMatrix n W)}) atTop (𝓝 0) := by
  have hinv := (tendsto_const_div_atTop_nhds_zero_nat (1:ℝ)).comp spike_width
  have hd := Real.tendsto_sqrt_atTop.comp (tendsto_natCast_atTop_atTop.comp spike_width)
  have ht := ((((hinv.const_add (3/2)).const_mul 2).add hinv).mul_const (2*√B)).div_atTop hd
  have he := ENNReal.tendsto_ofReal ht
  rw [ENNReal.ofReal_zero] at he
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds he
    (Eventually.of_forall fun _ => bot_le) (Eventually.of_forall fun j => ?_)
  have hh := score_tail hB (profile6B j)
  rw [spike_ratio] at hh
  exact hh

/-- A fourth-moment cutoff and the mean-square identity turn off every finite threshold. -/
lemma spike_all_off :
    Tendsto (fun j => let n := profile6B j
      matsLaw 2 (Width n) {W | ∃ i,
        1 < |Blocks.RectangularTranspose.avg (spikeMatrix n W) - 3/2| * output (spikeMatrix n W) i})
      atTop (𝓝 0) := by
  obtain ⟨B,hB,h⟩ := spike_fourth_bound
  have ht := h.add (score_vanishes hB)
  rw [add_zero] at ht
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht
    (Eventually.of_forall fun _ => bot_le) (Eventually.of_forall fun j => ?_)
  let n := profile6B j
  let m := n.1 0
  have hm : 0 < (m:ℝ) := Nat.cast_pos.2 (n.2 _)
  refine (measure_mono ?_).trans (measure_union_le _ _)
  rintro W ⟨i,hi⟩
  let A := spikeMatrix n W
  let z := Blocks.RectangularTranspose.avg A
  change 1 < |z-3/2| * output A i at hi
  by_cases hb : B ≤ (∑ l, output A l ^ 4)/(m:ℝ)
  · exact Or.inl hb
  right
  have hr : output A i ^ 2 ≤ √((m:ℝ)*B) := by
    rw [Real.le_sqrt (by positivity) (by positivity),← pow_mul]
    have hb' : (∑ l, output A l ^ 4) ≤ (m:ℝ)*B := by
      rw [mul_comm]
      exact ((div_lt_iff₀ hm).1 (lt_of_not_ge hb)).le
    exact (Finset.single_le_sum (f := fun l => output A l ^ 4)
      (fun _ _ => by positivity) (Finset.mem_univ i)).trans hb'
  have hs : 1 ≤ |z-3/2|^2 * output A i^2 := by
    rw [← mul_pow]
    exact one_le_pow₀ hi.le
  have hz : |z-3/2|^2 ≤ 2*(z-(n.1 1:ℝ)/m)^2 + 2*(1/(m:ℝ))^2 := by
    have he : (n.1 1:ℝ)/m = 3/2 + 1/(m:ℝ) := spike_ratio j
    rw [sq_abs,he]
    nlinarith [sq_nonneg (z-3/2-2*(1/(m:ℝ)))]
  exact hs.trans (mul_le_mul hz hr (sq_nonneg _) (by positivity))

end TensorEngine.BorelFeedback.VarDim
