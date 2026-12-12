import TensorEngine.Proofs.BorelFeedback.VarDim.BoundedModesCore
import TensorEngine.Proofs.BorelFeedback.VarDim.ModeObservations
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassPermutations
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic

open Set Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (v : Convention) (c : C) (f : Row K × Row L → ℝ)

/-- Bounded mode upgrades only use marginal tail convergence and the active-row permutation identities. -/
lemma bounded_marginal_modes_of_tails {ι : Type*} (B : Filter ι) (n : ι → PosProfile C) (p : ι → Scales)
    (hp : P.jointBorel K) (hm : Measurable (P.classTest c f)) (hb : TestBounded f)
    (ht : ∀ ε > (0 : ℝ), Tendsto (fun j => matsLaw M (Width (n j))
      {W | ε ≤ |P.average v (n j) c f W - P.realLimit (p j) c f|}) B (𝓝 0)) :
    MarginalModes P v c f B n p := by
  obtain ⟨M₀,hM₀⟩ := hb
  let X (j : ι) (W : Draw M (n j)) := P.average v (n j) c f W - P.realLimit (p j) c f
  let μ (j : ι) := matsLaw M (Width (n j))
  have hM : 0 ≤ M₀ := (abs_nonneg (f (0,0))).trans (hM₀ (0,0))
  have hX (j : ι) : Measurable (X j) := (measurable_active_average hp hm (n j)).sub measurable_const
  have hXB (j : ι) (W : Draw M (n j)) : |X j W| ≤ 2*M₀ := by
    have hC := bounded_class_center (p := p j) hp hm hM₀
    exact (abs_sub _ _).trans ((add_le_add (bounded_active_average (P := P) (c := c) (v := v)
      hM₀ (n j) W) hC).trans_eq (two_mul _).symm)
  have hμ : ∀ j : ι, IsProbabilityMeasure (μ j) := fun _ => inferInstance
  letI (j : ι) : IsProbabilityMeasure (μ j) := hμ j
  have hPow (r : ℝ) (hr : 1 ≤ r) := bounded_moments_of_tails B μ X hX
    (mul_nonneg (by norm_num) hM) hXB ht (zero_lt_one.trans_le hr)
  refine marginal_modes_of_moments B n p hp hm ?_ ?_ (fun r hr => ⟨?_,hPow r hr⟩)
  · intro j i
    let l := Fin.castLE (le_outerWidth (n j).1 c) i
    exact (integrable_const M₀).mono'
      (measurable_observed_test (v := v) hp hm (n j) l).aestronglyMeasurable
      (ae_of_all _ fun W => by
        rw [Real.norm_eq_abs]
        exact hM₀ _)
  · intro j
    exact (integrable_const M₀).mono'
      (measurable_active_average (v := v) hp hm (n j)).aestronglyMeasurable
      (ae_of_all _ fun W => by
        rw [Real.norm_eq_abs]
        exact bounded_active_average hM₀ _ W)
  · exact Eventually.of_forall fun j => (integrable_const ((2*M₀)^r)).mono'
      ((hX j).abs.pow_const r).aestronglyMeasurable (ae_of_all _ fun W => by
        rw [Real.norm_of_nonneg (Real.rpow_nonneg (abs_nonneg _) _)]
        exact Real.rpow_le_rpow (abs_nonneg _) (hXB j W) (zero_le_one.trans hr))


/-- Conditional Borel–Cantelli for a bounded error and arbitrary fields on the coupling. -/
lemma bounded_conditional_of_summable (hp : P.jointBorel K) (hm : Measurable (P.classTest c f))
    (hb : TestBounded f) (n : ℕ → PosProfile C) (p : ℕ → Scales)
    (ht : ∀ ε > (0 : ℝ), (∑' j, matsLaw M (Width (n j))
      {W | ε ≤ |P.average v (n j) c f W - P.realLimit (p j) c f|}) ≠ ⊤) :
    ConditionalAS.{u} P v c f n p := by
  obtain ⟨B,hB⟩ := hb
  have hB₀ : 0 ≤ B := (abs_nonneg (f (0,0))).trans (hB (0,0))
  intro Ω _ μ _ W hw A hA
  let X (j : ℕ) (w : Ω) := P.average v (n j) c f (W j w)
  let a (j : ℕ) := P.realLimit (p j) c f
  let Y (j : ℕ) (w : Ω) := (μ[X j | A j]) w - a j
  have hXm (j : ℕ) : Measurable (X j) := (measurable_active_average hp hm (n j)).comp (hw.1 j)
  have hX (j : ℕ) (w : Ω) : |X j w-a j| ≤ 2*B := by
    refine (abs_sub _ _).trans ?_
    exact (add_le_add (bounded_active_average (P := P) (v := v) (c := c) hB (n j) (W j w))
      (bounded_class_center (p := p j) hp hm hB)).trans_eq (two_mul _).symm
  have hs (ε : ℝ) (hε : 0 < ε) : (∑' j, μ {w | ε ≤ |Y j w - 0|}) ≠ ⊤ := by
    let D := ENNReal.ofReal ((2*B)/(ε/2))
    have hh (j : ℕ) : μ {w | ε ≤ |Y j w - 0|} ≤ D * matsLaw M (Width (n j))
        {W | ε/2 ≤ |P.average v (n j) c f W - a j|} := by
      have hM := Measure.le_map_apply (μ := μ) (hw.1 j).aemeasurable
        {W | ε/2 ≤ |P.average v (n j) c f W - a j|}
      rw [hw.2] at hM
      simp only [sub_zero]
      exact (bounded_condMean_bad_le (μ := μ) (c := a j) (hA j) (hXm j) (mul_nonneg (by norm_num) hB₀) (hX j) hε).trans
        (mul_le_mul_right hM D)
    refine ne_top_of_le_ne_top ?_ (ENNReal.tsum_le_tsum hh)
    rw [ENNReal.tsum_mul_left]
    exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top (ht (ε/2) (half_pos hε))
  exact ProgramsAS.ae_tendsto_of_summable (μ := fun _ => μ) hs μ
    (fun _ => id) (fun _ => measurable_id) (fun _ => Measure.map_id)

/-- Project the joint scalar/average event onto the average of one class. -/
lemma profile_average_tail {B : Set (PosProfile C)} {p : PosProfile C → Scales}
    (ht : P.Tails (Filter.principal B) v K c f p (allDraws M)) (ε : ℝ) (hε : 0 < ε) (s : ℕ) :
    ∃ A : ℝ≥0∞, A ≠ ⊤ ∧ ∀ n ∈ B, matsLaw M (Width n)
      {W | ε ≤ |P.average v n c f W - P.realLimit (p n) c f|} ≤ A / (minDim n.1 : ℝ≥0∞)^s := by
  obtain ⟨A,hA,hr⟩ := ht ε hε s
  refine ⟨A,hA,fun n hn => (measure_mono ?_).trans (Filter.eventually_principal.1 hr n hn)⟩
  exact fun W hw => ⟨Set.mem_univ _,Or.inl hw⟩

lemma profile_average_tendsto {B : Set (PosProfile C)} {p : PosProfile C → Scales}
    (ht : P.Tails (Filter.principal B) v K c f p (allDraws M)) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n => matsLaw M (Width n) {W | ε ≤ |P.average v n c f W - P.realLimit (p n) c f|})
      (comap (fun n : PosProfile C => minDim n.1) atTop ⊓ Filter.principal B) (𝓝 0) := by
  let G := comap (fun n : PosProfile C => minDim n.1) atTop ⊓ Filter.principal B
  obtain ⟨A,hA,hRate⟩ := profile_average_tail P v c f ht ε hε 1
  have hMin : Tendsto (fun n : PosProfile C => minDim n.1) G atTop :=
    tendsto_comap.mono_left inf_le_left
  have hT := ENNReal.Tendsto.const_div (ENNReal.tendsto_nat_nhds_top.comp hMin) (Or.inr hA)
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (show Tendsto (fun n : PosProfile C => A / (minDim n.1 : ℝ≥0∞)) G (𝓝 0) by
      simpa only [Function.comp_apply,ENNReal.div_top] using hT)
    (Filter.Eventually.of_forall fun _ => bot_le)
  have hB : B ∈ G := (show G ≤ Filter.principal B from inf_le_right) (Filter.mem_principal.2 Set.Subset.rfl)
  filter_upwards [hB] with n hn
  simpa only [pow_one] using hRate n hn

/-- Summability on the minimum widths controls the class-average error along a schedule. -/
lemma profile_average_complete {B : Set (PosProfile C)} {p : PosProfile C → Scales}
    (ht : P.Tails (Filter.principal B) v K c f p (allDraws M))
    (n : ℕ → PosProfile C) (hn : ∀ j, n j ∈ B) {s : ℕ}
    (hs : Summable (fun j => ((minDim (n j).1 : ℝ)⁻¹)^s)) :
    ∀ ε > (0 : ℝ), (∑' j, matsLaw M (Width (n j))
      {W | ε ≤ |P.average v (n j) c f W - P.realLimit (p (n j)) c f|}) ≠ ⊤ := by
  intro ε hε
  obtain ⟨A,hA,hRate⟩ := profile_average_tail P v c f ht ε hε s
  refine ne_top_of_le_ne_top ?_ (ENNReal.tsum_le_tsum fun j => hRate (n j) (hn j))
  simp only [div_eq_mul_inv,ENNReal.inv_pow,ENNReal.tsum_mul_left]
  apply ENNReal.mul_ne_top hA
  have he (j : ℕ) : ENNReal.ofReal (((minDim (n j).1 : ℝ)⁻¹)^s) =
      ((minDim (n j).1 : ℝ≥0∞)⁻¹)^s := by
    have hp : (0 : ℝ) < minDim (n j).1 := Nat.cast_pos.2 (minDim_pos (n j).2)
    rw [ENNReal.ofReal_pow (inv_nonneg.2 hp.le), ENNReal.ofReal_inv_of_pos hp, ENNReal.ofReal_natCast]
  simp_rw [← he]
  exact hs.tsum_ofReal_ne_top
/-- Bounded-test modes follow by exchangeability and the all-order moving-centre tails. -/
lemma bounded_box_modes {R : ℝ} (hp : P.jointBorel K) (hm : Measurable (P.classTest c f)) (ht : BoxTails P R c f (allDraws M))
    (hb : TestBounded f) : BalancedModes.{u} P .source c f R := by
  let p (n : PosProfile C) := P.balanced (minimumRatios n.1)
  constructor
  · exact bounded_marginal_modes_of_tails P .source c f _ id p hp hm hb
      (profile_average_tendsto P .source c f ht)
  · intro n hn hsum
    obtain ⟨s,hs⟩ := hsum
    exact bounded_conditional_of_summable P .source c f hp hm hb n (p ∘ n)
      (profile_average_complete P .source c f ht n hn hs)

end TensorEngine.BorelFeedback.VarDim
