import TensorEngine.Proofs.VardimRate.BorelTails.Schedule
import TensorEngine.Proofs.VardimRate.BorelTails.SingleRow
import TensorEngine.Proofs.VardimRate.Shared

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Forward VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- A box shell has polynomially many profiles, so its stretched and log-stretched costs are summable. -/
lemma box_cost_sum (R : ℝ) (H : TailScale) (hH : H.Valid) (a : ℝ) (ha : 0 < a) :
    Summable fun n : box (C := C) R => Real.exp (-(a * H.eval (minDim n.val))) := by
  sorry

/-- Convert a finite probability sum over a box into eventual uniform tracking on its minimum-width filter. -/
lemma box_bc (R : ℝ) (z : (C → ℕ) → ℝ) {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    (X : (C → ℕ) → Ω → ℝ) (hX : ∀ n ∈ box R, Measurable (X n))
    (hs : ∀ ε > (0 : ℝ), (∑' n : box (C := C) R, μ {ω | ε ≤ |X n.val ω - z n.val|}) ≠ ∞) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => X n ω - z n)
      (profileAtTop C ⊓ 𝓟 (box R)) (𝓝 0) := by
  sorry

/-- Once-per-profile BC on the box, without any independence assumptions. -/
theorem vardim_borel_distinct_profiles_box (P : Observable C) (R : ℝ)
    (H : TailScale) (hH : H.Valid) (z : (C → ℕ) → ℝ)
    (hU : ∀ ε > (0 : ℝ), Upper P (box R) z H.eval ε)
    {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    (X : (C → ℕ) → Ω → ℝ)
    (hX : ∀ n ∈ box R, Measurable (X n))
    (hlaw : ∀ n ∈ box R, μ.map (X n) = (law P.spec n).map (average P n))
    (hm : ∀ n ∈ box R, Measurable (average P n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => X n ω - z n)
      (profileAtTop C ⊓ 𝓟 (box R)) (𝓝 0) := by
  have hs : ∀ ε > (0 : ℝ), (∑' n : box (C := C) R, μ {ω | ε ≤ |X n.val ω - z n.val|}) ≠ ∞ := by
    intro ε hε
    obtain ⟨K, hK, a, ha, ht⟩ := hU ε hε
    have hle (n : box (C := C) R) :
        μ {ω | ε ≤ |X n.val ω - z n.val|} ≤
          ENNReal.ofReal (K * Real.exp (-(a * H.eval (minDim n.val)))) := by
      have hB : MeasurableSet {y : ℝ | ε ≤ |y - z n.val|} :=
        measurableSet_le measurable_const ((measurable_id.sub_const _).abs)
      calc
        μ {ω | ε ≤ |X n.val ω - z n.val|} =
            μ.map (X n.val) {y | ε ≤ |y - z n.val|} :=
          (Measure.map_apply (hX n.val n.property) hB).symm
        _ = (law P.spec n.val).map (average P n.val) {y | ε ≤ |y - z n.val|} :=
          congrArg (fun ν : Measure ℝ => ν {y | ε ≤ |y - z n.val|}) (hlaw n.val n.property)
        _ = tail P n.val (z n.val) ε := Measure.map_apply (hm n.val n.property) hB
        _ ≤ _ := ht n.val n.property
    exact ne_top_of_le_ne_top ((box_cost_sum (C := C) R H hH a ha).mul_left K).tsum_ofReal_ne_top
      (ENNReal.tsum_le_tsum hle)
  exact box_bc R z μ X hX hs

/-- A positive ratio schedule eventually stays in a box and escapes every finite minimum width. -/
lemma ratio_eventually_box {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : RatioSchedule n w r) :
    ∃ R ≥ (1 : ℝ), Tendsto n atTop (profileAtTop C ⊓ 𝓟 (box R)) := by
  sorry

/-- No occurrence summability condition is needed when each repeated profile reuses its one draw. -/
theorem vardim_borel_distinct_ratio_as (P : Observable C)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : RatioSchedule n w r)
    (H : TailScale) (hH : H.Valid) (z : (C → ℕ) → ℝ)
    (hU : ∀ R ≥ (1 : ℝ), ∀ ε > (0 : ℝ), Upper P (box R) z H.eval ε)
    (hz : Tendsto (fun m => z (n m)) atTop (𝓝 (center P r)))
    {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) (X : (C → ℕ) → Ω → ℝ)
    (hm : ∀ n, Measurable (average P n)) (hX : ∀ n, Measurable (X n))
    (hlaw : ∀ n, μ.map (X n) = (law P.spec n).map (average P n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => X (n m) ω) atTop (𝓝 (center P r)) := by
  obtain ⟨R, hR, hnR⟩ := ratio_eventually_box hn
  filter_upwards [vardim_borel_distinct_profiles_box P R H hH z (hU R hR) μ X
    (fun s _ => hX s) (fun s _ => hlaw s) (fun s _ => hm s)] with ω hω
  have ht := (hω.comp hnR).add hz
  simpa only [zero_add, Function.comp_apply, sub_add_cancel] using ht

/-- A nonconstant Gaussian mean admits the once-per-profile coupling and all its box-rate hypotheses. -/
lemma distinct_gaussian_instance :
    let P : Observable Unit := oneRow () id
    let Ω := (Unit → ℕ) → ℝ
    let z := fun n => center P (minimumRatios n)
    ∃ μ : Measure Ω,
      (∀ n, Measurable (average P n)) ∧
      (∀ n, Measurable fun ω : Ω => ω n) ∧
      (∀ n, μ.map (fun ω => ω n) = (law P.spec n).map (average P n)) ∧
      (TailScale.power 1).Valid ∧
      ∀ R ≥ (1 : ℝ), ∀ ε > (0 : ℝ), Upper P (box R) z (TailScale.power 1).eval ε := by
  sorry

#print axioms vardim_borel_distinct_ratio_as
#print axioms vardim_borel_distinct_profiles_box

end TensorEngine.VardimReal.BorelTails
