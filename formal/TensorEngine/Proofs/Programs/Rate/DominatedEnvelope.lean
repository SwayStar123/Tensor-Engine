import Mathlib.MeasureTheory.Integral.DominatedConvergence
import Mathlib.MeasureTheory.Order.Group.Lattice

open MeasureTheory Filter Topology

namespace TensorEngine.Rate

/-- An integrable bound and rowwise continuity give shrinking L¹ envelopes for the parametric LLN. -/
theorem exists_integrable_envelope {X Θ : Type*} [MeasurableSpace X] {μ : Measure X}
    [SeminormedAddCommGroup Θ] [SecondCountableTopology Θ] {F : Θ → X → ℝ} {H : X → ℝ}
    (hm : ∀ t, Measurable (F t)) (hH : Measurable H) (hi : Integrable H μ)
    (hb : ∀ t x, |F t x| ≤ H x) (hc : ∀ᵐ x ∂μ, Continuous (fun t => F t x)) (t₀ : Θ) :
    ∃ D : ℕ → X → ℝ, (∀ j, Measurable (D j)) ∧ (∀ j, Integrable (D j) μ) ∧
      (∀ (j : ℕ) t x, ‖t - t₀‖ ≤ 1 / ((j : ℝ) + 1) → |F t x - F t₀ x| ≤ D j x) ∧
      Tendsto (fun j => ∫ x, D j x ∂μ) atTop (𝓝 0) := by
  classical
  obtain ⟨S, hsub, hS, hnull⟩ := exists_measurable_superset_of_null (ae_iff.mp hc)
  let B (j : ℕ) := {t : Θ // ‖t - t₀‖ ≤ 1 / ((j : ℝ) + 1)}
  have center (j : ℕ) : ‖t₀ - t₀‖ ≤ 1 / ((j : ℝ) + 1) := by
    rw [sub_self, norm_zero]
    positivity
  let inst (j : ℕ) : Nonempty (B j) := ⟨⟨t₀, center j⟩⟩
  let a (j : ℕ) := TopologicalSpace.denseSeq (B j)
  let diff (t : Θ) (x : X) := |F t x - F t₀ x|
  have bound (t x) : diff t x ≤ 2 * H x := by
    rw [two_mul]
    exact (abs_sub _ _).trans (add_le_add (hb t x) (hb t₀ x))
  -- Off the null set the supremum over a dense sequence controls the whole ball.
  let D (j : ℕ) (x : X) := if x ∈ S then 2 * H x else ⨆ i, diff (a j i).val x
  have hDm (j) : Measurable (D j) := (hH.const_mul 2).ite hS
    (Measurable.iSup fun i => ((hm (a j i).val).sub (hm t₀)).abs)
  have hdom (j : ℕ) (t x) (ht : ‖t - t₀‖ ≤ 1 / ((j : ℝ) + 1)) : diff t x ≤ D j x := by
    dsimp only [D]
    split_ifs with hx
    · exact bound t x
    have hcont : Continuous fun t => F t x := by_contra fun h => hx (hsub h)
    have hdiff : Continuous fun t : B j => diff t.val x :=
      ((hcont.sub continuous_const).abs).comp continuous_subtype_val
    exact (TopologicalSpace.denseRange_denseSeq (B j)).induction_on
      (p := fun b => diff b.val x ≤ ⨆ i, diff (a j i).val x) ⟨t, ht⟩
      (isClosed_le hdiff continuous_const) (fun i =>
        le_ciSup ⟨2 * H x, Set.forall_mem_range.mpr fun k => bound (a j k).val x⟩ i)
  have hpos (j x) : 0 ≤ D j x := (abs_nonneg _).trans (hdom j t₀ x (center j))
  have hDb (j) : ∀ᵐ x ∂μ, ‖D j x‖ ≤ 2 * H x := by
    filter_upwards [measure_eq_zero_iff_ae_notMem.mp hnull] with x hx
    rw [Real.norm_eq_abs, abs_of_nonneg (hpos j x)]
    simp only [D, ite_eq_right hx]
    exact ciSup_le fun i => bound (a j i).val x
  refine ⟨D, hDm, fun j => (hi.const_mul 2).mono' (hDm j).aestronglyMeasurable (hDb j), hdom, ?_⟩
  have hlim : ∀ᵐ x ∂μ, Tendsto (fun j => D j x) atTop (𝓝 0) := by
    filter_upwards [hc, measure_eq_zero_iff_ae_notMem.mp hnull] with x hx hxs
    refine tendsto_order.2 ⟨fun _ h => Eventually.of_forall fun j => h.trans_le (hpos j x), fun ε hε => ?_⟩
    obtain ⟨δ, hδ, h⟩ := Metric.continuousAt_iff.mp (hx.continuousAt (x := t₀)) _ (half_pos hε)
    filter_upwards [tendsto_one_div_add_atTop_nhds_zero_nat.eventually_lt_const hδ] with j hj
    simp only [D, ite_eq_right hxs]
    refine lt_of_le_of_lt (ciSup_le fun i => ?_) (half_lt_self hε)
    simpa only [Real.dist_eq, diff] using (h (show dist (a j i).val t₀ < δ by
      rw [dist_eq_norm]
      exact (a j i).property.trans_lt hj)).le
  simpa using tendsto_integral_of_dominated_convergence _ (fun j => (hDm j).aestronglyMeasurable)
    (hi.const_mul 2) hDb hlim

end TensorEngine.Rate
