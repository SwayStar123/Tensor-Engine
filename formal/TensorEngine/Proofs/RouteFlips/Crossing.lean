import TensorEngine.Proofs.RouteFlips.Bridge
/-!
# Theorem 16's crossing bound, and its top-k instance on the executed selection
A selection map locally constant off a set `K` changes along `x → x + u` only if the segment meets `K`, so a flip
forces `dist(x, K) ≤ ‖u‖` and `P(flip) ≤ P(dist(x, K) ≤ r) + P(‖u‖ > r)` (p22 Theorem 16, eq. 43). The executed
top-`k` selection (`Ops.routeSel` on `exp t`) is locally constant off the cutoff ties.
-/

namespace TensorEngine.RouteFlips

variable {X ι : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]

/-- p22 Theorem 16: a map locally constant off `K` changes along `x → x + u` only if the segment meets `K`, so
    within `‖u‖` of `x`. -/
lemma infDist_le_of_ne (S : X → ι) (K : Set X) (hS : ∀ x ∉ K, ∀ᶠ y in nhds x, S y = S x) (x u : X)
    (hne : S (x + u) ≠ S x) : Metric.infDist x K ≤ ‖u‖ := by
  let _ : TopologicalSpace ι := ⊥
  have : DiscreteTopology ι := ⟨rfl⟩
  by_contra hfar
  have hoff : ∀ t ∈ Set.Icc (0 : ℝ) 1, x + t • u ∉ K := fun t ht hK => hfar <| by
    calc Metric.infDist x K ≤ dist x (x + t • u) := Metric.infDist_le_dist_of_mem hK
      _ = |t| * ‖u‖ := by rw [dist_self_add_right, norm_smul, Real.norm_eq_abs]
      _ ≤ ‖u‖ := mul_le_of_le_one_left (norm_nonneg u) (abs_le.mpr ⟨by linarith [ht.1], ht.2⟩)
  have hcont : ContinuousOn (fun t : ℝ => S (x + t • u)) (Set.Icc 0 1) := fun t ht => by
    refine ContinuousAt.continuousWithinAt ?_
    have hc : Continuous fun t : ℝ => x + t • u := continuous_const.add (continuous_id.smul continuous_const)
    rw [ContinuousAt, nhds_discrete ι, Filter.tendsto_pure]
    exact hc.continuousAt.eventually (hS _ (hoff t ht))
  have := isPreconnected_Icc.constant hcont (Set.left_mem_Icc.mpr zero_le_one) (Set.right_mem_Icc.mpr zero_le_one)
  simp only [zero_smul, add_zero, one_smul] at this
  exact hne this.symm

/-- p22 eq. 43: a flip needs the scores within `r` of `K` or a step longer than `r`. -/
lemma flip_measure_le {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω) (S : X → ι) (K : Set X)
    (x u : Ω → X) (r : ℝ) (hS : ∀ y ∉ K, ∀ᶠ z in nhds y, S z = S y) :
    μ {ω | S (x ω + u ω) ≠ S (x ω)} ≤ μ {ω | Metric.infDist (x ω) K ≤ r} + μ {ω | r < ‖u ω‖} := by
  refine (MeasureTheory.measure_mono fun ω hω => ?_).trans (MeasureTheory.measure_union_le _ _)
  by_cases hu : r < ‖u ω‖
  · exact Or.inr hu
  · exact Or.inl ((infDist_le_of_ne S K hS (x ω) (u ω) hω).trans (not_lt.mp hu))

/-- Non-degeneracy, with equality: the sign selection `0 ≤ x` on ℝ, locally constant off `{0}`, flips from `-1` by
    `u = 1`, at distance exactly `‖u‖` from `{0}`. -/
theorem boundary_witness :
    (∀ x ∉ ({0} : Set ℝ), ∀ᶠ y in nhds x, decide (0 ≤ y) = decide (0 ≤ x)) ∧
      decide (0 ≤ (-1 : ℝ) + 1) ≠ decide (0 ≤ (-1 : ℝ)) ∧ Metric.infDist (-1 : ℝ) {0} = ‖(1 : ℝ)‖ := by
  refine ⟨fun x hx => ?_, by norm_num, by simp [Metric.infDist_singleton]⟩
  rcases lt_or_gt_of_ne (show x ≠ 0 from hx) with h | h
  · filter_upwards [eventually_lt_nhds h] with y hy
    simp [not_le.mpr hy, not_le.mpr h]
  · filter_upwards [eventually_gt_nhds h] with y hy
    simp [hy.le, h.le]

/-- The cutoff ties: scores some top-`k` set of which ties an unselected member (k-th and (k+1)-th largest equal). -/
def cutoffTies (N k : ℕ) : Set (Fin N → ℝ) :=
  {t | ∃ A, RouteFlips.TopK k A t ∧ ∃ i ∈ A, ∃ j ∉ A, t j = t i}

/-- The executed top-`k` selection on `exp t`. -/
noncomputable abbrev sel (N k : ℕ) (t : Fin N → ℝ) : Finset (Fin N) :=
  Ops.routeSel (fun e => Real.exp (t e)) k none

/-- The executed selection is locally constant off the cutoff ties (p22 Theorem 16's hypothesis for `Ops.route`). -/
lemma sel_eventually_eq {N k : ℕ} (hk : k ≤ N) (t : Fin N → ℝ) (ht : t ∉ cutoffTies N k) :
    ∀ᶠ y in nhds t, sel N k y = sel N k t := by
  have hA := routeSel_exp_topK t k hk
  have hstrict : ∀ i ∈ sel N k t, ∀ j ∉ sel N k t, t j < t i := fun i hi j hj =>
    (hA.2 i hi j hj).lt_of_ne fun h => ht ⟨_, hA, i, hi, j, hj, h⟩
  have hnear : ∀ᶠ y in nhds t, ∀ i, ∀ j, i ∈ sel N k t → j ∉ sel N k t → y j < y i :=
    Filter.eventually_all.2 fun i => Filter.eventually_all.2 fun j => by
      by_cases hij : i ∈ sel N k t ∧ j ∉ sel N k t
      · filter_upwards [(continuous_apply j).continuousAt.eventually_lt (continuous_apply i).continuousAt
          (hstrict i hij.1 j hij.2)] with y hy _ _ using hy
      · exact Filter.Eventually.of_forall fun y hi hj => absurd ⟨hi, hj⟩ hij
  filter_upwards [hnear] with y hy
  have hB := routeSel_exp_topK y k hk
  refine Finset.eq_of_subset_of_card_le (fun j hjB => ?_) (by rw [hA.1, hB.1])
  by_contra hjA
  obtain ⟨i, hiA, hiB⟩ : ∃ i ∈ sel N k t, i ∉ sel N k y := by
    by_contra h
    push Not at h
    exact hjA (Finset.eq_of_subset_of_card_le h (by rw [hA.1, hB.1]) ▸ hjB)
  exact (hy i j hiA hjA).not_ge (hB.2 j hjB i hiB)

end TensorEngine.RouteFlips
