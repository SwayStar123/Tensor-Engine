import Mathlib.Topology.MetricSpace.HausdorffDistance
import Mathlib.Topology.Order.Compact
import Mathlib.Topology.Order.OrderClosed
import Mathlib.Topology.Order.Real

/-!
# Finite-width transfer of tuned constants

The engine hands over coefficients and leaves the O(1) base constants to be tuned on a small model. This file bounds
what that tuning costs on the limit objective. `g` is the small model's objective over the constants, `f` the limit
one, `K` the searched set, `δ` the uniform gap on `K`, `η` the tuning slack (`η = 0`: an exact minimiser). The
minimisers of `f` form a set `argminOn f K` (under a symmetry they are never isolated), and distance is to that set.

The statements are about abstract objectives: nothing here ties `f`, `g` or `δ` to an engine computation.
-/

open Set Filter Topology

namespace TensorEngine.Keystone.FiniteWidth

variable {X : Type*}

/-- The minimisers of `f` over `K`. -/
def argminOn (f : X → ℝ) (K : Set X) : Set X := {c | c ∈ K ∧ IsMinOn f K c}

/-- `c` minimises `g` over `K` up to slack `η`. -/
def IsApproxMinOn (g : X → ℝ) (K : Set X) (η : ℝ) (c : X) : Prop := c ∈ K ∧ ∀ c' ∈ K, g c ≤ g c' + η

/-- Regret: a constant tuned on `g` to slack `η` is within `2δ + η` of every value of `f` on `K`. -/
theorem regret_le {f g : X → ℝ} {K : Set X} {δ η : ℝ} {ĉ : X} (hδ : ∀ c ∈ K, |g c - f c| ≤ δ)
    (hĉ : IsApproxMinOn g K η ĉ) {c : X} (hc : c ∈ K) : f ĉ ≤ f c + (2 * δ + η) := by
  have h1 := abs_le.mp (hδ ĉ hĉ.1)
  have h2 := abs_le.mp (hδ c hc)
  have h3 := hĉ.2 c hc
  linarith

section Metric

variable [PseudoMetricSpace X]

/-- The growth condition: `f` exceeds its minimum over `K` by at least `ψ` of the distance to the minimiser set. -/
def Growth (f : X → ℝ) (K : Set X) (ψ : ℝ → ℝ) : Prop :=
  ∀ c ∈ K, ∀ s ∈ argminOn f K, ψ (Metric.infDist c (argminOn f K)) ≤ f c - f s

/-- Under the growth condition the tuned constant satisfies `ψ (dist to the minimiser set) ≤ 2δ + η`. -/
theorem psi_infDist_le {f g : X → ℝ} {K : Set X} {ψ : ℝ → ℝ} {δ η : ℝ} {ĉ : X}
    (hS : (argminOn f K).Nonempty) (hgrow : Growth f K ψ) (hδ : ∀ c ∈ K, |g c - f c| ≤ δ)
    (hĉ : IsApproxMinOn g K η ĉ) : ψ (Metric.infDist ĉ (argminOn f K)) ≤ 2 * δ + η := by
  obtain ⟨s, hs⟩ := hS
  have h1 := hgrow ĉ hĉ.1 s hs
  have h2 := regret_le hδ hĉ hs.1
  linarith

/-- The tuned constant lies within `r` of the minimiser set whenever `2δ + η ≤ ψ r`; with `ψ r = 2δ + η` this is
`r = ψ⁻¹ (2δ + η)`. -/
theorem infDist_le {f g : X → ℝ} {K : Set X} {ψ : ℝ → ℝ} {δ η r : ℝ} {ĉ : X}
    (hS : (argminOn f K).Nonempty) (hψ : StrictMonoOn ψ (Ici 0)) (hgrow : Growth f K ψ)
    (hδ : ∀ c ∈ K, |g c - f c| ≤ δ) (hĉ : IsApproxMinOn g K η ĉ) (hr0 : 0 ≤ r) (hr : 2 * δ + η ≤ ψ r) :
    Metric.infDist ĉ (argminOn f K) ≤ r :=
  (hψ.le_iff_le Metric.infDist_nonneg hr0).mp ((psi_infDist_le hS hgrow hδ hĉ).trans hr)

/-- Strict form of `infDist_le`. -/
theorem infDist_lt {f g : X → ℝ} {K : Set X} {ψ : ℝ → ℝ} {δ η r : ℝ} {ĉ : X}
    (hS : (argminOn f K).Nonempty) (hψ : StrictMonoOn ψ (Ici 0)) (hgrow : Growth f K ψ)
    (hδ : ∀ c ∈ K, |g c - f c| ≤ δ) (hĉ : IsApproxMinOn g K η ĉ) (hr0 : 0 ≤ r) (hr : 2 * δ + η < ψ r) :
    Metric.infDist ĉ (argminOn f K) < r :=
  (hψ.lt_iff_lt Metric.infDist_nonneg hr0).mp ((psi_infDist_le hS hgrow hδ hĉ).trans_lt hr)

/-- Along a sequence of objectives whose gap and tuning slack vanish, the tuned constants converge to the minimiser
set. No rate of `ψ` is assumed: `ψ 0 = 0` and strict monotonicity give `ψ ε > 0`. -/
theorem tendsto_infDist {f : X → ℝ} {g : ℕ → X → ℝ} {K : Set X} {ψ : ℝ → ℝ} {δ η : ℕ → ℝ} {ĉ : ℕ → X}
    (hS : (argminOn f K).Nonempty) (hψ : StrictMonoOn ψ (Ici 0)) (hψ0 : ψ 0 = 0) (hgrow : Growth f K ψ)
    (hδ : ∀ n, ∀ c ∈ K, |g n c - f c| ≤ δ n) (hĉ : ∀ n, IsApproxMinOn (g n) K (η n) (ĉ n))
    (hδ0 : Tendsto δ atTop (𝓝 0)) (hη0 : Tendsto η atTop (𝓝 0)) :
    Tendsto (fun n => Metric.infDist (ĉ n) (argminOn f K)) atTop (𝓝 0) := by
  have hlim : Tendsto (fun n => 2 * δ n + η n) atTop (𝓝 0) := by
    simpa using (hδ0.const_mul 2).add hη0
  rw [Metric.tendsto_atTop]
  intro ε hε
  have hpos : 0 < ψ ε := hψ0 ▸ hψ self_mem_Ici hε.le hε
  obtain ⟨N, hN⟩ := (hlim.eventually (gt_mem_nhds hpos)).exists_forall_of_atTop
  refine ⟨N, fun n hn => ?_⟩
  rw [Real.dist_eq, sub_zero, abs_of_nonneg Metric.infDist_nonneg]
  exact infDist_lt hS hψ hgrow (hδ n) (hĉ n) hε.le (hN n hn)

end Metric

/-- Along the same sequence the regret against every constant of `K` is at most a null sequence. -/
theorem tendsto_regret {f : X → ℝ} {g : ℕ → X → ℝ} {K : Set X} {δ η : ℕ → ℝ} {ĉ : ℕ → X} {s : X}
    (hs : s ∈ argminOn f K) (hδ : ∀ n, ∀ c ∈ K, |g n c - f c| ≤ δ n)
    (hĉ : ∀ n, IsApproxMinOn (g n) K (η n) (ĉ n))
    (hδ0 : Tendsto δ atTop (𝓝 0)) (hη0 : Tendsto η atTop (𝓝 0)) :
    Tendsto (fun n => f (ĉ n) - f s) atTop (𝓝 0) := by
  have hlim : Tendsto (fun n => 2 * δ n + η n) atTop (𝓝 0) := by
    simpa using (hδ0.const_mul 2).add hη0
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim (fun n => ?_) (fun n => ?_)
  · exact sub_nonneg.mpr (hs.2 (hĉ n).1)
  · have := regret_le (hδ n) (hĉ n) hs.1
    linarith

/-- On a nonempty compact set a continuous objective has a minimiser: the hypotheses `(argminOn f K).Nonempty` above,
and the existence of an exact tuned constant (`η = 0`), are not vacuous. -/
theorem argminOn_nonempty [TopologicalSpace X] {f : X → ℝ} {K : Set X} (hK : IsCompact K) (hne : K.Nonempty)
    (hf : ContinuousOn f K) : (argminOn f K).Nonempty :=
  let ⟨c, hc, hmin⟩ := hK.exists_isMinOn hne hf
  ⟨c, hc, hmin⟩

/-- An exact minimiser is a tuned constant with zero slack. -/
theorem isApproxMinOn_zero {g : X → ℝ} {K : Set X} {c : X} (hc : c ∈ argminOn g K) : IsApproxMinOn g K 0 c :=
  ⟨hc.1, fun c' hc' => by simpa using hc.2 hc'⟩

/-- The minimiser set of a continuous objective on a compact set is compact. -/
theorem isCompact_argminOn [TopologicalSpace X] [T2Space X] {f : X → ℝ} {K : Set X} (hK : IsCompact K)
    (hf : ContinuousOn f K) : IsCompact (argminOn f K) := by
  rcases (argminOn f K).eq_empty_or_nonempty with h | ⟨s, hs⟩
  · rw [h]
    exact isCompact_empty
  · have heq : argminOn f K = K ∩ f ⁻¹' Iic (f s) := by
      ext c
      exact ⟨fun hc => ⟨hc.1, hc.2 hs.1⟩,
        fun hc => ⟨hc.1, fun c' hc' => show f c ≤ f c' from le_trans hc.2 (hs.2 hc')⟩⟩
    rw [heq]
    exact hK.of_isClosed_subset (hf.preimage_isClosed_of_isClosed hK.isClosed isClosed_Iic) inter_subset_left

/-- The headline: on a nonempty compact `K` with `f` continuous, a constant tuned on `g` to slack `η` has regret at
most `2δ + η`, and some minimiser `s` of `f` (depending on the tuned constant) lies within `r` of it whenever
`2δ + η ≤ ψ r`. -/
theorem exists_minimiser_dist_le [MetricSpace X] {f g : X → ℝ} {K : Set X} {ψ : ℝ → ℝ} {δ η r : ℝ} {ĉ : X}
    (hK : IsCompact K) (hf : ContinuousOn f K) (hψ : StrictMonoOn ψ (Ici 0)) (hgrow : Growth f K ψ)
    (hδ : ∀ c ∈ K, |g c - f c| ≤ δ) (hĉ : IsApproxMinOn g K η ĉ) (hr0 : 0 ≤ r) (hr : 2 * δ + η ≤ ψ r) :
    ∃ s ∈ argminOn f K, dist ĉ s ≤ r ∧ f ĉ - f s ≤ 2 * δ + η := by
  have hS := argminOn_nonempty hK ⟨ĉ, hĉ.1⟩ hf
  obtain ⟨s, hs, hdist⟩ := (isCompact_argminOn hK hf).exists_infDist_eq_dist hS ĉ
  refine ⟨s, hs, hdist ▸ infDist_le hS hψ hgrow hδ hĉ hr0 hr, ?_⟩
  have := regret_le hδ hĉ hs.1
  linarith

/-- The growth condition is satisfiable with a minimiser set that is not a point: the plateau objective
`max (|c| - 1) 0` on `[-2, 2]` has it with `ψ = id`, and both `-1` and `1` are minimisers. -/
theorem growth_plateau :
    Growth (fun c : ℝ => max (|c| - 1) 0) (Icc (-2) 2) id ∧
      (-1 : ℝ) ∈ argminOn (fun c : ℝ => max (|c| - 1) 0) (Icc (-2) 2) ∧
      (1 : ℝ) ∈ argminOn (fun c : ℝ => max (|c| - 1) 0) (Icc (-2) 2) := by
  have hmem : ∀ c : ℝ, c ∈ Icc (-2 : ℝ) 2 → |c| ≤ 1 →
      c ∈ argminOn (fun c : ℝ => max (|c| - 1) 0) (Icc (-2) 2) := fun c hc h =>
    ⟨hc, fun c' _ => show max (|c| - 1) 0 ≤ max (|c'| - 1) 0 from
      (max_eq_right (by linarith)).le.trans (le_max_right _ _)⟩
  have hm1 := hmem (-1) (by constructor <;> norm_num) (by norm_num)
  have h1 := hmem 1 (by constructor <;> norm_num) (by norm_num)
  refine ⟨fun c hc s hs => ?_, hm1, h1⟩
  have hs0 : max (|s| - 1) 0 = 0 := by
    have h : max (|s| - 1) 0 ≤ max (|(1 : ℝ)| - 1) 0 := hs.2 h1.1
    exact le_antisymm (by simpa using h) (le_max_right _ _)
  show Metric.infDist c _ ≤ max (|c| - 1) 0 - max (|s| - 1) 0
  rw [hs0, sub_zero]
  by_cases h : |c| ≤ 1
  · rw [Metric.infDist_zero_of_mem (hmem c hc h)]
    exact le_max_right _ _
  · rcases le_total 0 c with h0 | h0
    · refine (Metric.infDist_le_dist_of_mem h1).trans ((le_of_eq ?_).trans (le_max_left _ _))
      rw [abs_of_nonneg h0] at h ⊢
      rw [Real.dist_eq, abs_of_nonneg (by linarith)]
    · refine (Metric.infDist_le_dist_of_mem hm1).trans ((le_of_eq ?_).trans (le_max_left _ _))
      rw [abs_of_nonpos h0] at h ⊢
      rw [Real.dist_eq, abs_of_nonpos (by linarith)]
      ring

end TensorEngine.Keystone.FiniteWidth
