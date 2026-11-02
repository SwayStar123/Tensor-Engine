/- From uniform output convergence to uniform squared-loss convergence and argmin convergence. -/
import Mathlib.Analysis.Normed.Order.Lattice
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Topology.MetricSpace.HausdorffDistance
import TensorEngine.Proofs.LearningRateTransfer

open MeasureTheory Set Filter Topology

noncomputable section

namespace TensorEngine.LearningRateTransfer

lemma square_loss_error_le {x z y d B : ℝ} (hd : 0 ≤ d)
    (hx : |x - z| ≤ d) (hz : |z - y| ≤ B) :
    |(x - y) ^ 2 - (z - y) ^ 2| ≤ d * (d + 2 * B) := by
  have hB : 0 ≤ B := (abs_nonneg _).trans hz
  have hfactor : (x - y) ^ 2 - (z - y) ^ 2 = (x - z) * ((x - z) + 2 * (z - y)) := by ring
  rw [hfactor, abs_mul]
  have hsecond : |x - z + 2 * (z - y)| ≤ d + 2 * B := by
    calc
      _ ≤ |x - z| + |2 * (z - y)| := abs_add_le _ _
      _ = |x - z| + 2 * |z - y| := by norm_num [abs_mul]
      _ ≤ d + 2 * B := add_le_add hx (mul_le_mul_of_nonneg_left hz (by norm_num))
  exact mul_le_mul hx hsecond (abs_nonneg _) hd

/-- Uniform output convergence implies uniform squared-loss convergence on a set
    where the deterministic output is bounded. -/
theorem uniform_square_loss_of_uniform {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) (F : ∀ n, Ω n → ℝ → ℝ) (f : ℝ → ℝ)
    (I : Set ℝ) (y B : ℝ) (hB : 0 ≤ B) (hbound : ∀ η ∈ I, |f η - y| ≤ B)
    (hunif : ∀ ε > 0,
      Tendsto (fun n => μ n {ω | ∃ η ∈ I, ε ≤ |F n ω η - f η|}) atTop (𝓝 0)) :
    ∀ ε > 0, Tendsto (fun n => μ n {ω | ∃ η ∈ I,
      ε ≤ |(F n ω η - y) ^ 2 - (f η - y) ^ 2|}) atTop (𝓝 0) := by
  intro ε hε
  let d := min 1 (ε / (2 * (2 * B + 1)))
  have hden : 0 < 2 * (2 * B + 1) := by positivity
  have hd : 0 < d := lt_min zero_lt_one (div_pos hε hden)
  have hd1 : d ≤ 1 := min_le_left _ _
  have hdε : d * (2 * (2 * B + 1)) ≤ ε :=
    (le_div_iff₀ hden).mp (min_le_right _ _)
  have herr : d * (d + 2 * B) < ε := by
    have hsmall : d * (d + 2 * B) ≤ d * (1 + 2 * B) :=
      mul_le_mul_of_nonneg_left (add_le_add hd1 le_rfl) hd.le
    nlinarith
  have hsub : ∀ n, {ω : Ω n | ∃ η ∈ I,
      ε ≤ |(F n ω η - y) ^ 2 - (f η - y) ^ 2|} ⊆
      {ω | ∃ η ∈ I, d ≤ |F n ω η - f η|} := by
    rintro n ω ⟨η, hη, hbad⟩
    refine ⟨η, hη, ?_⟩
    by_contra h
    have hb := square_loss_error_le hd.le (le_of_lt (lt_of_not_ge h)) (hbound η hη)
    exact (not_lt_of_ge (hbad.trans hb)) herr
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (hunif d hd) (fun _ => zero_le) (fun n => measure_mono (hsub n))

/-- The minimisers of `l` on `[a,b]`. -/
def argminSet (l : ℝ → ℝ) (a b : ℝ) : Set ℝ := {x | IsArgminOn l a b x}

/-- Uniform convergence in probability puts every selected compact argmin
    asymptotically inside the set of minimizers of the continuous limit. -/
theorem argmin_set_converges_of_uniform {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) (L : ∀ n, Ω n → ℝ → ℝ) (l : ℝ → ℝ)
    (a b : ℝ) (eta : ∀ n, Ω n → ℝ)
    (hc : ContinuousOn l (Icc a b))
    (harg : ∀ n ω, IsArgminOn (L n ω) a b (eta n ω))
    (hunif : ∀ ε > 0,
      Tendsto (fun n => μ n {ω | ∃ x ∈ Icc a b, ε ≤ |L n ω x - l x|}) atTop (𝓝 0)) :
    ∀ δ > 0, Tendsto (fun n => μ n {ω | δ ≤ Metric.infDist (eta n ω) (argminSet l a b)})
      atTop (𝓝 0) := by
  intro δ hδ
  by_cases hne : (Icc a b).Nonempty
  -- empty interval: no selector exists, so every bad set is empty
  swap
  · refine (tendsto_const_nhds.congr fun n => ?_)
    have : {ω : Ω n | δ ≤ Metric.infDist (eta n ω) (argminSet l a b)} = ∅ :=
      eq_empty_of_forall_notMem fun ω _ => hne ⟨_, (harg n ω).1⟩
    simp [this]
  obtain ⟨xStar, hxs, hxm⟩ := isCompact_Icc.exists_isMinOn hne hc
  have hmin : IsArgminOn l a b xStar := ⟨hxs, fun x hx => hxm hx⟩
  let K := Icc a b ∩ {x | δ ≤ Metric.infDist x (argminSet l a b)}
  have hK : IsCompact K := isCompact_Icc.inter_right
    (isClosed_le continuous_const (Metric.continuous_infDist_pt _))
  have hcont : ContinuousOn (fun x => l x - l xStar) K :=
    (hc.mono inter_subset_left).sub continuousOn_const
  have hpos : ∀ x ∈ K, 0 < l x - l xStar := by
    intro x hx
    apply sub_pos.mpr
    apply lt_of_le_of_ne (hmin.2 x hx.1)
    intro heq
    have hmem : x ∈ argminSet l a b :=
      ⟨hx.1, fun z hz => heq ▸ hmin.2 z hz⟩
    have hz : δ ≤ 0 := by simpa [Metric.infDist_zero_of_mem hmem] using hx.2
    exact hδ.not_ge hz
  obtain ⟨τ, hτ, hgap⟩ := hK.exists_forall_le' hcont hpos
  have hsub : ∀ n, {ω : Ω n | δ ≤ Metric.infDist (eta n ω) (argminSet l a b)} ⊆
      {ω | ∃ x ∈ Icc a b, τ / 3 ≤ |L n ω x - l x|} := by
    intro n ω hfar
    by_contra hbad
    simp only [mem_ofPred_eq, not_exists, not_and, not_le] at hbad
    have ha := harg n ω
    have hg := hgap (eta n ω) ⟨ha.1, hfar⟩
    have he := abs_lt.mp (hbad (eta n ω) ha.1)
    have hs := abs_lt.mp (hbad xStar hmin.1)
    have hm := ha.2 xStar hmin.1
    linarith
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (hunif (τ / 3) (by positivity)) (fun _ => zero_le) (fun n => measure_mono (hsub n))

/-- With a unique minimizer, every selected compact argmin converges to it. -/
theorem argmin_converges_of_uniform {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) (L : ∀ n, Ω n → ℝ → ℝ) (l : ℝ → ℝ)
    (a b xStar : ℝ) (eta : ∀ n, Ω n → ℝ)
    (hc : ContinuousOn l (Icc a b)) (hmin : IsArgminOn l a b xStar)
    (huniq : ∀ x ∈ Icc a b, l x = l xStar → x = xStar)
    (harg : ∀ n ω, IsArgminOn (L n ω) a b (eta n ω))
    (hunif : ∀ ε > 0,
      Tendsto (fun n => μ n {ω | ∃ x ∈ Icc a b, ε ≤ |L n ω x - l x|}) atTop (𝓝 0)) :
    ∀ δ > 0, Tendsto (fun n => μ n {ω | δ ≤ |eta n ω - xStar|}) atTop (𝓝 0) := by
  have hset : argminSet l a b = {xStar} := by
    ext x
    exact ⟨fun hx => huniq x hx.1 (le_antisymm (hx.2 xStar hmin.1) (hmin.2 x hx.1)),
      fun hx => mem_singleton_iff.mp hx ▸ hmin⟩
  intro δ hδ
  simpa [hset, Metric.infDist_singleton, Real.dist_eq] using
    argmin_set_converges_of_uniform μ L l a b eta hc harg hunif δ hδ

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.argmin_converges_of_uniform
#print axioms TensorEngine.LearningRateTransfer.argmin_set_converges_of_uniform
