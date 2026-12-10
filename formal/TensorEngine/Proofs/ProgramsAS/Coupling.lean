/- Complete convergence versus almost-sure convergence under a coupling. The Tensor Programs master theorem is proved in probability at each width `n` on its own space
`(Ω n, μ n)`. Almost-sure statements need a coupling. We show:

* under any coupling `W n : Ω' → Ω n` with law `μ n`, complete convergence
  (`∑ μ n (bad n) < ∞`) gives almost-sure convergence (first Borel–Cantelli), and a.s. eventual avoidance of the
  bad sets gives their probabilities → 0;
* under Yang's independent product coupling `Measure.infinitePi μ`, the two are equivalent
  (second Borel–Cantelli). -/
import Mathlib.MeasureTheory.Order.Group.Lattice
import Mathlib.Probability.BorelCantelli
import Mathlib.Probability.ProductMeasure

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal Topology

namespace TensorEngine.ProgramsAS

section AnyCoupling

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
  {Ω' : Type*} [MeasurableSpace Ω']

/-- First Borel–Cantelli under any coupling; no measurability of `A n` is needed. -/
theorem ae_eventually_of_summable {A : ∀ n, Set (Ω n)} (hA : ∑' n, μ n (A n) ≠ ∞)
    (P : Measure Ω') (W : ∀ n, Ω' → Ω n) (hW : ∀ n, Measurable (W n))
    (hlaw : ∀ n, P.map (W n) = μ n) :
    ∀ᵐ ω ∂P, ∀ᶠ n in atTop, W n ω ∉ A n := by
  have hle : ∀ n, P (W n ⁻¹' A n) ≤ μ n (A n) := fun n => by
    rw [← hlaw n]
    exact Measure.le_map_apply (hW n).aemeasurable _
  refine ae_eventually_notMem (s := fun n => W n ⁻¹' A n) ?_
  exact ne_top_of_le_ne_top hA (ENNReal.tsum_le_tsum hle)

/-- Complete convergence implies almost-sure convergence under any coupling. -/
theorem ae_tendsto_of_summable {X : ∀ n, Ω n → ℝ} {c : ℝ}
    (hX : ∀ ε > 0, ∑' n, μ n {ω | ε ≤ |X n ω - c|} ≠ ∞)
    (P : Measure Ω') (W : ∀ n, Ω' → Ω n) (hW : ∀ n, Measurable (W n))
    (hlaw : ∀ n, P.map (W n) = μ n) :
    ∀ᵐ ω ∂P, Tendsto (fun n => X n (W n ω)) atTop (𝓝 c) := by
  have hk : ∀ k : ℕ, ∀ᵐ ω ∂P, ∀ᶠ n in atTop, |X n (W n ω) - c| < 1 / ((k : ℝ) + 1) := by
    intro k
    have hpos : (0 : ℝ) < 1 / ((k : ℝ) + 1) := by positivity
    filter_upwards [ae_eventually_of_summable (hX _ hpos) P W hW hlaw] with ω hω
    filter_upwards [hω] with n hn
    simpa using hn
  filter_upwards [ae_all_iff.2 hk] with ω hω
  rw [Metric.tendsto_atTop]
  intro ε hε
  obtain ⟨k, hk⟩ := exists_nat_one_div_lt hε
  obtain ⟨N, hN⟩ := eventually_atTop.1 (hω k)
  exact ⟨N, fun n hn => (Real.dist_eq _ _ ▸ (hN n hn).trans hk)⟩

/-- Under any coupling, a.s. eventual avoidance of measurable bad sets gives bad-set probabilities → 0. -/
theorem tendsto_zero_of_ae_eventually (P : Measure Ω') [IsFiniteMeasure P] (W : ∀ n, Ω' → Ω n)
    (hW : ∀ n, Measurable (W n)) (hlaw : ∀ n, P.map (W n) = μ n) {A : ∀ n, Set (Ω n)}
    (hA : ∀ n, MeasurableSet (A n)) (h : ∀ᵐ ω ∂P, ∀ᶠ n in atTop, W n ω ∉ A n) :
    Tendsto (fun n => μ n (A n)) atTop (𝓝 0) := by
  set B : ℕ → Set Ω' := fun n => ⋃ m ≥ n, W m ⁻¹' A m
  have hBm : ∀ n, MeasurableSet (B n) := fun n =>
    MeasurableSet.biUnion (Set.to_countable _) fun m _ => (hW m) (hA m)
  have hanti : Antitone B := fun n n' hnn' => Set.biUnion_subset_biUnion_left fun m hm => le_trans hnn' hm
  have h0 : P (⋂ n, B n) = 0 := by
    refine measure_eq_zero_iff_ae_notMem.2 ?_
    filter_upwards [h] with ω hω hmem
    obtain ⟨N, hN⟩ := eventually_atTop.1 hω
    obtain ⟨m, hm, hmA⟩ := Set.mem_iUnion₂.1 (Set.mem_iInter.1 hmem N)
    exact hN m hm hmA
  have hlim := tendsto_measure_iInter_atTop (μ := P) (fun n => (hBm n).nullMeasurableSet) hanti
    ⟨0, measure_ne_top P _⟩
  rw [h0] at hlim
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim (fun _ => zero_le) fun n => ?_
  rw [← hlaw n, Measure.map_apply (hW n) (hA n)]
  exact measure_mono (Set.subset_biUnion_of_mem (u := fun m => W m ⁻¹' A m) (le_refl n))

end AnyCoupling

section ProductCoupling

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
  [∀ n, IsProbabilityMeasure (μ n)]

/-- Coordinate events are independent under the product measure. -/
theorem iIndepSet_coord {A : ∀ n, Set (Ω n)} (hA : ∀ n, MeasurableSet (A n)) :
    iIndepSet (fun n => {ω : ∀ n, Ω n | ω n ∈ A n}) (Measure.infinitePi μ) := by
  have hm : ∀ n, MeasurableSet {ω : ∀ n, Ω n | ω n ∈ A n} := fun n =>
    (measurable_pi_apply n) (hA n)
  rw [iIndepSet_iff_meas_biInter hm]
  intro s
  have : ⋂ i ∈ s, {ω : ∀ n, Ω n | ω i ∈ A i} = Set.pi (s : Set ℕ) A := by
    ext ω
    simp
  rw [this, Measure.infinitePi_pi μ (fun i _ => hA i)]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [← Measure.infinitePi_map_eval μ i, Measure.map_apply (measurable_pi_apply i) (hA i)]
  rfl

/-- Nonsummable coordinate events occur infinitely often on the independent product. -/
theorem ae_frequently_product {A : ∀ n, Set (Ω n)} (hA : ∀ n, MeasurableSet (A n))
    (hs : ∑' n, μ n (A n) = ∞) :
    ∀ᵐ ω ∂(Measure.infinitePi μ), ∃ᶠ n in atTop, ω n ∈ A n := by
  let B := fun n => {ω : ∀ n, Ω n | ω n ∈ A n}
  have hm (n : ℕ) : MeasurableSet (B n) := (measurable_pi_apply n) (hA n)
  have hsum : ∑' n, Measure.infinitePi μ (B n) = ∞ := by
    rw [← hs]
    exact tsum_congr fun n => (measurePreserving_eval_infinitePi μ n).measure_preimage (hA n).nullMeasurableSet
  have h := measure_limsup_eq_one hm (iIndepSet_coord hA) hsum
  -- The measurable limsup has full mass by the second Borel–Cantelli lemma.
  have hmem : ∀ᵐ ω ∂(Measure.infinitePi μ), ω ∈ limsup B atTop :=
    (mem_ae_iff_prob_eq_one (MeasurableSet.measurableSet_limsup hm)).2 h
  exact hmem.mono fun _ hw => mem_limsup_iff_frequently_mem.1 hw

/-- Second Borel–Cantelli under the independent product coupling: a.s. eventual avoidance of the
bad sets is equivalent to complete convergence. -/
theorem summable_iff_ae_product {A : ∀ n, Set (Ω n)} (hA : ∀ n, MeasurableSet (A n)) :
    (∀ᵐ ω ∂(Measure.infinitePi μ), ∀ᶠ n in atTop, ω n ∉ A n) ↔ ∑' n, μ n (A n) ≠ ∞ := by
  refine ⟨fun h => ?_, fun h => ?_⟩
  · by_contra hs
    obtain ⟨ω, hav, hfreq⟩ := (h.and (ae_frequently_product hA hs)).exists
    exact hfreq hav
  · exact ae_eventually_of_summable h _ (fun n (ω : ∀ n, Ω n) => ω n) (fun n => measurable_pi_apply n)
      (fun n => Measure.infinitePi_map_eval μ n)

/-- Almost-sure convergence under the product coupling is equivalent to complete convergence. -/
theorem ae_tendsto_product_iff {X : ∀ n, Ω n → ℝ} (hX : ∀ n, Measurable (X n)) {c : ℝ} :
    (∀ᵐ ω ∂(Measure.infinitePi μ), Tendsto (fun n => X n (ω n)) atTop (𝓝 c)) ↔
      ∀ ε > 0, ∑' n, μ n {ω | ε ≤ |X n ω - c|} ≠ ∞ := by
  refine ⟨fun h ε hε => ?_, fun h => ?_⟩
  · have hmeas : ∀ n, MeasurableSet {ω | ε ≤ |X n ω - c|} := fun n =>
      measurableSet_le measurable_const (((hX n).sub_const c).abs)
    rw [← summable_iff_ae_product hmeas]
    filter_upwards [h] with ω hω
    have := (Metric.tendsto_atTop.1 hω) ε hε
    obtain ⟨N, hN⟩ := this
    filter_upwards [eventually_ge_atTop N] with n hn
    have := hN n hn
    rw [Real.dist_eq] at this
    simp only [not_le]
    exact this
  · exact ae_tendsto_of_summable h _ (fun n (ω : ∀ n, Ω n) => ω n) (fun n => measurable_pi_apply n)
      (fun n => Measure.infinitePi_map_eval μ n)

end ProductCoupling

section MovingCentres

universe u

variable {A : ℕ → Type u} [∀ m, MeasurableSpace (A m)]

/-- A.s. convergence of `X m - ℓ m` to 0 under every coupling of the marginals `μ m` on a space of universe u. -/
def EveryCouplingAS (μ : ∀ m, Measure (A m)) (X : ∀ m, A m → ℝ) (ℓ : ℕ → ℝ) : Prop :=
  ∀ {Ω : Type u} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ m, Ω → A m), (∀ m, Measurable (W m)) →
    (∀ m, P.map (W m) = μ m) → ∀ᵐ ω ∂P, Tendsto (fun m => X m (W m ω) - ℓ m) atTop (𝓝 0)

/-- P444 T1(c): with moving centres, every coupling ⇔ the product coupling ⇔ complete convergence. -/
theorem every_coupling_equivalence (μ : ∀ m, Measure (A m)) [∀ m, IsProbabilityMeasure (μ m)]
    {X : ∀ m, A m → ℝ} (hX : ∀ m, Measurable (X m)) (ℓ : ℕ → ℝ) :
    (EveryCouplingAS μ X ℓ ↔
      ∀ᵐ ω ∂Measure.infinitePi μ, Tendsto (fun m => X m (ω m) - ℓ m) atTop (𝓝 0)) ∧
    (EveryCouplingAS μ X ℓ ↔ ∀ ε > 0, ∑' m, μ m {a | ε ≤ |X m a - ℓ m|} ≠ ∞) := by
  let X' (m : ℕ) (a : A m) : ℝ := X m a - ℓ m
  have hX' : ∀ m, Measurable (X' m) := fun m => (hX m).sub_const (ℓ m)
  have hprod : (∀ᵐ ω ∂Measure.infinitePi μ, Tendsto (fun m => X m (ω m) - ℓ m) atTop (𝓝 0)) ↔
      ∀ ε > 0, ∑' m, μ m {a | ε ≤ |X m a - ℓ m|} ≠ ∞ := by
    simpa only [X', sub_zero] using ae_tendsto_product_iff (μ := μ) hX' (c := 0)
  have h1 : EveryCouplingAS μ X ℓ →
      ∀ᵐ ω ∂Measure.infinitePi μ, Tendsto (fun m => X m (ω m) - ℓ m) atTop (𝓝 0) :=
    fun h => h (Measure.infinitePi μ) (fun m (ω : ∀ k, A k) => ω m)
      (fun m => measurable_pi_apply m) (fun m => Measure.infinitePi_map_eval μ m)
  have h2 : (∀ ε > 0, ∑' m, μ m {a | ε ≤ |X m a - ℓ m|} ≠ ∞) → EveryCouplingAS μ X ℓ := by
    intro h Ω _ P W hW hlaw
    have h' : ∀ ε > 0, ∑' m, μ m {a | ε ≤ |X' m a - 0|} ≠ ∞ := by
      simpa only [X', sub_zero] using h
    exact ae_tendsto_of_summable (X := X') (c := 0) h' P W hW hlaw
  exact ⟨⟨h1, fun h => h2 (hprod.1 h)⟩, ⟨fun h => hprod.1 (h1 h), h2⟩⟩

end MovingCentres

end TensorEngine.ProgramsAS
