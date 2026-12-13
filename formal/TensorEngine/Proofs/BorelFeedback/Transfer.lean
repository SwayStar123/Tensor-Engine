import TensorEngine.Proofs.BorelFeedback.Program
import TensorEngine.Proofs.Programs.Measurable.Design
import TensorEngine.Proofs.Programs.Measurable.ZeroInnovation

open Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs.Measurable (PolyMoments PolyBounded RestrictedAC winAvg_self)
export TensorEngine.Rate (FilterRate)

/-- The finite row samples and common parameters on each probability space. -/
structure Sample (ι : Type) (d l : ℕ) where
  Ω : ι → Type*
  measurableSpace : ∀ z, MeasurableSpace (Ω z)
  P : ∀ z, @Measure (Ω z) (measurableSpace z)
  size : ι → ℕ
  row : ∀ z, Fin (size z) → Ω z → Row d
  param : ∀ z, Ω z → Row l

attribute [instance] Sample.measurableSpace

/-- Jointly measurable sample coordinates. -/
def Sample.Borel {ι : Type} {d l : ℕ} (S : Sample ι d l) : Prop :=
  (∀ z i, Measurable (S.row z i)) ∧ ∀ z, Measurable (S.param z)

variable {ι : Type} {d l : ℕ} {ν : Measure (Row d)} {θ : Row l} {f : Filter ι}
  {m : ι → ℕ} {S : Sample ι d l} {R good : ∀ z, Set (S.Ω z)}

/-- Four uniform hypotheses of the parameter-to-frozen transfer. -/
structure TransferReady (S : Sample ι d l) (ν : Measure (Row d)) (θ : Row l) (f : Filter ι)
    (m : ι → ℕ) (R good : ∀ z, Set (S.Ω z)) : Prop where
  law : ∀ z, IsProbabilityMeasure (S.P z)
  measurable : S.Borel
  large : ∀ z, 0 < m z ∧ m z ≤ S.size z
  event : ∀ z, MeasurableSet (R z) ∧ MeasurableSet (good z) ∧ good z ⊆ R z
  bad : FilterRate f m fun z => S.P z (R z \ good z)
  ac : ∀ z, RestrictedAC (S.P z) ν (good z) (S.row z)
  frozen : ∀ g : Row d → ℝ, Measurable g → PolyBounded g → ∀ η > 0,
    FilterRate f m fun z => S.P z (R z ∩ {w | η ≤ |avg (fun i => g (S.row z i w)) - ∫ u, g u ∂ν|})
  scalar : ∀ δ > 0, FilterRate f m fun z => S.P z (R z ∩ {w | δ < ‖S.param z w - θ‖})

lemma Sample.cvI_restrict_iff (S : Sample ι d l) {R : ∀ z, Set (S.Ω z)} {I : (ι → ℝ≥0∞) → Prop}
    (hR : ∀ z, MeasurableSet (R z)) {X : ∀ z, S.Ω z → ℝ} {a : ℝ} :
    Rate.CvI I (fun z => (S.P z).restrict (R z)) X a ↔
      ∀ ε > 0, I fun z => S.P z (R z ∩ {w | ε ≤ |X z w - a|}) := by
  simp only [Rate.CvI, Measure.restrict_apply' (hR _), Set.inter_comm]

lemma Envelope.small_slice {r₀ ε : ℝ} {D : ℝ → Row d → ℝ} (hD : Envelope ν r₀ D)
    {Y : ℝ → ℝ} (hY : Tendsto Y (𝓝[Set.Ioi 0] 0) (𝓝 0)) (hε : 0 < ε) :
    ∃ r > 0, r ≤ r₀ ∧ (∫ u, D r u ∂ν) + Y r < ε ∧ Measurable (D r) ∧ PolyBounded (D r) := by
  have hrange : ∀ᶠ r in 𝓝[Set.Ioi 0] (0 : ℝ), 0 < r ∧ r ≤ r₀ :=
    eventually_mem_nhdsWithin.and (nhdsWithin_le_nhds (Iic_mem_nhds hD.positive))
  have hsmall := (hD.vanishes.add hY).eventually (gt_mem_nhds (by simpa using hε : 0 + 0 < ε))
  obtain ⟨r,⟨hr,hrr⟩,hmean⟩ := (hrange.and hsmall).exists
  obtain ⟨C, p, hb⟩ := hD.bound
  obtain ⟨hDm, hDp⟩ := hb r hr hrr
  exact ⟨r, hr, hrr, hmean, hDm, C, p, fun u => by
    rw [abs_of_nonneg (hDp u).1]
    exact (hDp u).2⟩

/-- Transfer uniform parameter errors to empirical means along a filter. -/
theorem borel_feedback_transfer (h : TransferReady S ν θ f m R good)
    (hm : PolyMoments ν) {F : Row d × Row l → ℝ} (hF : H1 ν θ F) :
    ∀ ε > 0, FilterRate f m fun z => S.P z (R z ∩
      {w | ε ≤ |avg (fun i => F (S.row z i w, S.param z w)) - ∫ u, F (u,θ) ∂ν|}) := by
  let μ z := (S.P z).restrict (R z)
  have hR (z) (A : Set (S.Ω z)) : μ z A = S.P z (R z ∩ A) :=
    (Measure.restrict_apply' (h.event z).1).trans (congrArg (S.P z) (Set.inter_comm _ _))
  have frozen (g : Row d → ℝ) (hg : Measurable g) (hp : PolyBounded g) :
      Rate.CvI (FilterRate f m) μ (fun z w => avg fun i => g (S.row z i w)) (∫ u, g u ∂ν) := by
    exact (S.cvI_restrict_iff (R := R) (fun z => (h.event z).1)).2 (h.frozen g hg hp)
  obtain ⟨⟨hFm, a, ha, C, p, hb⟩, r₀, D, hD, N, hNm, hN, hosc⟩ := hF
  have h₀ := frozen (fun u => F (u, θ)) (hFm.comp (measurable_id.prodMk measurable_const))
    ⟨C, p, fun u => hb u θ (by simpa using ha.le)⟩
  have hI := Rate.rateClosed_filterRate f m
  have hbad : FilterRate f m fun z => μ z (good z)ᶜ := by
    simpa only [hR, Set.sdiff_eq] using h.bad
  let Z z := ⋃ i : Fin (S.size z), good z ∩ S.row z i ⁻¹' N
  have hZ : FilterRate f m fun z => μ z (Z z) := by
    refine hI.of_eq_zero fun z => ?_
    rw [hR]
    apply measure_mono_null Set.inter_subset_right
    exact measure_iUnion_null fun i => h.ac z N hNm hN i
  suffices Rate.CvI (FilterRate f m) μ (fun z w => avg fun i => F (S.row z i w, S.param z w))
      (∫ u, F (u,θ) ∂ν) by simpa only [Rate.CvI, hR] using this
  refine .of_approx hI fun ε hε => ?_
  obtain ⟨r, hr, hrr, hmean, hDm, hpoly⟩ := hD.small_slice tendsto_const_nhds hε
  have hfar : FilterRate f m fun z => μ z {w | r < ‖S.param z w - θ‖} := by
    simpa only [hR] using h.scalar r hr
  refine ⟨_, _, _, hI.union (hI.union hbad hfar) hZ, (frozen _ hDm hpoly).add hI h₀.abs_sub,
    hmean, fun z w hw => ?_⟩
  have hg : w ∈ good z := not_not.1 fun hn => hw (Or.inl (Or.inl hn))
  have ht : ‖S.param z w - θ‖ ≤ r := le_of_not_gt fun hn => hw (Or.inl (Or.inr hn))
  have hn (i) : S.row z i w ∉ N := fun hi => hw (Or.inr (Set.mem_iUnion.2 ⟨i,hg,hi⟩))
  simp only [avg, winAvg_self, ← div_eq_inv_mul]
  exact Rate.abs_avg_sub_le_add (fun i => hosc r hr hrr _ (hn i) _ ht) _

end TensorEngine.BorelFeedback
