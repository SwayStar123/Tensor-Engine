import TensorEngine.Proofs.BorelFeedback.Program
import TensorEngine.Proofs.Programs.Measurable.ZeroInnovation
import TensorEngine.Proofs.Programs.Measurable.Design

open Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs.Measurable (PolyMoments)

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC Design rowX xin_rowX meas_rowX)

/-- A rate-only design with one full-width window; its zero inputs are never executed by the transfer lemma. -/
def rateDesign {ι : Type} (f : Filter ι) (m : ι → ℕ) :
    Design (fun _ : ℕ => (0 : Fin 1)) (fun _ => false) 1 (fun _ _ => 0) 1 where
  ι := ι
  O := Unit
  F := f
  N z := max 1 (m z)
  m z := max 1 (m z)
  r z _ := max 1 (m z)
  win _ := ()
  ω _ _ := 1
  X _ := rowX 1 (fun _ _ => 0)
  meas _ := meas_rowX (fun _ => measurable_const)
  weighted _ _ _ _ _ := by simp [xin_rowX, inp]
  reads _ _ _ _ := rfl
  gram _ := tendsto_const_nhds.congr fun z => by
    have h : (max 1 (m z) : ℝ) ≠ 0 := by exact_mod_cast (show max 1 (m z) ≠ 0 by omega)
    simp [h]
  dscale _ _ := tendsto_const_nhds.congr fun z => by
    have h : (max 1 (m z) : ℝ) ≠ 0 := by exact_mod_cast (show max 1 (m z) ≠ 0 by omega)
    simp [h]
  width _ _ := ⟨1, Eventually.of_forall fun _ => by simp⟩
  m_pos _ := by omega
  m_le _ _ := le_rfl
  r_le _ _ := le_rfl

/-- The design rate for a filter-indexed experiment. -/
abbrev FilterRate {ι : Type} (f : Filter ι) (m : ι → ℕ) (a : ι → ℝ≥0∞) : Prop :=
  (rateDesign f m).Rate a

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

lemma Envelope.small_slice {r₀ ε : ℝ} {D : ℝ → Row d → ℝ} (hD : Envelope ν r₀ D) (hε : 0 < ε) :
    ∃ r > 0, r ≤ r₀ ∧ (∫ u, D r u ∂ν) < ε ∧ Measurable (D r) ∧ PolyBounded (D r) := by
  have hpos : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r := self_mem_nhdsWithin
  have hle : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, r ≤ r₀ :=
    nhdsWithin_le_nhds (Iic_mem_nhds hD.positive)
  have hsmall : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, (∫ u, D r u ∂ν) < ε :=
    (tendsto_order.1 hD.vanishes).2 _ hε
  obtain ⟨r, ⟨hr, hrr⟩, hmean⟩ := ((hpos.and hle).and hsmall).exists
  obtain ⟨C, p, hb⟩ := hD.bound
  obtain ⟨hDm, hDp⟩ := hb r hr hrr
  exact ⟨r, hr, hrr, hmean, hDm, C, p, fun u => by
    rw [abs_of_nonneg (hDp u).1]
    exact (hDp u).2⟩

/-- The averaged oscillation envelope controls replacing the random parameter by its center. -/
lemma envelope_mismatch_rate (h : TransferReady S ν θ f m R good)
    (hm : PolyMoments ν) {F : Row d × Row l → ℝ} (hF : H1 ν θ F) {ε : ℝ} (hε : 0 < ε) :
    FilterRate f m fun z => S.P z (R z ∩ {w | ε ≤
      |avg (fun i => F (S.row z i w, S.param z w)) - avg (fun i => F (S.row z i w, θ))|}) := by
  obtain ⟨_, r₀, D, hD, N, hNm, hN, hosc⟩ := hF
  have hhalf : 0 < ε / 2 := by positivity
  obtain ⟨r, hr, hrr, hmean, hDm, hpoly⟩ := hD.small_slice hhalf
  let B z := R z ∩ {w | r < ‖S.param z w - θ‖}
  let C' z := R z ∩ {w | ε / 2 ≤ |avg (fun i => D r (S.row z i w)) - ∫ u, D r u ∂ν|}
  let Z z := ⋃ i : Fin (S.size z), good z ∩ S.row z i ⁻¹' N
  have hZ (z : ι) : S.P z (Z z) = 0 := measure_iUnion_null fun i => h.ac z N hNm hN i
  intro s
  apply Design.RateAt.mono _ (Design.RateAt.add (Design.RateAt.add (h.bad s) (h.scalar r hr s))
    (h.frozen (D r) hDm hpoly (ε/2) hhalf s))
  intro z
  calc
    _ ≤ S.P z ((((R z \ good z) ∪ B z) ∪ C' z) ∪ Z z) := by
      apply measure_mono
      intro w hw
      by_contra H
      have hg : w ∈ good z := by
        by_contra hn
        exact H (Or.inl (Or.inl (Or.inl ⟨hw.1, hn⟩)))
      have ht : ‖S.param z w - θ‖ ≤ r := le_of_not_gt fun hn =>
        H (Or.inl (Or.inl (Or.inr ⟨hw.1, hn⟩)))
      have hNrow (i : Fin (S.size z)) : S.row z i w ∉ N := fun hn =>
        H (Or.inr (Set.mem_iUnion.2 ⟨i, hg, hn⟩))
      have hE : |avg (fun i => D r (S.row z i w)) - ∫ u, D r u ∂ν| < ε / 2 :=
        lt_of_not_ge fun hn => H (Or.inl (Or.inr ⟨hw.1, hn⟩))
      have ha : |avg (fun i => F (S.row z i w, S.param z w)) - avg (fun i => F (S.row z i w, θ))| ≤
          avg (fun i => D r (S.row z i w)) := by
        unfold avg
        rw [← Programs.Measurable.winAvg_sub]
        refine (Programs.Measurable.abs_winAvg_le _ _).trans
          (Programs.Measurable.winAvg_mono _ fun i _ => ?_)
        exact hosc r hr hrr _ (hNrow i) _ ht
      have hdev : ε ≤
          |avg (fun i => F (S.row z i w, S.param z w)) - avg (fun i => F (S.row z i w, θ))| := hw.2
      linarith [le_abs_self (avg (fun i => D r (S.row z i w)) - ∫ u, D r u ∂ν)]
    _ ≤ S.P z (((R z \ good z) ∪ B z) ∪ C' z) + S.P z (Z z) := measure_union_le _ _
    _ ≤ (S.P z (R z \ good z) + S.P z (B z)) + S.P z (C' z) := by
      rw [hZ z, add_zero]
      exact (measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl)

/-- The frozen slice falls within the parameter-free test class. -/
lemma frozen_average_rate (h : TransferReady S ν θ f m R good)
    {F : Row d × Row l → ℝ} (hF : H1 ν θ F) {ε : ℝ} (hε : 0 < ε) :
    FilterRate f m fun z => S.P z (R z ∩ {w | ε ≤
      |avg (fun i => F (S.row z i w, θ)) - ∫ u, F (u,θ) ∂ν|}) := by
  obtain ⟨hFm, r, hr, C, p, hb⟩ := hF.1
  exact h.frozen (fun u => F (u, θ)) (hFm.comp (measurable_id.prodMk measurable_const))
    ⟨C, p, fun u => hb u θ (by simpa using hr.le)⟩ ε hε

lemma envelope_average_transfer (h : TransferReady S ν θ f m R good)
    (hm : PolyMoments ν) {F : Row d × Row l → ℝ} (hF : H1 ν θ F) {ε : ℝ} (hε : 0 < ε) :
    FilterRate f m fun z => S.P z (R z ∩
      {w | ε ≤ |avg (fun i => F (S.row z i w, S.param z w)) - ∫ u, F (u,θ) ∂ν|}) := by
  have hhalf : 0 < ε / 2 := by positivity
  have ha := envelope_mismatch_rate h hm hF hhalf
  have hb := frozen_average_rate h hF hhalf
  intro s
  apply Design.RateAt.mono _ (Design.RateAt.add (ha s) (hb s))
  intro z
  refine (measure_mono ?_).trans (measure_union_le _ _)
  intro w hw
  have hz := hw.1
  by_contra hn
  have ha' : |avg (fun i => F (S.row z i w, S.param z w)) - avg (fun i => F (S.row z i w, θ))| <
      ε / 2 := lt_of_not_ge (fun he => hn (Or.inl ⟨hz, he⟩))
  have hb' : |avg (fun i => F (S.row z i w, θ)) - ∫ u, F (u,θ) ∂ν| < ε / 2 :=
    lt_of_not_ge (fun he => hn (Or.inr ⟨hz, he⟩))
  have hbig : ε ≤ |avg (fun i => F (S.row z i w, S.param z w)) - ∫ u, F (u,θ) ∂ν| := hw.2
  refine not_lt_of_ge hbig ?_
  calc
    |avg (fun i => F (S.row z i w, S.param z w)) - ∫ u, F (u,θ) ∂ν| ≤
      |avg (fun i => F (S.row z i w, S.param z w)) - avg (fun i => F (S.row z i w, θ))| +
      |avg (fun i => F (S.row z i w, θ)) - ∫ u, F (u,θ) ∂ν| := abs_sub_le _ _ _
    _ < ε := by linarith

/-- Transfer uniform parameter errors to empirical means along a filter. -/
theorem borel_feedback_transfer (h : TransferReady S ν θ f m R good)
    (hm : PolyMoments ν) {F : Row d × Row l → ℝ} (hF : H1 ν θ F) :
    ∀ ε > 0, FilterRate f m fun z => S.P z (R z ∩
      {w | ε ≤ |avg (fun i => F (S.row z i w, S.param z w)) - ∫ u, F (u,θ) ∂ν|}) :=
  fun _ hε => envelope_average_transfer h hm hF hε

end TensorEngine.BorelFeedback
