import TensorEngine.Proofs.BorelFeedback.Transfer
import TensorEngine.Proofs.Programs.Measurable.Controlled

open Finset MeasureTheory Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs.Measurable

variable {ι : Type} {d l : ℕ} {ν : Measure (Row d)} {θ : Row l} {f : Filter ι}
  {m : ι → ℕ} {S : Sample ι d l} {R good : ∀ z, Set (S.Ω z)} {T : (Row d → ℝ) → Prop}

/-- The envelope transfer uses only rates for the chosen class, not polynomial growth. -/
structure WindowTransferReady (T : (Row d → ℝ) → Prop) (S : Sample ι d l)
    (ν : Measure (Row d)) (θ : Row l) (f : Filter ι) (m : ι → ℕ)
    (R good : ∀ z, Set (S.Ω z)) : Prop where
  bad : FilterRate f m fun z => S.P z (R z \ good z)
  ac : ∀ z, RestrictedAC (S.P z) ν (good z) (S.row z)
  frozen : ∀ g : Row d → ℝ, Measurable g → T g → ∀ η > 0,
    FilterRate f m fun z => S.P z (R z ∩ {w | η ≤ |avg (fun i => g (S.row z i w)) - ∫ u, g u ∂ν|})
  scalar : ∀ δ > 0, FilterRate f m fun z => S.P z (R z ∩ {w | δ < ‖S.param z w - θ‖})

/-- H1 with jointly Borel subquadratic exponential envelopes. -/
def HCtrl {k l : ℕ} (μ : Measure (Row k)) (θ : Row l) (g : Row k × Row l → ℝ) : Prop :=
  Measurable g ∧ ∃ r₀ > (0 : ℝ), ∃ H : Row k → ℝ, Controlled H ∧
    (∀ u t, ‖t - θ‖ ≤ r₀ → |g (u,t)| ≤ H u) ∧
    ∃ D : ℝ → Row k → ℝ, (∀ r, 0 < r → r ≤ r₀ → Measurable (D r) ∧
      Integrable (D r) μ ∧ ∀ u, 0 ≤ D r u ∧ D r u ≤ H u) ∧
    Tendsto (fun r => ∫ u, D r u ∂μ) (𝓝[Set.Ioi 0] 0) (𝓝 0) ∧
    ∃ N : Set (Row k), MeasurableSet N ∧ μ N = 0 ∧ ∀ r, 0 < r → r ≤ r₀ →
      ∀ u ∉ N, ∀ t, ‖t-θ‖ ≤ r → |g (u,t) - g (u,θ)| ≤ D r u

/-- An admissible test and its near-parameter oscillation in a specified row-test class. -/
structure WindowEnvelope (T : (Row d → ℝ) → Prop) (ν : Measure (Row d)) (θ : Row l)
    (F : Row d × Row l → ℝ) where
  frozen : T (fun u => F (u, θ))
  measurableFrozen : Measurable (fun u => F (u, θ))
  radius : ℝ
  positive : 0 < radius
  D : ℝ → Row d → ℝ
  admitted : ∀ r, 0 < r → r ≤ radius → Measurable (D r) ∧ T (D r)
  vanishes : Tendsto (fun r => ∫ u, D r u ∂ν) (𝓝[Set.Ioi 0] 0) (𝓝 0)
  nullSet : Set (Row d)
  nullMeas : MeasurableSet nullSet
  null : ν nullSet = 0
  osc : ∀ r, 0 < r → r ≤ radius → ∀ u ∉ nullSet, ∀ t, ‖t - θ‖ ≤ r →
    |F (u,t) - F (u,θ)| ≤ D r u

/-- Controlled H1 gives a window envelope whose frozen slice and oscillation stay controlled. -/
def controlled_window_envelope {F : Row d × Row l → ℝ} (h : HCtrl ν θ F) :
    WindowEnvelope Controlled ν θ F := by
  classical
  exact Classical.choice (show Nonempty (WindowEnvelope Controlled ν θ F) from by
    obtain ⟨hm,r,hr,H,hH,hF,D,hD,ht,N,hNm,hn,hO⟩ := h
    refine ⟨⟨Controlled.of_abs_le hH (fun u =>
        (hF u θ (by simpa using hr.le)).trans (le_abs_self _)),
      hm.comp (measurable_id.prodMk measurable_const), r, hr, D, ?_, ht, N,hNm,hn,hO⟩⟩
    intro δ hδ hδr
    obtain ⟨hmeas,_,hh⟩ := hD δ hδ hδr
    exact ⟨hmeas, Controlled.of_abs_le hH fun u => by
      rw [abs_of_nonneg (hh u).1]
      exact (hh u).2.trans (le_abs_self _)⟩)

/-- H1's polynomial envelope is the other specialization of the same interface. -/
def polynomial_window_envelope {F : Row d × Row l → ℝ} (h : H1 ν θ F) :
    WindowEnvelope PolyBounded ν θ F := by
  classical
  exact Classical.choice (show Nonempty (WindowEnvelope PolyBounded ν θ F) from by
    obtain ⟨⟨hm,r₀,h₀,C,p,hb⟩,r₁,D,hD,N,hNm,hN,ho⟩ := h
    refine ⟨⟨⟨C,p,fun u => hb u θ (by simpa using h₀.le)⟩,
      hm.comp (measurable_id.prodMk measurable_const), r₁, hD.positive, D, ?_,
      hD.vanishes,N,hNm,hN,ho⟩⟩
    obtain ⟨A,q,hA⟩ := hD.bound
    intro r hr hrr
    obtain ⟨hm',hD'⟩ := hA r hr hrr
    exact ⟨hm', ⟨A,q,fun u => by rw [abs_of_nonneg (hD' u).1]; exact (hD' u).2⟩⟩)

/-- The averaged oscillation envelope controls replacing the random parameter by its center. -/
lemma window_mismatch_rate (h : WindowTransferReady T S ν θ f m R good)
    {F : Row d × Row l → ℝ} (hF : WindowEnvelope T ν θ F) {ε : ℝ} (hε : 0 < ε) :
    FilterRate f m fun z => S.P z (R z ∩ {w | ε ≤
      |avg (fun i => F (S.row z i w, S.param z w)) - avg (fun i => F (S.row z i w, θ))|}) := by
  obtain ⟨_, _, r₀, h₀, D, hD, hvanish, N, hNm, hN, hosc⟩ := hF
  have hhalf : 0 < ε / 2 := by positivity
  have hpos : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r := self_mem_nhdsWithin
  have hle : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, r ≤ r₀ :=
    nhdsWithin_le_nhds (Iic_mem_nhds h₀)
  have hsmall : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, (∫ u, D r u ∂ν) < ε / 2 :=
    (tendsto_order.1 hvanish).2 _ hhalf
  obtain ⟨r, ⟨hr, hrr⟩, hmean⟩ := ((hpos.and hle).and hsmall).exists
  obtain ⟨hDm, hmem⟩ := hD r hr hrr
  let B z := R z ∩ {w | r < ‖S.param z w - θ‖}
  let C' z := R z ∩ {w | ε / 2 ≤ |avg (fun i => D r (S.row z i w)) - ∫ u, D r u ∂ν|}
  let Z z := ⋃ i : Fin (S.size z), good z ∩ S.row z i ⁻¹' N
  have hZ (z : ι) : S.P z (Z z) = 0 := measure_iUnion_null fun i => h.ac z N hNm hN i
  intro s
  apply Design.RateAt.mono _ (Design.RateAt.add (Design.RateAt.add (h.bad s) (h.scalar r hr s))
    (h.frozen (D r) hDm hmem (ε/2) hhalf s))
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

/-- Transfer on an arbitrary growth class: exceptional rows are removed by restricted AC. -/
theorem window_envelope_transfer (h : WindowTransferReady T S ν θ f m R good)
    {F : Row d × Row l → ℝ} (hF : WindowEnvelope T ν θ F) {ε : ℝ} (hε : 0 < ε) :
    FilterRate f m fun z => S.P z (R z ∩
      {w | ε ≤ |avg (fun i => F (S.row z i w, S.param z w)) - ∫ u, F (u,θ) ∂ν|}) := by
  have hhalf : 0 < ε / 2 := by positivity
  have ha := window_mismatch_rate h hF hhalf
  have hb := h.frozen _ hF.measurableFrozen hF.frozen (ε / 2) hhalf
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

end TensorEngine.BorelFeedback.VarDim
