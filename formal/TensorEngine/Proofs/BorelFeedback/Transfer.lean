-- owner: S-G5sq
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

/-- Interpret an experiment's rate through the existing design rate calculus. -/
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

lemma envelope_average_transfer (h : TransferReady S ν θ f m R good)
    (hm : PolyMoments ν) {F : Row d × Row l → ℝ} (hF : H1 ν θ F) {ε : ℝ} (hε : 0 < ε) :
    FilterRate f m fun z => S.P z (R z ∩
      {w | ε ≤ |avg (fun i => F (S.row z i w, S.param z w)) - ∫ u, F (u,θ) ∂ν|}) := by
  sorry

/-- Lemma 1.2: filter-local transfer of uniform parameter errors to empirical means. -/
theorem borel_feedback_transfer (h : TransferReady S ν θ f m R good)
    (hm : PolyMoments ν) {F : Row d × Row l → ℝ} (hF : H1 ν θ F) :
    ∀ ε > 0, FilterRate f m fun z => S.P z (R z ∩
      {w | ε ≤ |avg (fun i => F (S.row z i w, S.param z w)) - ∫ u, F (u,θ) ∂ν|}) :=
  fun _ hε => envelope_average_transfer h hm hF hε

end TensorEngine.BorelFeedback
