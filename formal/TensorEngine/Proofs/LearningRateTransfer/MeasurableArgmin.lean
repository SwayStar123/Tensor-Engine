/- The largest minimizer on a fixed compact interval is a measurable selector. -/
import TensorEngine.Proofs.LearningRateTransfer
import Mathlib.MeasureTheory.Constructions.BorelSpace.Order

open Set MeasureTheory

noncomputable section

namespace TensorEngine.LearningRateTransfer

def maxArgmin {X : Type*} (loss : X → ℝ → ℝ) (a b : ℝ) (x : X) : ℝ :=
  sSup {η | IsArgminOn (loss x) a b η}

def minArgmin {X : Type*} (loss : X → ℝ → ℝ) (a b : ℝ) (x : X) : ℝ :=
  -maxArgmin (fun x η => loss x (-η)) (-b) (-a) x

section Topology

variable {X : Type*} [TopologicalSpace X] {loss : X → ℝ → ℝ} {a b : ℝ}
  (hab : a ≤ b) (hf : Continuous (fun p : X × ℝ => loss p.1 p.2))

include hab hf

theorem maxArgmin_isGreatest (x : X) :
    IsGreatest {η | IsArgminOn (loss x) a b η} (maxArgmin loss a b x) := by
  have hc : Continuous (loss x) := hf.comp (continuous_const.prodMk continuous_id)
  have hclosed : IsClosed {η | IsArgminOn (loss x) a b η} := by
    change IsClosed (Icc a b ∩ {η | ∀ z ∈ Icc a b, loss x η ≤ loss x z})
    simp only [ofPred_forall]
    exact isClosed_Icc.inter (isClosed_iInter fun z => isClosed_iInter fun _ =>
      isClosed_le hc continuous_const)
  have hcompact : IsCompact {η | IsArgminOn (loss x) a b η} :=
    isCompact_Icc.of_isClosed_subset hclosed (fun _ h => h.1)
  have hne : {η | IsArgminOn (loss x) a b η}.Nonempty := by
    obtain ⟨η, hη, hmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr hab) hc.continuousOn
    exact ⟨η, hη, hmin⟩
  exact hcompact.isGreatest_sSup hne

theorem maxArgmin_isArgmin (x : X) :
    IsArgminOn (loss x) a b (maxArgmin loss a b x) := (maxArgmin_isGreatest hab hf x).1

theorem le_maxArgmin (x : X) {η : ℝ} (hη : IsArgminOn (loss x) a b η) :
    η ≤ maxArgmin loss a b x := (maxArgmin_isGreatest hab hf x).2 hη

theorem upperSemicontinuous_maxArgmin : UpperSemicontinuous (maxArgmin loss a b) := by
  let : CompactSpace (Icc a b) := isCompact_iff_compactSpace.mp isCompact_Icc
  apply upperSemicontinuous_iff_isClosed_preimage.mpr
  intro c
  let S : Set (X × Icc a b) := {p | (∀ z : Icc a b, loss p.1 p.2 ≤ loss p.1 z) ∧ c ≤ (p.2 : ℝ)}
  have hc1 : Continuous (fun p : X × Icc a b => loss p.1 p.2) :=
    hf.comp (continuous_fst.prodMk (continuous_subtype_val.comp continuous_snd))
  have hc2 (z : Icc a b) : Continuous (fun p : X × Icc a b => loss p.1 z) :=
    hf.comp (continuous_fst.prodMk continuous_const)
  have hS : IsClosed S := by
    change IsClosed ({p : X × Icc a b | ∀ z : Icc a b, loss p.1 p.2 ≤ loss p.1 z} ∩
      {p : X × Icc a b | c ≤ (p.2 : ℝ)})
    simp only [ofPred_forall]
    exact (isClosed_iInter fun z => isClosed_le hc1 (hc2 z)).inter
      (isClosed_le continuous_const (continuous_subtype_val.comp continuous_snd))
  have he : (maxArgmin loss a b) ⁻¹' Ici c = Prod.fst '' S := by
    ext x
    constructor
    · intro hx
      have harg := maxArgmin_isArgmin hab hf x
      refine ⟨(x, ⟨maxArgmin loss a b x, harg.1⟩), ?_, rfl⟩
      exact ⟨fun z => harg.2 z z.2, hx⟩
    · rintro ⟨⟨x', η⟩, h, rfl⟩
      exact h.2.trans (le_maxArgmin hab hf x' ⟨η.2, fun z hz => h.1 ⟨z, hz⟩⟩)
  rw [he]
  exact isClosedMap_fst_of_compactSpace S hS

theorem measurable_maxArgmin [MeasurableSpace X] [OpensMeasurableSpace X] :
    Measurable (maxArgmin loss a b) := (upperSemicontinuous_maxArgmin hab hf).measurable

theorem minArgmin_isArgmin (x : X) :
    IsArgminOn (loss x) a b (minArgmin loss a b x) := by
  have hflip : Continuous (fun p : X × ℝ => loss p.1 (-p.2)) :=
    hf.comp (continuous_fst.prodMk continuous_snd.neg)
  have hmax := maxArgmin_isArgmin (loss := fun x η => loss x (-η)) (neg_le_neg hab) hflip x
  have hlo : a ≤ minArgmin loss a b x := by
    dsimp [minArgmin]
    linarith [hmax.1.2]
  have hhi : minArgmin loss a b x ≤ b := by
    dsimp [minArgmin]
    linarith [hmax.1.1]
  refine ⟨⟨hlo, hhi⟩, ?_⟩
  intro η hη
  simpa [minArgmin] using hmax.2 (-η) ⟨by linarith [hη.2], by linarith [hη.1]⟩

theorem minArgmin_le (x : X) {η : ℝ} (hη : IsArgminOn (loss x) a b η) :
    minArgmin loss a b x ≤ η := by
  have hflip : Continuous (fun p : X × ℝ => loss p.1 (-p.2)) :=
    hf.comp (continuous_fst.prodMk continuous_snd.neg)
  have hneg : IsArgminOn (fun z => loss x (-z)) (-b) (-a) (-η) := by
    refine ⟨⟨by linarith [hη.1.2], by linarith [hη.1.1]⟩, ?_⟩
    intro z hz
    simpa only [neg_neg] using hη.2 (-z) ⟨by linarith [hz.2], by linarith [hz.1]⟩
  have h := le_maxArgmin (loss := fun x η => loss x (-η)) (neg_le_neg hab) hflip x hneg
  dsimp [minArgmin]
  linarith

theorem minArgmin_isLeast (x : X) :
    IsLeast {η | IsArgminOn (loss x) a b η} (minArgmin loss a b x) :=
  ⟨minArgmin_isArgmin hab hf x, fun _ hη => minArgmin_le hab hf x hη⟩

theorem measurable_minArgmin [MeasurableSpace X] [OpensMeasurableSpace X] :
    Measurable (minArgmin loss a b) := by
  exact (measurable_maxArgmin (loss := fun x η => loss x (-η)) (neg_le_neg hab)
    (hf.comp (continuous_fst.prodMk continuous_snd.neg))).neg

end Topology

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.maxArgmin_isArgmin
#print axioms TensorEngine.LearningRateTransfer.measurable_maxArgmin
#print axioms TensorEngine.LearningRateTransfer.minArgmin_isArgmin
#print axioms TensorEngine.LearningRateTransfer.minArgmin_isLeast
#print axioms TensorEngine.LearningRateTransfer.measurable_minArgmin
