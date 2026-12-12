import TensorEngine.Proofs.VardimRate.BorelTails.ClipTail
import TensorEngine.Proofs.Programs.Measurable.EventSucc

open Filter MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {H : TailScale} {k : ℕ}

/-- Predicate form of the stopped event, taking an outer probability until the final restriction. -/
def Typical (A : Design mat tr σ φ θ) (H : TailScale) (k : ℕ)
    (P : ∀ z, (Fin (A.N z) → Fin k → ℝ) → Prop) : Prop :=
  Cheap A H fun z => Limits.weightLaw (A.N z) k {e | ¬ P z e}

namespace Typical

variable {P Q : ∀ z, (Fin (A.N z) → Fin k → ℝ) → Prop}

lemma mono (hp : Typical A H k P) (h : ∀ z e, P z e → Q z e) : Typical A H k Q :=
  Cheap.mono hp fun z => measure_mono fun e => mt (h z e)

lemma and (hp : Typical A H k P) (hq : Typical A H k Q) :
    Typical A H k fun z e => P z e ∧ Q z e := by
  refine (Cheap.add hp hq).mono fun z => le_trans (measure_mono ?_) (measure_union_le _ _)
  exact fun _ h => not_and_or.mp h

lemma of_eventually (h : ∀ᶠ z in A.F, ∀ e, P z e) : Typical A H k P := by
  refine ⟨1,one_pos,1,one_pos,?_⟩
  filter_upwards [h] with z hz
  simp [hz]

lemma all_finset {ι : Type} (s : Finset ι) {P : ι → ∀ z, (Fin (A.N z) → Fin k → ℝ) → Prop}
    (h : ∀ i ∈ s, Typical A H k (P i)) : Typical A H k (fun z e => ∀ i ∈ s, P i z e) := by
  classical
  induction s using Finset.induction_on with
  | empty => exact of_eventually (Eventually.of_forall fun _ _ => by simp)
  | @insert i s hi ih =>
    exact ((h i (mem_insert_self _ _)).and (ih (fun l hl => h l (mem_insert_of_mem hl)))).mono
      fun _ _ h => by simpa using h

lemma measurable (hp : Typical A H k P) :
    ∃ S : ∀ z, Set (Fin (A.N z) → Fin k → ℝ),
      (∀ z, MeasurableSet (S z)) ∧
      Cheap A H (fun z => Limits.weightLaw (A.N z) k (S z)ᶜ) ∧
      ∀ z E, E ∈ S z → P z E := by
  let S := fun z => (toMeasurable (Limits.weightLaw (A.N z) k) {E | ¬ P z E})ᶜ
  refine ⟨S,fun z => (measurableSet_toMeasurable _ _).compl,?_,fun z E hE => ?_⟩
  · simpa only [S,compl_compl,measure_toMeasurable] using (show Cheap A H _ from hp)
  · exact not_not.mp fun h => hE (subset_toMeasurable _ _ h)

end Typical

lemma Typical.init {P : ∀ z, (Fin (A.N z) → Fin k → ℝ) → Prop} (hp : Typical A H k P) :
    Typical A H (k+1) fun z e => P z (initCol e) := by
  obtain ⟨S,hm,hc,hs⟩ := hp.measurable
  refine hc.mono fun z => ?_
  rw [← weightLaw_initCol_compl (hm z)]
  exact measure_mono fun e => mt (hs z (initCol e))

variable {G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} {R X : ℕ → ℝ → ℝ}
    (hI : LocalControl A H G R X k)
include hI

lemma LocalControl.test {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (hg : G k f)
    {o : A.O} (ha : A.Adm o f) {δ : ℝ} (hδ : 0 < δ) :
    Typical A H k fun z e => e ∉ devEvent A k z o f δ := by
  unfold Typical
  simp only [not_not, Set.ofPred_mem_eq]
  exact hI.tests.growth _ hf hg o ha δ hδ

end TensorEngine.Programs.Measurable
