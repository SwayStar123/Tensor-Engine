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

lemma exists_good (hp : Typical A H k P) (h : ¬ Cheap A H (fun _ => 1)) :
    ∃ z e, P z e := by
  by_contra! hbad
  apply h
  refine Cheap.mono hp fun z => ?_
  have : IsProbabilityMeasure (Limits.weightLaw (A.N z) k) := by
    unfold Limits.weightLaw
    infer_instance
  simp [hbad]

end Typical

variable {G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} {R X : ℕ → ℝ → ℝ}
    (hI : BorelTailInvariant A H G R X k)
include hI

lemma BorelTailInvariant.test {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (hg : G k f)
    {o : A.O} (ha : A.Adm o f) {δ : ℝ} (hδ : 0 < δ) :
    Typical A H k fun z e => e ∉ devEvent A k z o f δ := by
  unfold Typical
  simp only [not_not, Set.ofPred_mem_eq]
  exact hI.growth _ hf hg o ha δ hδ

/-- Tracking a nonnegative test and its bounded truncation rules out a spurious zero Bochner mean. -/
lemma BorelTailInvariant.integrable (hφ : ∀ a, Measurable (φ a)) {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (hg : G k f)
    {o : A.O} (ha : A.Adm o f) (hn : ∀ u, 0 ≤ f u) (h : ¬ Cheap A H (fun _ => 1)) :
    Integrable f (limLaw mat tr σ φ θ k) := by
  let μ := limLaw mat tr σ φ θ k
  have : IsProbabilityMeasure μ := isProbabilityMeasure_limLaw hφ k
  let g := fun u => min (f u) 1
  have hm : Measurable g := hf.min measurable_const
  have hb (u) : |g u| ≤ 1 := by
    rw [abs_of_nonneg (le_min (hn _) zero_le_one)]
    exact min_le_right _ _
  have hi : Integrable g μ := (integrable_const 1).mono' hm.aestronglyMeasurable
    (ae_of_all _ fun u => by simpa only [Real.norm_eq_abs] using hb u)
  have had : A.Adm o g := fun u v huv => congrArg (fun x : ℝ => min x 1) (ha u v huv)
  by_contra hfi
  have hp : 0 < ∫ u, g u ∂μ := by
    have h₀ : 0 ≤ g := fun u => le_min (hn u) zero_le_one
    refine lt_of_le_of_ne (integral_nonneg h₀) fun he => hfi ?_
    have hge := (integral_eq_zero_iff_of_nonneg h₀ hi).1 he.symm
    refine (integrable_zero _ _ _).congr ?_
    filter_upwards [hge] with u hu
    change min (f u) 1 = 0 at hu
    change (0:ℝ) = f u
    rcases min_choice (f u) 1 with hm | hm <;> linarith
  let δ := (∫ u, g u ∂μ)/2
  have hδ := half_pos hp
  have ht : Typical A H k fun z e => e ∉ devEvent A k z o g δ := by
    unfold Typical
    simp only [not_not, Set.ofPred_mem_eq]
    exact hI.bounded _ hm ⟨1,hb⟩ o had δ hδ
  obtain ⟨z,e,h₁,h₂⟩ := ((hI.test hf hg ha hδ).and ht).exists_good h
  have hl := (abs_lt.1 (lt_of_not_mem_devEvent h₁)).2
  rw [integral_undef hfi] at hl
  have hu := (abs_lt.1 (lt_of_not_mem_devEvent h₂)).1
  have hle := winAvg_mono (A.r z o) (g := fun i => g (prefixRows A k z e i))
    (h := fun i => f (prefixRows A k z e i)) (fun _ _ => min_le_left _ _)
  unfold prefixRows at hle
  unfold δ μ at hu
  linarith

end TensorEngine.Programs.Measurable
