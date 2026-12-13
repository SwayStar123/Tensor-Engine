/- Prefix events of rate m⁻ˢ for every s and their failure constants (P76 (5.22), (5.31) at every order; gap G5a).

   A `RateEvent` is a family of measurable prefix events S_z of a design with P(S_zᶜ) = O(m_z⁻ˢ) for every s. They
   are closed under finite intersections (the failure constants add, as in (5.22) and (5.31)); {m_z ≥ N} costs 0 for
   m_z ≥ N (`rateEvent_ge`), a condition holding eventually along the design's filter costs 0
   (`rateEvent_of_eventually`), and under the invariant at k every prefix test reading window o within its tolerance
   costs the test's rate (`PrefixInvariant.rateEvent`). -/
import TensorEngine.Proofs.Programs.Measurable.Invariant

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
  {θ : ℕ → ℝ} {D : Design mat tr σ φ θ} {k : ℕ}

variable (D k) in
/-- Measurable prefix events with P(S_zᶜ) = O(m_z⁻ˢ) for every s. -/
def RateEvent (S : ∀ z, Set (Fin (D.N z) → Fin k → ℝ)) : Prop :=
  (∀ z, MeasurableSet (S z)) ∧ D.Rate fun z => Limits.weightLaw (D.N z) k (S z)ᶜ

lemma RateEvent.biInter {ι : Type*} (Q : Finset ι) {S : ι → ∀ z, Set (Fin (D.N z) → Fin k → ℝ)}
    (h : ∀ j ∈ Q, RateEvent D k (S j)) : RateEvent D k fun z => ⋂ j ∈ Q, S j z := by
  refine ⟨fun z => Finset.measurableSet_biInter Q fun j hj => (h j hj).1 z,
    by
      simp_rw [Set.compl_iInter₂]
      exact D.rateClosed.biUnion Q (A := fun j z => (S j z)ᶜ) fun j hj => (h j hj).2⟩

lemma RateEvent.inter {S₁ S₂ : ∀ z, Set (Fin (D.N z) → Fin k → ℝ)} (h₁ : RateEvent D k S₁)
    (h₂ : RateEvent D k S₂) : RateEvent D k fun z => S₁ z ∩ S₂ z :=
  ⟨fun z => (h₁.1 z).inter (h₂.1 z), by
    simp_rw [Set.compl_inter]
    exact D.rateClosed.union h₁.2 h₂.2⟩

variable (D k) in
/-- **{m_z ≥ N}** is a rate event. -/
lemma rateEvent_ge (N : ℕ) : RateEvent D k fun z => {_f | N ≤ D.m z} :=
  ⟨fun _ => MeasurableSet.const _, Rate.FilterRate.of_ge D.m_pos N (fun _ => prob_le_one) fun z hz => by simp [hz]⟩

variable (D k) in
/-- **A condition holding eventually along F** is a rate event. -/
lemma rateEvent_of_eventually {p : D.ι → Prop} (h : ∀ᶠ z in D.F, p z) : RateEvent D k fun z => {_f | p z} :=
  ⟨fun _ => MeasurableSet.const _, Rate.FilterRate.of_eventually (h.mono fun z hz => by simp [hz])⟩

lemma measurableSet_devEvent (z : D.ι) (o : D.O) {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (ε : ℝ) :
    MeasurableSet (devEvent D k z o f ε) :=
  measurableSet_le measurable_const (continuous_abs.measurable.comp ((measurable_winAvg _ fun i =>
    hf.comp ((measurable_pi_apply i).comp (GenX.measurable_resGen mat tr _ (D.meas z) k))).sub_const _))

/-- **A prefix test within its tolerance** costs its rate at k. -/
lemma PrefixInvariant.rateEvent {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} (hI : PrefixInvariant D T k) (o : D.O)
    {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (hfb : T k f) (hfa : D.Adm o f) {ε : ℝ} (hε : 0 < ε) :
    RateEvent D k fun z => (devEvent D k z o f ε)ᶜ :=
  ⟨fun z => (measurableSet_devEvent z o hf ε).compl, by simpa only [compl_compl] using hI.rate f hf hfb o hfa ε hε⟩

end TensorEngine.Programs.Measurable
