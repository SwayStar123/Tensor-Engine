/- Prefix events of rate n⁻² and their failure constants (P76 (5.22), (5.31); gap G5a).

   A `RateEvent` is a family of measurable prefix events S_n with P(S_nᶜ) = O(n⁻²). They are closed under finite
   intersections (the failure constants add, as in (5.22) and (5.31)); {n ≥ N} costs O(n⁻²) (`rateEvent_ge`), and
   under the invariant at k every prefix test within its tolerance costs the test's rate
   (`PrefixInvariant.rateEvent`). -/
import TensorEngine.Proofs.Programs.Measurable.Invariant

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {k : ℕ}

/-- Measurable prefix events with P(S_nᶜ) = O(n⁻²). -/
def RateEvent (k : ℕ) (S : ∀ n, Set (Fin n → Fin k → ℝ)) : Prop :=
  (∀ n, MeasurableSet (S n)) ∧ Rate.InvSqRate fun n => Limits.weightLaw n k (S n)ᶜ

lemma RateEvent.biInter {ι : Type*} (Q : Finset ι) {S : ι → ∀ n, Set (Fin n → Fin k → ℝ)}
    (h : ∀ j ∈ Q, RateEvent k (S j)) : RateEvent k fun n => ⋂ j ∈ Q, S j n := by
  refine ⟨fun n => Finset.measurableSet_biInter Q fun j hj => (h j hj).1 n, Rate.rateIdeal_invSqRate.mono
    (fun n => ?_) (Rate.rateIdeal_invSqRate.finset_sum Q fun j hj => (h j hj).2)⟩
  rw [Set.compl_iInter₂]
  exact measure_biUnion_finset_le Q _

lemma RateEvent.inter {S₁ S₂ : ∀ n, Set (Fin n → Fin k → ℝ)} (h₁ : RateEvent k S₁) (h₂ : RateEvent k S₂) :
    RateEvent k fun n => S₁ n ∩ S₂ n :=
  ⟨fun n => (h₁.1 n).inter (h₂.1 n), Rate.rateIdeal_invSqRate.mono (fun n => by
    rw [Set.compl_inter]
    exact measure_union_le _ _) (Rate.rateIdeal_invSqRate.add h₁.2 h₂.2)⟩

/-- **{n ≥ N}** costs O(n⁻²). -/
lemma rateEvent_ge (N : ℕ) : RateEvent k fun n => {_f | N ≤ n} :=
  ⟨fun n => MeasurableSet.const _, Rate.rateIdeal_invSqRate.mono_eventually (fun _ => prob_le_one)
    (Filter.eventually_atTop.2 ⟨N, fun n hn => by simp [hn]⟩) Rate.rateIdeal_invSqRate.zero⟩

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

lemma measurableSet_devEvent (hX : GenX.Meas (rowX σ φ)) {n : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : Measurable f)
    (ε : ℝ) : MeasurableSet (devEvent mat tr σ φ k n f ε) :=
  measurableSet_le measurable_const (continuous_abs.measurable.comp ((measurable_const.mul
    (Finset.measurable_sum _ fun i _ => hf.comp ((measurable_pi_apply i).comp
      (GenX.measurable_resGen mat tr _ hX k)))).sub_const _))

/-- **A prefix test within its tolerance** costs its rate at k. -/
lemma PrefixInvariant.rateEvent {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} (hI : PrefixInvariant mat tr σ φ T k)
    (hφm : ∀ a, Measurable (φ a)) {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (hfb : T k f) {ε : ℝ} (hε : 0 < ε) :
    RateEvent k fun n => (devEvent mat tr σ φ k n f ε)ᶜ :=
  ⟨fun n => (measurableSet_devEvent (meas_rowX hφm) hf ε).compl, by
    simpa only [compl_compl] using hI.rate f hf hfb ε hε⟩

end TensorEngine.Programs.Measurable
