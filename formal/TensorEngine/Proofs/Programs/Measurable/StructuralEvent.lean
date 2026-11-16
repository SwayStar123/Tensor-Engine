/- Prefix events of rate n⁻² and their failure constants (P76 (5.22), (5.31); gap G5a).

   A `RateEvent` is a family of measurable prefix events S_n with P(S_nᶜ) = O(n⁻²). They are closed under finite
   intersections (the failure constants add, as in (5.22) and (5.31)); {n ≥ N} costs N²/n² (`rateEvent_ge`), and
   under the invariant at k every prefix test within its tolerance costs the test's rate (`PrefixInvariant.rateEvent`). -/
import TensorEngine.Proofs.Programs.Measurable.Invariant

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

/-- 1{n < N} ≤ N²/n² for n ≥ 1. -/
lemma small_width_le {n N : ℕ} (hn : 1 ≤ n) (h : n < N) : (1 : ℝ≥0∞) ≤ (N : ℝ≥0∞) ^ 2 / (n : ℝ≥0∞) ^ 2 := by
  have hn0 : (n : ℝ≥0∞) ^ 2 ≠ 0 := pow_ne_zero 2 (Nat.cast_ne_zero.2 (by omega))
  rw [ENNReal.le_div_iff_mul_le (Or.inl hn0) (Or.inl (by simp)), one_mul]
  exact_mod_cast Nat.pow_le_pow_left h.le 2

variable {k : ℕ}

/-- Measurable prefix events with P(S_nᶜ) = O(n⁻²). -/
def RateEvent (k : ℕ) (S : ∀ n, Set (Fin n → Fin k → ℝ)) : Prop :=
  (∀ n, MeasurableSet (S n)) ∧ Rate.InvSqRate fun n => Limits.weightLaw n k (S n)ᶜ

lemma RateEvent.inter {S₁ S₂ : ∀ n, Set (Fin n → Fin k → ℝ)} (h₁ : RateEvent k S₁) (h₂ : RateEvent k S₂) :
    RateEvent k fun n => S₁ n ∩ S₂ n := by
  obtain ⟨hm₁, C₁, hC₁, hb₁⟩ := h₁
  obtain ⟨hm₂, C₂, hC₂, hb₂⟩ := h₂
  refine ⟨fun n => (hm₁ n).inter (hm₂ n), C₁ + C₂, ENNReal.add_ne_top.2 ⟨hC₁, hC₂⟩, fun n hn => ?_⟩
  show Limits.weightLaw n k (S₁ n ∩ S₂ n)ᶜ ≤ _
  rw [Set.compl_inter, ENNReal.add_div]
  exact (measure_union_le _ _).trans (add_le_add (hb₁ n hn) (hb₂ n hn))

lemma rateEvent_univ : RateEvent k fun _ => Set.univ :=
  ⟨fun _ => MeasurableSet.univ, 0, ENNReal.zero_ne_top, fun n _ => by simp⟩

lemma RateEvent.biInter {ι : Type*} (Q : Finset ι) {S : ι → ∀ n, Set (Fin n → Fin k → ℝ)}
    (h : ∀ j ∈ Q, RateEvent k (S j)) : RateEvent k fun n => ⋂ j ∈ Q, S j n := by
  classical
  induction Q using Finset.induction_on with
  | empty => simpa using rateEvent_univ
  | insert a Q ha ih =>
    simp_rw [Finset.set_biInter_insert]
    exact (h a (Finset.mem_insert_self a Q)).inter (ih fun j hj => h j (Finset.mem_insert_of_mem hj))

/-- **{n ≥ N}** costs N²/n². -/
lemma rateEvent_ge (N : ℕ) : RateEvent k fun n => {_f | N ≤ n} := by
  refine ⟨fun n => MeasurableSet.const _, (N : ℝ≥0∞) ^ 2, by simp, fun n hn => ?_⟩
  by_cases h : n < N
  · exact prob_le_one.trans (small_width_le hn h)
  · simp [not_lt.1 h]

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
