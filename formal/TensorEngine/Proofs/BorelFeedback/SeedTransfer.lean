-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Seeds
import TensorEngine.Proofs.BorelFeedback.LiftedInputOscillation
import TensorEngine.Proofs.BorelFeedback.RegressionCutoff
import TensorEngine.Proofs.BorelFeedback.Terminal
import TensorEngine.Proofs.BorelFeedback.HybridTerminal

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyMoments mem_retained_iff measurable_eg)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

lemma policy_test_const (a : ℝ) : q.Test P (k := k) (fun _ => a) := by
  cases q with
  | restricted => exact oscillation_const (P.surrogate Set.univ k) a
  | hybrid dead c => exact oscillation_const (P.surrogate dead k) a

lemma policy_test_add {F G : Row k × Row L → ℝ} (hF : q.Test P F) (hG : q.Test P G) :
    q.Test P (fun x => F x+G x) := by
  cases q with
  | restricted =>
    change P.osc (fun x => F x + G x)
    simpa only [Program.osc, one_mul] using oscillation_linear hF hG 1 1
  | hybrid dead c =>
    change P.deadOsc dead c (fun x => F x + G x)
    simpa only [Program.deadOsc, one_mul] using oscillation_linear hF hG 1 1

lemma policy_test_mul (hμ : PolyMoments (P.reducedLaw k)) {F G : Row k × Row L → ℝ}
    (hF : q.Test P F) (hG : q.Test P G) : q.Test P (fun x => F x*G x) := by
  cases q with
  | restricted => exact oscillation_product hμ hF hG
  | hybrid dead c => exact oscillation_product hμ hF hG

lemma policy_test_sum {ι : Type*} (S : Finset ι) {F : ι → Row k × Row L → ℝ}
    (h : ∀ j ∈ S, q.Test P (F j)) : q.Test P (fun x => ∑ i ∈ S, F i x) := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa only [Finset.sum_empty] using policy_test_const (P := P) (q := q) (k := k) 0
  | insert i S hi ih =>
    simpa only [Finset.sum_insert hi] using policy_test_add (h i (mem_insert_self _ _))
      (ih (fun j hj => h j (mem_insert_of_mem hj)))

private lemma picked_oscillation {e : ℕ} {θ : Row L} {A : Row (Fintype.card ↑(P.pos k)) →L[ℝ] Row e}
    {a : ℕ} :
    H2b (P.reducedLaw k) A θ
      (fun x : (Row (Fintype.card ↑(P.pos k)) × Row e) × Row L => picked (P.pos k) x.1.1 a) := by
  have hm : Measurable (fun u => picked (P.pos k) u a) := by
    unfold picked
    split_ifs
    · exact measurable_pi_apply _
    · exact measurable_const
    · exact measurable_const
  refine ⟨1,1,1,∅,(fun _ _ => 0),⟨hm.comp (measurable_fst.comp measurable_fst),
    zeroEnvelope _ zero_lt_one,MeasurableSet.empty,measure_empty,?_,?_⟩⟩
  · intro u v t ht
    simp only [one_mul,pow_one]
    exact (norm_picked_le_reduced _ u _).trans (by linarith [norm_nonneg v])
  · intro r hr hrr u hu v t hv ht
    simp

private lemma positive_eg_admitted {a : ℕ} (ha : a < k) (hPos : 0 < P.pivot a) :
    q.Test P (fun x : Row k × Row L => eg x.1 a) := by
  have hi : (⟨a,ha⟩ : Fin k) ∈ P.pos k := by simp [Program.pos,hPos]
  cases q with
  | restricted =>
    change H2b (P.reducedLaw k) (P.surrogate Set.univ k) (P.pop k).θ
      (fun x => eg (P.merge k x.1.1 x.1.2) a)
    simpa only [eg,ha,dite_eq_left,Program.merge,hi,if_true] using
      (picked_oscillation (P := P) (k := k) (A := P.surrogate Set.univ k) (θ := (P.pop k).θ) (a := a))
  | hybrid dead c =>
    change H2b (P.reducedLaw k) (P.surrogate dead k) (P.pop k).θ
      (fun x => eg (P.embed dead c k x.2 x.1.1 x.1.2) a)
    simpa only [eg,ha,dite_eq_left,Program.embed,hi,if_true] using
      (picked_oscillation (P := P) (k := k) (A := P.surrogate dead k) (θ := (P.pop k).θ) (a := a))

/-- Closedness under products and finite sums admits each structural seed test. -/
lemma seed_test_admitted (h : q.Valid P K) (hk : k < K)
    {F : Row k × Row L → ℝ} (hF : F ∈ SeedTest P k) : Measurable F ∧ q.Test P F := by
  have hP : Standing P K := by
    cases q with
    | restricted => exact h.1
    | hybrid dead c => exact h.standing
  have hμ := (reduced_probability_moments hP k hk.le).2
  have hn (a : ℕ) (ha : a ∈ insert k (P.same k)) : a ≤ k := by
    rcases mem_insert.1 ha with rfl|ha
    · exact le_rfl
    · exact (mem_retained_iff.1 ha).1.le
  have hu (a : ℕ) (ha : a ∈ P.opposite k) : a ≤ k := (mem_retained_iff.1 ha).1.le
  rcases hF with ⟨a,ha,b,hb,rfl⟩ | ⟨a,ha,b,hb,rfl⟩ | ⟨a,ha,b,hb,rfl⟩ | rfl
  · exact ⟨(measurable_inputAt_before hP hk a).mul (measurable_inputAt_before hP hk b),
      policy_test_mul hμ (lifted_input_admitted h hk a (hn _ ha)) (lifted_input_admitted h hk b (hn _ hb))⟩
  · exact ⟨(measurable_inputAt_before hP hk a).mul (measurable_inputAt_before hP hk b),
      policy_test_mul hμ (lifted_input_admitted h hk a (hu _ ha)) (lifted_input_admitted h hk b (hu _ hb))⟩
  · obtain ⟨hak,_,hap⟩ := (mem_retained_population hP hk).1 ha
    exact ⟨((measurable_eg k a).comp measurable_fst).mul (measurable_inputAt_before hP hk b),
      policy_test_mul hμ (positive_eg_admitted hak hap) (lifted_input_admitted h hk b (hn _ hb))⟩
  · have hM : Measurable (fun x : Row k × Row L => (∑ a ∈ P.opposite k, P.inputAt a x.1 x.2 ^ 2)^2) :=
      (Finset.measurable_sum _ fun a _ => (measurable_inputAt_before hP hk a).pow_const 2).pow_const 2
    have hS : q.Test P (fun x => ∑ a ∈ P.opposite k, P.inputAt a x.1 x.2 ^ 2) :=
      policy_test_sum _ fun a ha => by
        have hT := lifted_input_admitted h hk a (hu _ ha)
        simpa only [pow_two] using policy_test_mul hμ hT hT
    exact ⟨hM,by simpa only [Program.opposite,pow_two] using policy_test_mul hμ hS hS⟩

/-- Apply the terminal transfer at the current prefix to every admitted seed. -/
lemma feedback_seed_rates (h : q.Valid P K) (hk : k < K) (hs : q.Invariant P k) :
    SeedRates P q k := by
  intro F hF ε hε
  obtain ⟨hFm,hft⟩ := seed_test_admitted h hk hF
  cases q with
  | restricted => exact restricted_terminal_rate_before h hk.le hs hFm hft ε hε
  | hybrid dead c =>
    simpa only [StagePolicy.event,Set.preimage_univ,Set.univ_inter]
      using hybrid_terminal_rate_before h hk.le hs hFm hft ε hε

end TensorEngine.BorelFeedback
