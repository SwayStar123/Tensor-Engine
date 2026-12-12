-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.ScalarBlock
import TensorEngine.Proofs.BorelFeedback.ScalarInstructions
import TensorEngine.Proofs.BorelFeedback.ScalarPrefixCausality
import TensorEngine.Proofs.BorelFeedback.PrefixEventTransport
import TensorEngine.Proofs.BorelFeedback.Terminal
import TensorEngine.Proofs.BorelFeedback.HybridTerminal

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

/-- Fill unreached scalar slots with their frozen values to transfer the next instruction. -/
private def partialParam (P : Program M L) {k n : ℕ} (j : ℕ) (E : Fin n → Row k) : Row L :=
  fun i => if i.val < j then P.evalScalars (P.resampled E) i else (P.pop k).θ i

private lemma partialParam_rate {j : ℕ} (h : ScalarPrefixRate P q k j) :
    ∀ ε > 0, resRate (k := k) fun n => (P.resampled ⁻¹' q.event P) ∩
      {E | ε ≤ ‖partialParam P j E-(P.pop k).θ‖} := by
  classical
  intro ε hε
  let S := (Finset.univ : Finset (Fin L)).filter fun i => i.val < j
  let B (i : Fin L) (n : ℕ) : Set (Fin n → Row k) := P.resampled ⁻¹' q.event P ∩
    {E | ε ≤ |P.evalScalars (P.resampled E) i-(P.pop k).θ i|}
  have hB (i : Fin L) (hi : i ∈ S) : resRate (B i) :=
    h i (Finset.mem_filter.1 hi).2 ε hε
  refine Rate.FastRate.mono ?_ (Rate.FastRate.finset_sum S hB)
  intro n _
  exact (measure_mono (t := ⋃ i ∈ S, B i n) (fun E hE => by
    by_contra H
    exact (not_lt_of_ge hE.2) ((pi_norm_lt_iff hε).2 fun i => by
      by_cases hi : i.val < j
      · have hn : |P.evalScalars (P.resampled E) i-(P.pop k).θ i| < ε := by
          exact lt_of_not_ge fun hh => H (Set.mem_iUnion₂.2 ⟨i,mem_filter.2 ⟨mem_univ _,hi⟩,hE.1,hh⟩)
        simpa [partialParam,hi,Pi.sub_apply,Real.norm_eq_abs] using hn
      · simp [partialParam,hi,Pi.sub_apply,hε]))).trans (measure_biUnion_finset_le _ _)

private lemma prior_partialParam {n k : ℕ} (i : Fin L) (E : Fin n → Row k) :
    prior i (partialParam P i.val E) = prior i (P.evalScalars (P.resampled E)) := by
  funext a
  simp [prior,partialParam,a.isLt]

private lemma norm_prior_sub_le (i : Fin L) (t s : Row L) : ‖prior i t-prior i s‖ ≤ ‖t-s‖ := by
  exact (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun a => norm_le_pi_norm (t-s) _

private lemma valid_standing_scalar (h : q.Valid P K) : Standing P K := by
  cases q with
  | restricted => exact h.1
  | hybrid dead c => exact h.standing

private lemma valid_integrands_scalar (h : q.Valid P K) :
    P.integrands K (fun _ F => q.Test P F) := by
  cases q with
  | restricted => exact h.2
  | hybrid dead c => exact h.integrands

private lemma shifted_moment_admitted {j : Fin L} (ht : P.time j = k)
    {ψ : Row (P.time j) × Row j.val → ℝ} (h : q.Test P (momentTest j ψ)) :
    q.Test P (fun x : Row k × Row L => ψ (GenX.restrRow ht.le x.1,prior j x.2)) := by
  subst k
  exact h

private lemma embed_params_eq {k : ℕ} {dead : Set ℕ} {c : Coefficients L}
    {t t' : Row L} (hc : ∀ a < k, c a t = c a t') :
    P.embed dead c k t = P.embed dead c k t' := by
  funext u v i
  simp only [Program.embed,hc i.val i.isLt]

set_option maxHeartbeats 1400000 in
/-- Transfer the next scalar using already controlled earlier scalars, without assuming the
    full successor scalar rate. Earlier exact reconstructions do not read the new block. -/
lemma scalar_instruction_step (h : q.Valid P K) (hk : k < K) (hs : q.Invariant P k)
    (s : RowSupport P q (k+1)) (hc : q.Reconstruction P (k+1) s) (hr : q.ReducedRates P (k+1))
    {j : ℕ} (hj : j < L) (hprev : ScalarPrefixRate P q (k+1) j) :
    ScalarPrefixRate P q (k+1) (j+1) := by
  intro i hi ε hε
  by_cases hi' : i.val < j
  · exact hprev i hi' ε hε
  have hij : i.val = j := by omega
  let Q (n : ℕ) : Set (Fin n → Row (k+1)) := P.resampled ⁻¹' q.event P
  by_cases htime : P.time i ≤ k
  · apply Rate.FastRate.mono _ (resRate_initCol (hs.2.2 ε hε))
    intro n _
    apply measure_mono
    intro E hE
    refine ⟨init_col_event_of_mem hE.1, ?_⟩
    have hInit : initCol (P.resampled E) = P.resampled (initCol E) :=
      funext (Programs.Measurable.resGen_init (mat := P.mat) (tr := P.tr) (X := P.X) E)
    have he : P.evalScalars (P.resampled (initCol E)) i = P.evalScalars (P.resampled E) i := by
      rw [← hInit]
      exact evalScalars_restrRow k.le_succ (P.resampled E) i htime
    have hp : (P.pop (k+1)).θ i = (P.pop k).θ i :=
      population_scalar_preserved P i htime k.le_succ
    have hcoord := norm_le_pi_norm (P.evalScalars (P.resampled (initCol E))-(P.pop k).θ) i
    rw [Pi.sub_apply,he,← hp,Real.norm_eq_abs] at hcoord
    exact hE.2.trans hcoord
  by_cases htime' : k+1 < P.time i
  · apply Rate.FastRate.mono _ Rate.FastRate.zero
    intro n _
    have hh : {E : Fin n → Row (k+1) | ε ≤
        |P.evalScalars (P.resampled E) i-(P.pop (k+1)).θ i|} = ∅ := by
      ext E
      simp [evalScalars_future_zero (P.resampled E) i htime',
        population_scalar_future_zero P i (k+1) htime',not_le_of_gt hε]
    simp [hh]
  have htime₀ : P.time i = k+1 := by omega
  have hP := valid_standing_scalar h
  have hPrev : ScalarPrefixRate P q (k+1) i.val := by simpa only [hij] using hprev
  have hSc := partialParam_rate hPrev
  have hEqs (n : ℕ) (E : Fin n → Row (k+1)) :=
    evalScalars_instruction (P.resampled E) i htime₀.le
  have hp := population_instruction i htime₀
  have hSM := hP.scalar i
  have hTests := (valid_integrands_scalar h).2 i
  generalize hInstr : P.scalar i = instr at hEqs hp hSM hTests
  cases instr with
  | map Φ =>
    have hCont : ContinuousAt Φ (prior i (P.pop (k+1)).θ) := by
      have h0 : ContinuousAt Φ (prior i (P.pop (P.time i)).θ) := hSM.2
      have hθ : (P.pop (P.time i)).θ = (P.pop (k+1)).θ :=
        congrArg (fun j => (P.pop j).θ) htime₀
      rw [← hθ]
      exact h0
    obtain ⟨δ,hδ,hδ'⟩ := Metric.continuousAt_iff.1 hCont ε hε
    apply Rate.FastRate.mono _ (hSc δ hδ)
    intro n _
    apply measure_mono
    intro E hE
    refine ⟨hE.1,?_⟩
    by_contra! H
    have ht : ‖partialParam P i.val E - (P.pop (k+1)).θ‖ < δ :=
      lt_of_not_ge (fun hn => H hn)
    have hPnorm := (norm_prior_sub_le i (partialParam P i.val E) (P.pop (k+1)).θ).trans_lt ht
    have hB := hδ' (by simpa only [dist_eq_norm] using hPnorm)
    have hdev : ε ≤ |P.evalScalars (P.resampled E) i-(P.pop (k+1)).θ i| := hE.2
    rw [hEqs n E,hp] at hdev
    exact not_lt_of_ge hdev (by simpa only [dist_eq_norm,Real.norm_eq_abs,prior_partialParam] using hB)
  | moment ψ =>
    let F (x : Row (k+1) × Row L) := ψ (GenX.restrRow htime₀.le x.1,prior i x.2)
    have hFm : Measurable F := hSM.1.comp
      (((GenX.measurable_restrRow htime₀.le).comp measurable_fst).prodMk
        (measurable_pi_iff.2 fun a => (measurable_pi_apply _).comp measurable_snd))
    have hF : q.Test P F := shifted_moment_admitted htime₀ hTests
    have hAvg (n : ℕ) (E : Fin n → Row (k+1)) :
        avg (fun a => F (P.resampled E a,partialParam P i.val E)) = P.evalScalars (P.resampled E) i := by
      rw [hEqs n E]
      simp only [F,prior_partialParam]
    have hCenter : P.center F = (P.pop (k+1)).θ i := hp.symm
    have hTransfer : ∀ ε > 0, resRate (k := k+1) fun n => Q n ∩ {E | ε ≤
        |avg (fun a => F (P.resampled E a,partialParam P i.val E)) - P.center F|} := by
      cases q with
      | restricted =>
        exact restricted_transfer_at h hk s hc hr (fun _ E => partialParam P i.val E) hSc hFm hF
      | hybrid dead c =>
        have ht (n : ℕ) (E : Fin n → Row (k+1)) (a : ℕ) (ha : a < k+1) :
            c a (P.evalScalars (P.resampled E)) = c a (partialParam P i.val E) := by
          apply h.causal a (ha.trans_le hk)
          intro j hj
          have hji : j < i := by
            by_contra! hbad
            have hh := P.ordered hbad
            omega
          simp [partialParam,show j.val < i.val from hji]
        have hRows (n : ℕ) (E : Fin n → Row (k+1)) (hE : E ∈ s.good n) :
            ∀ a, P.resampled E a = P.embed dead c (k+1) (partialParam P i.val E)
              (pick (P.pos (k+1)) (P.resampled E a)) (pick (P.deadAt dead (k+1)) (P.resampled E a)) := by
          intro a
          exact ((hc.1 n E hE).1 a).trans (congrFun (congrFun (embed_params_eq (ht n E)) _) _)
        have hRate := hybrid_transfer_at h hk s hc hr (fun _ E => partialParam P i.val E)
          (fun ε hε => by simpa only [StagePolicy.event,Set.preimage_univ,Set.univ_inter] using hSc ε hε)
          hRows hFm hF
        simpa only [Q,StagePolicy.event,Set.preimage_univ,Set.univ_inter] using hRate
    simpa only [Q,hAvg,hCenter] using hTransfer ε hε

lemma feedback_scalar_block (h : q.Valid P K) (hk : k < K) (hs : q.Invariant P k)
    (s : RowSupport P q (k+1)) (hc : q.Reconstruction P (k+1) s) (hr : q.ReducedRates P (k+1)) :
    q.ResampledScalars P (k+1) := by
  apply scalar_norm_rate
  suffices ∀ j ≤ L, ScalarPrefixRate P q (k+1) j from this L le_rfl
  intro j
  induction j with
  | zero =>
    intro _ i hi
    omega
  | succ j ih =>
    intro hj
    exact scalar_instruction_step h hk hs s hc hr hj (ih (Nat.le_of_lt hj))

end TensorEngine.BorelFeedback
