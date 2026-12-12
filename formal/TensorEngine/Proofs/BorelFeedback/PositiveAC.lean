-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.PositiveEvent
import TensorEngine.Proofs.BorelFeedback.PopulationVolume
import TensorEngine.Proofs.BorelFeedback.PrefixEventTransport
import TensorEngine.Proofs.BorelFeedback.PositiveReindexMaps
import TensorEngine.Proofs.Programs.Measurable.CondLaw

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

private lemma previous_event_of_positive {n : ℕ} (hp : 0 < P.pivot k) {E : Fin n → Row (k+1)}
    (hE : P.resampled (initCol E) ∈ q.event P) : P.resampled E ∈ q.event P := by
  cases q with
  | hybrid dead c => trivial
  | restricted =>
    have he : initCol (P.resampled E) = P.resampled (initCol E) :=
      funext (resGen_init (mat := P.mat) (tr := P.tr) (X := P.X) E)
    rw [← he] at hE
    intro j hj hj₀
    have hjk : j < k := by
      by_contra! h
      have hEq : j = k := by omega
      exact hp.ne' (hEq ▸ hj₀)
    obtain ⟨c,hc⟩ := hE j hjk hj₀
    refine ⟨c, ?_⟩
    rw [← xin_init_eq (P.resampled E) j hjk.le, hc]
    apply Finset.sum_congr rfl
    intro a ha
    rw [xin_init_eq _ a ((mem_retained_iff.1 ha).1.trans hjk).le]

/-- On the structural event, conditional scalar Gaussian AC extends the reduced row support. -/
lemma positive_ac_step (h : q.Valid P K) (hk : k < K) (hp : 0 < P.pivot k)
    {s : RowSupport P q k} (T : PositivePrefix P q k) (hsub : ∀ n, T.event n ⊆ s.good n) :
    ∃ s' : RowSupport P q (k+1), ∀ n, s'.good n = initCol ⁻¹' T.event n := by
  have hP : Standing P K := by
    cases q with
    | restricted => exact h.1
    | hybrid dead c => exact h.standing
  let B (n : ℕ) := initCol ⁻¹' T.event n
  refine ⟨⟨B,fun n => (T.measurable n).preimage (measurable_initCol n k), ?_, ?_, ?_⟩, fun n => rfl⟩
  · exact fun n E hE => previous_event_of_positive hp (s.sub n (hsub n hE))
  · refine Rate.FastRate.mono ?_ (resRate_initCol T.high)
    intro n _
    exact measure_mono fun E hE => ⟨init_col_event_of_mem hE.1,hE.2⟩
  · intro n N hmN hN i
    let X : GenX.InMap := @clippedInput M L P K
    let μ := (Limits.weightLaw n k).prod (stdPi n)
    let e := positiveSplit P k hp
    let C := e.symm ⁻¹' N
    let u (j : Fin n) (E : Fin n → Row k) := pick (P.pos k) (P.resampled E j)
    have hX : GenX.Meas X := measurable_clippedInput hP
    have hR : GenX.resGen P.mat P.tr X (n := n) k = P.resampled :=
      resampled_clippedInput P K n k hk.le
    have hR' : GenX.resGen P.mat P.tr X (n := n) (k+1) = P.resampled :=
      resampled_clippedInput P K n (k+1) hk
    have hgood (E : Fin n → Row k) (hE : E ∈ T.event n) :
        GoodPrefix P.mat P.tr X (P.same k) (P.opposite k) E := by
      unfold GoodPrefix
      simp only [hR, X, xin_clippedInput P hk]
      exact T.basis n E hE
    have hXm : ∀ j ∈ P.same k, j < k ∧ cls P.mat P.tr j = cls P.mat P.tr k :=
      fun j hj => (mem_retained_iff.1 hj).imp_right And.left
    have hUm : ∀ j ∈ P.opposite k, j < k ∧ cls P.mat P.tr j = oppClass P.mat P.tr k :=
      fun j hj => (mem_retained_iff.1 hj).imp_right And.left
    have hu (j : Fin n) : Measurable (u j) :=
      (measurable_pick _).comp ((measurable_pi_apply j).comp (measurable_resampled_before hP n k hk.le))
    have hV : MeasurePreserving e := volume_preserving_positiveSplit hp
    have hCm : MeasurableSet C := hmN.preimage e.symm.measurable
    have hC0 : volume C = 0 := by
      change volume (e.symm ⁻¹' N) = 0
      rw [← Measure.map_apply e.symm.measurable hmN, (MeasurePreserving.symm e hV).map_eq]
      exact (reduced_law_equiv_volume hP (k+1) hk).2 hN
    have hnull : ∫⁻ w, gaussianReal 0 1 (Prod.mk w ⁻¹' C) ∂(P.reducedLaw k) = 0 := by
      rw [← Measure.prod_apply hCm]
      exact ((reduced_law_equiv_volume hP k hk.le).1.prod
        (gaussianReal_absolutelyContinuous 0 one_ne_zero)) hC0
    have hacμ : RestrictedAC μ (P.reducedLaw k) (Prod.fst ⁻¹' T.event n) fun j p => u j p.1 := by
      intro D hmD hD j
      have he : Prod.fst ⁻¹' T.event n ∩ (fun p : (Fin n → Row k) × Row n => u j p.1) ⁻¹' D =
          (T.event n ∩ u j ⁻¹' D) ×ˢ Set.univ := by ext p; simp
      rw [he]
      dsimp only [μ]
      rw [Measure.prod_prod, measure_mono_null ?_ (s.ac n D hmD hD j), zero_mul]
      exact Set.inter_subset_inter_left _ (hsub n)
    have hw := fun j => measurable_condWeight (mat := P.mat) (tr := P.tr) (k := k)
      (P.opposite k) hX (T.measurable n) j
    have hstep := restricted_ac_step (P := μ) (S := T.event n) (u := u)
      measurable_fst (T.measurable n) hu hacμ
      (a := fun j f => condMean P.mat P.tr X (P.same k) (P.opposite k) f j)
      (σ := fun j f => condScale P.mat P.tr X (P.opposite k) f j)
      (fun j => measurable_condMean (P.same k) (P.opposite k) hX j)
      (fun j => measurable_condScale (P.opposite k) hX j)
      (fun j f hf => mul_ne_zero (hgood f hf).2.2.2.2.1
        (Real.sqrt_pos.2 (sub_pos.2 ((hgood f hf).2.2.2.2.2 j))).ne')
      (fun j => measurable_unitFun (hw j))
      (fun j => (indep_unit_functional (Limits.weightLaw n k) (hw j) (sum_condWeight_sq hgood j)).1)
      (fun j => (indep_unit_functional (Limits.weightLaw n k) (hw j) (sum_condWeight_sq hgood j)).2)
      (measurable_const (a := (0:ℝ))) (one_ne_zero : (1:ℝ≥0) ≠ 0) hCm hnull i
    have hBorel : MeasurableSet (B n ∩ (fun E => pick (P.pos (k+1)) (P.resampled E i)) ⁻¹' N) :=
      ((T.measurable n).preimage (measurable_initCol n k)).inter
        (hmN.preimage ((measurable_pick _).comp ((measurable_pi_apply i).comp
          (measurable_resampled_before hP n (k+1) hk))))
    rw [weightLaw_eq_snocCol, Measure.map_apply (measurable_snocCol n k) hBorel]
    refine measure_mono_null (fun p hpE => ?_) hstep
    have hpS : p.1 ∈ T.event n := by
      rw [← initCol_snocCol p.1 p.2]
      exact hpE.1
    refine ⟨hpS, ?_⟩
    have hOut := resGen_succ_row (mat := P.mat) (tr := P.tr) (X := X) (snocCol p) i
    rw [initCol_snocCol, resGen_snocCol_good hXm hUm (p := p) hpS (hgood p.1 hpS) i, hR, hR'] at hOut
    have heq : e (pick (P.pos (k+1)) (P.resampled (snocCol p) i)) =
        (u i p.1, condMean P.mat P.tr X (P.same k) (P.opposite k) p.1 i +
          condScale P.mat P.tr X (P.opposite k) p.1 i *
            unitFun (condWeight P.mat P.tr X (P.opposite k) (T.event n) i) p) := by
      rw [hOut]
      simpa [e,u,Fin.init_snoc] using positiveSplit_pick hp
        (Fin.snoc (α := fun _ => ℝ) (P.resampled p.1 i)
          (condMean P.mat P.tr X (P.same k) (P.opposite k) p.1 i +
           condScale P.mat P.tr X (P.opposite k) p.1 i *
             unitFun (condWeight P.mat P.tr X (P.opposite k) (T.event n) i) p))
    change e.symm _ ∈ N
    rw [← heq, MeasurableEquiv.symm_apply_apply]
    exact hpE.2

end TensorEngine.BorelFeedback
