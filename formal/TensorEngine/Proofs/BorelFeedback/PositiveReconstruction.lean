-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.PositiveEvent
import TensorEngine.Proofs.BorelFeedback.PositiveReindexMaps
import TensorEngine.Proofs.BorelFeedback.PrefixEventTransport
import TensorEngine.Proofs.BorelFeedback.ScalarPrefixCausality

open Finset MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (mem_retained_iff resGen_init)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

private lemma resampled_init_row {n : ℕ} (E : Fin n → Row (k+1)) (i : Fin n) :
    Fin.init (P.resampled E i) = P.resampled (initCol E) i :=
  resGen_init (mat := P.mat) (tr := P.tr) (X := P.X) E i

private lemma scalar_prefix_of_resampled {n : ℕ} (E : Fin n → Row (k+1))
    (j : Fin L) (hj : P.time j ≤ k) :
    P.evalScalars (P.resampled (initCol E)) j = P.evalScalars (P.resampled E) j := by
  have he : initCol (P.resampled E) = P.resampled (initCol E) := funext (resampled_init_row E)
  rw [← he]
  exact evalScalars_restrRow k.le_succ (P.resampled E) j hj

/-- Old zero-coordinate reconstructions and dead-coordinate errors are unchanged by a positive pivot. -/
lemma positive_reconstruction (h : q.Valid P K) (hk : k < K) (hp : 0 < P.pivot k)
    {s : RowSupport P q k} (hc : q.Reconstruction P k s) (T : PositivePrefix P q k)
    (hsub : ∀ n, T.event n ⊆ s.good n) {s' : RowSupport P q (k+1)}
    (he : ∀ n, s'.good n = initCol ⁻¹' T.event n) : q.Reconstruction P (k+1) s' := by
  classical
  cases q with
  | restricted =>
    obtain ⟨A,hAm,hA,hAr⟩ := hc
    let C := P.positiveForgetCLM k
    let D := P.deadReplayCLM Set.univ k
    let A' (n : ℕ) (E : Fin n → Row k) :=
      D.comp ((A n (fun j => GenX.restrRow (Nat.sub_le k 1) (E j))).comp C)
    have hA' (n : ℕ) (E : Fin n → Row (k+1)) :
        A' n (fun j => GenX.restrRow (Nat.sub_le (k+1) 1) (E j)) =
          D.comp ((A n (fun j => GenX.restrRow (Nat.sub_le k 1) (initCol E j))).comp C) := rfl
    refine ⟨A',?_,?_,?_⟩
    · intro n
      have hf : Measurable fun E : Fin n → Row k =>
          A n (fun j => GenX.restrRow (Nat.sub_le k 1) (E j)) :=
        (hAm n).comp (measurable_pi_iff.2 fun j =>
          (GenX.measurable_restrRow (Nat.sub_le k 1)).comp (measurable_pi_apply j))
      refine ((continuous_const.clm_comp (continuous_id.clm_comp continuous_const)).measurable.comp hf)
    · intro n E hE i
      have hOld := hsub n ((he n) ▸ hE)
      have ho := hA n (initCol E) hOld i
      let w := P.resampled E i
      let v := P.resampled (initCol E) i
      let Aold := A n (fun j => GenX.restrRow (Nat.sub_le k 1) (initCol E j))
      have hinit : Fin.init w = v := resampled_init_row E i
      have hDpick : D (pick (P.deadAt Set.univ k) v) = pick (P.deadAt Set.univ (k+1)) w := by
        rw [← hinit]
        exact deadReplayCLM_pick hp Set.univ w
      have hu : C (pick (P.pos (k+1)) w) = pick (P.pos k) v := by
        rw [positiveForgetCLM_pick, hinit]
      have hv : pick (P.deadAt Set.univ k) v = Aold (pick (P.pos k) v) := by
        have h := congrArg (pick (P.deadAt Set.univ k)) ho
        rwa [pick_merge_dead] at h
      change w = P.merge (k+1) (pick (P.pos (k+1)) w) _
      rw [hA']
      change w = P.merge (k+1) (pick (P.pos (k+1)) w) (D (Aold (C (pick (P.pos (k+1)) w))))
      rw [hu, ← hv, hDpick]
      exact (merge_picks P (k+1) w).symm
    · intro ε hε
      apply Rate.FastRate.mono _ (resRate_initCol (hAr ε hε))
      intro n _
      apply measure_mono
      intro E hE
      refine ⟨init_col_event_of_mem (q := .restricted) hE.1, ?_⟩
      have hp' : (P.surrogate Set.univ (k+1)) = D.comp ((P.surrogate Set.univ k).comp C) := by
        ext u i
        exact congrFun (surrogate_positive_commute hp Set.univ u).symm i
      let Aold := A n (fun j => GenX.restrRow (Nat.sub_le k 1) (initCol E j))
      have hdiff : (D.comp (Aold.comp C)) - (D.comp ((P.surrogate Set.univ k).comp C)) =
          D.comp ((Aold-P.surrogate Set.univ k).comp C) := by
        ext u i
        simp
      have h := hE.2
      change ε ≤ ‖A' n (fun j => GenX.restrRow (Nat.sub_le (k+1) 1) (E j)) -
        (P.surrogate Set.univ (k+1))‖ at h
      rw [hA',hp',hdiff] at h
      exact h.trans (replay_comp_norm_le _)
  | hybrid dead c =>
    refine ⟨?_,?_⟩
    · intro n E hE
      have hOld := hsub n ((he n) ▸ hE)
      obtain ⟨hRows,hExact⟩ := hc.1 n (initCol E) hOld
      let G := P.resampled E
      let G₀ := P.resampled (initCol E)
      let t := P.evalScalars G
      let t₀ := P.evalScalars G₀
      have hcoef (j : ℕ) (hj : j < k) : c j t = c j t₀ :=
        h.causal j (hj.trans hk) _ _ (fun i hi => (scalar_prefix_of_resampled E i (hi.trans hj.le)).symm)
      refine ⟨?_,?_⟩
      · intro i
        let w := G i
        let v := G₀ i
        have hinit : Fin.init w = v := resampled_init_row E i
        have hpos : P.positiveForgetCLM k (pick (P.pos (k+1)) w) = pick (P.pos k) v := by
          rw [positiveForgetCLM_pick, hinit]
        have hOldRow := hRows i
        funext j
        by_cases hP : j ∈ P.pos (k+1)
        · simp only [Program.embed,hP,if_true]
          exact (picked_pick_of_mem _ _ _ hP).symm
        · by_cases hD : j ∈ P.deadAt dead (k+1)
          · simp only [Program.embed,hP,hD,if_false,if_true]
            exact (picked_pick_of_mem _ _ _ hD).symm
          · have hj : j.val < k := by
              by_contra! h
              have hEq : j.val = k := by have := j.isLt; omega
              exact hP (Finset.mem_filter.2 ⟨Finset.mem_univ _,hEq.symm ▸ hp⟩)
            let j₀ : Fin k := ⟨j.val,hj⟩
            have hP₀ : j₀ ∉ P.pos k := by simpa [Program.pos,j₀] using hP
            have hD₀ : j₀ ∉ P.deadAt dead k := by simpa [Program.deadAt,Program.zeros,j₀] using hD
            have ho := congrFun hOldRow j₀
            simp only [Program.embed,hP₀,hD₀,if_false] at ho
            simp only [Program.embed,hP,hD,if_false]
            have hv : w j = v j₀ := by
              rw [← hinit]
              exact congrArg w (Fin.ext rfl)
            change v j₀ = ∑ b ∈ P.same j.val, c j.val t₀ b * picked (P.pos k) (pick (P.pos k) v) b at ho
            change w j = ∑ b ∈ P.same j.val, c j.val t b * picked (P.pos (k+1)) (pick (P.pos (k+1)) w) b
            rw [hv,ho,← hcoef j.val hj]
            apply sum_congr rfl
            intro b hb
            rw [← hpos,picked_positiveForget _ _ _ b ((mem_retained_iff.1 hb).1.trans hj)]
      · intro j hj hz hdead
        have hj' : j < k := by by_contra! heq; exact hp.ne' ((show j = k by omega) ▸ hz)
        have hInit : initCol G = G₀ := funext (resampled_init_row E)
        rw [← xin_init_eq G j hj'.le, hInit, hExact j hj' hz hdead, ← hcoef j hj']
        apply sum_congr rfl
        intro a ha
        change c j t a • GenX.xin P.X G₀ a = c j t a • GenX.xin P.X G a
        rw [← hInit, xin_init_eq G a ((mem_retained_iff.1 ha).1.trans hj').le]
    · intro p hp₀ ε hε
      apply Rate.FastRate.mono _ (resRate_initCol (hc.2 p hp₀ ε hε))
      intro n _
      apply measure_mono
      intro E hE
      have heq (i : Fin n) :
          ‖pick (P.deadAt dead (k+1)) (P.resampled E i) -
            P.surrogate dead (k+1) (pick (P.pos (k+1)) (P.resampled E i))‖ =
          ‖pick (P.deadAt dead k) (P.resampled (initCol E) i) -
            P.surrogate dead k (pick (P.pos k) (P.resampled (initCol E) i))‖ := by
        rw [← surrogate_positive_commute hp dead,positiveForgetCLM_pick,resampled_init_row]
        rw [← deadReplayCLM_pick hp dead, resampled_init_row, ← map_sub,norm_deadReplayCLM hp]
      change ε ≤ avg (fun i => ‖pick (P.deadAt dead k) (P.resampled (initCol E) i) -
        P.surrogate dead k (pick (P.pos k) (P.resampled (initCol E) i))‖^(2*p))
      change ε ≤ avg (fun i => ‖pick (P.deadAt dead (k+1)) (P.resampled E i) -
        P.surrogate dead (k+1) (pick (P.pos (k+1)) (P.resampled E i))‖^(2*p)) at hE
      simpa only [heq] using hE

end TensorEngine.BorelFeedback
