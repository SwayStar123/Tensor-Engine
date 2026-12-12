import TensorEngine.Proofs.BorelFeedback.HybridReconstruction
import TensorEngine.Proofs.BorelFeedback.PositiveEvent

open Finset MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (mem_retained_iff resGen_init)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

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
    exact hybrid_reconstruction_of_last_not_mem h hk (positive_last_not_dead hp) hc
      (fun n E hE => by
        rw [he n] at hE
        exact hsub n hE) (fun hz => (hp.ne' hz).elim)

end TensorEngine.BorelFeedback
