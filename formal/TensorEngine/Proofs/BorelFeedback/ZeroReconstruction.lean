import TensorEngine.Proofs.BorelFeedback.HybridReconstruction
import TensorEngine.Proofs.BorelFeedback.RestrictedZeroReconstruction
import TensorEngine.Proofs.BorelFeedback.DeadZeroMoment

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

/-- A new dead zero slot enlarges the defect norm by at most the last row error. -/
lemma norm_new_dead_defect_le (h : Standing P K) (hk : k < K)
    {dead : Set ℕ} (hz : P.pivot k = 0) (hDead : k ∈ dead)
    {n : ℕ} (E : Fin n → Row (k+1)) (i : Fin n) :
    let G := P.resampled E
    let G₀ := P.resampled (initCol E)
    let e₀ := pick (P.deadAt dead k) (G₀ i)-P.surrogate dead k (pick (P.pos k) (G₀ i))
    let e₁ := |G i (Fin.last k)-∑ j ∈ P.same k, P.coef k j * GenX.colOf G₀ j i|
    ‖pick (P.deadAt dead (k+1)) (G i)-P.surrogate dead (k+1) (pick (P.pos (k+1)) (G i))‖ ≤ max ‖e₀‖ e₁ := by
  classical
  intro G G₀ e₀ e₁
  let u := pick (P.pos (k+1)) (G i)
  let u₀ := pick (P.pos k) (G₀ i)
  have hinit : Fin.init (G i) = G₀ i := resGen_init (mat := P.mat) (tr := P.tr) (X := P.X) E i
  have hPos : P.positiveForgetCLM k u = u₀ := by rw [positiveForgetCLM_pick,hinit]
  refine (pi_norm_le_iff_of_nonneg ((norm_nonneg _).trans (le_max_left _ _))).2 fun i' => ?_
  let j := (Fintype.equivFin ↑(P.deadAt dead (k+1))).symm i'
  have hSu : P.surrogate dead (k+1) u i' =
      ∑ a ∈ P.same j.val.val, P.coef j.val.val a * picked (P.pos (k+1)) u a := by
    have h := surrogate_picked_eq_sum P dead (k+1) u j.val j.property
    simpa [j,picked,j.val.isLt,j.property] using h
  change ‖G i j.val - P.surrogate dead (k+1) u i'‖ ≤ _
  rw [hSu,Real.norm_eq_abs]
  by_cases hj : j.val.val < k
  · let j₀ : Fin k := ⟨j.val.val,hj⟩
    have hd₀ : j₀ ∈ P.deadAt dead k := by simpa [j₀,Program.deadAt,Program.zeros] using j.property
    let i₀ := Fintype.equivFin ↑(P.deadAt dead k) ⟨j₀,hd₀⟩
    have heq : G i j.val = G₀ i j₀ := by rw [← hinit]; exact congrArg (G i) (Fin.ext rfl)
    have hSurStar : (∑ a ∈ P.same j.val.val, P.coef j.val.val a * picked (P.pos (k+1)) u a) =
        P.surrogate dead k u₀ i₀ := by
      have h := surrogate_picked_eq_sum P dead k u₀ j₀ hd₀
      have hh : P.surrogate dead k u₀ i₀ =
          ∑ a ∈ P.same j₀.val, P.coef j₀.val a * picked (P.pos k) u₀ a := by
        simpa [picked,j₀,i₀,hd₀,j₀.isLt] using h
      rw [hh,← hPos]
      apply Finset.sum_congr rfl
      intro a ha
      rw [picked_positiveForget _ _ _ a ((mem_retained_iff.1 ha).1.trans hj)]
    rw [heq,hSurStar]
    exact (by simpa [i₀,e₀,pick,Real.norm_eq_abs,Pi.sub_apply] using
      norm_le_pi_norm e₀ i₀ : |G₀ i j₀ - P.surrogate dead k u₀ i₀| ≤ ‖e₀‖).trans (le_max_left _ _)
  · have hJ : j.val = Fin.last k := Fin.ext (by rw [Fin.val_last]; have := j.val.isLt; omega)
    rw [hJ,Fin.val_last]
    have he : (∑ a ∈ P.same k, P.coef k a * picked (P.pos (k+1)) u a) =
        ∑ a ∈ P.same k, P.coef k a * GenX.colOf (P.resampled (initCol E)) a i := by
      apply sum_congr rfl
      intro a ha
      obtain ⟨hak,_,hp⟩ := (mem_retained_population h hk).1 ha
      let j₀ : Fin k := ⟨a,hak⟩
      have hm : j₀ ∈ P.pos k := by simp [Program.pos,j₀,hp]
      rw [← picked_positiveForget _ _ _ a hak,hPos,picked_pick_of_mem _ _ _ hm]
      simp [G₀,GenX.colOf,hak,j₀]
    rw [he]
    exact le_max_right _ _

/-- A newly declared dead output permits the raw row slot and adds one error term to the defect. -/
lemma hybrid_dead_zero_reconstruction (h : HybridHyp P K dead c) (hk : k < K)
    (hz : P.pivot k = 0) (hDead : k ∈ dead)
    (hs : (StagePolicy.hybrid dead c).Invariant P k) (hseed : SeedRates P (.hybrid dead c) k)
    {s : RowSupport P (.hybrid dead c) k} (hc : s.Hybrid)
    (T : ZeroPrefix P (.hybrid dead c) k) (hsub : ∀ n, T.event n ⊆ s.good n)
    {s' : RowSupport P (.hybrid dead c) (k+1)}
    (he : ∀ n, s'.good n = initCol ⁻¹' T.event n ∩ P.resampled ⁻¹' (StagePolicy.hybrid dead c).event P) :
    s'.Hybrid := by
  refine ⟨hybrid_rows_on_support h hk hc
    (fun n E hE => hsub n (((he n) ▸ hE).1)) (fun _ hl => (hl hDead).elim), ?_⟩
  intro p hp ε hε
  have h₁ := resRate_initCol (hc.2 p hp (ε/2) (half_pos hε))
  have h₂ := new_dead_zero_moment_rate h hk hz hs hseed hc T hsub p hp (ε/2) (half_pos hε)
  apply Rate.FastRate.mono _ (h₁.add h₂)
  intro n _
  refine (measure_mono (t := _ ∪ _) ?_).trans (measure_union_le _ _)
  intro E hE
  by_contra H
  let G := P.resampled E
  let G₀ := P.resampled (initCol E)
  let d₀ (i : Fin n) := ‖pick (P.deadAt dead k) (G₀ i)-P.surrogate dead k (pick (P.pos k) (G₀ i))‖
  let d₁ (i : Fin n) := |G i (Fin.last k)-∑ j ∈ P.same k, P.coef k j*GenX.colOf G₀ j i|
  have h₀ : avg (fun i => (d₀ i)^(2*p)) < ε/2 := lt_of_not_ge fun h => H (Or.inl h)
  have h₁ : avg (fun i => (d₁ i)^(2*p)) < ε/2 := lt_of_not_ge fun h => H (Or.inr h)
  have hUpper : avg (fun i => ‖pick (P.deadAt dead (k+1)) (G i) -
      P.surrogate dead (k+1) (pick (P.pos (k+1)) (G i))‖^(2*p)) < ε := by
    calc
      _ ≤ avg (fun i => (d₀ i)^(2*p)+(d₁ i)^(2*p)) := by
        apply winAvg_mono
        intro i _
        have hh := pow_le_pow_left₀ (norm_nonneg _) (norm_new_dead_defect_le h.standing hk hz hDead E i) (2*p)
        refine hh.trans ?_
        rcases le_total (d₀ i) (d₁ i) with h|h
        · rw [max_eq_right h]
          exact le_add_of_nonneg_left (by dsimp [d₀]; positivity)
        · rw [max_eq_left h]
          exact le_add_of_nonneg_right (by dsimp [d₁]; positivity)
      _ = avg (fun i => (d₀ i)^(2*p))+avg (fun i => (d₁ i)^(2*p)) := by
        simp [avg,winAvg_self,Finset.sum_add_distrib,mul_add]
      _ < ε := by linarith
  exact (not_lt_of_ge hE) hUpper

/-- Recover the policy-specific reconstruction after a zero pivot. -/
lemma zero_reconstruction_step (h : q.Valid P K) (hk : k < K) (hz : P.pivot k = 0)
    (hs : q.Invariant P k) (hseed : SeedRates P q k) {s : RowSupport P q k}
    (hc : q.Reconstruction P k s) (T : ZeroPrefix P q k) (hsub : ∀ n, T.event n ⊆ s.good n)
    {s' : RowSupport P q (k+1)}
    (he : ∀ n, s'.good n = initCol ⁻¹' T.event n ∩ P.resampled ⁻¹' q.event P) :
    q.Reconstruction P (k+1) s' := by
  classical
  cases q with
  | restricted => exact restricted_zero_reconstruction h hk hz hseed hc T hsub he
  | hybrid dead c =>
    by_cases hd : k ∈ dead
    · exact hybrid_dead_zero_reconstruction h hk hz hd hs hseed hc T hsub he
    · exact hybrid_reconstruction_of_last_not_mem h hk
        (by simpa [Program.deadAt, Program.zeros, hz] using hd) hc
        (fun n E hE => hsub n (((he n) ▸ hE).1))
        (fun _ hl n E hE => T.exactInput hl n (initCol E) (((he n) ▸ hE).1))

lemma feedback_zero_rows (h : q.Valid P K) (hk : k < K) (hz : P.pivot k = 0)
    (hs : q.Invariant P k) (hseed : SeedRates P q k) :
    ∃ s : RowSupport P q (k+1), q.Reconstruction P (k+1) s ∧ q.ReducedRates P (k+1) := by
  obtain ⟨s, hc⟩ := hs.1
  obtain ⟨T, hsub⟩ := zero_prefix_event h hk hz s hc hs.2.2 hseed
  obtain ⟨s', he⟩ := zero_support h hk hz T hsub
  exact ⟨s', zero_reconstruction_step h hk hz hs hseed hc T hsub he, zero_reduced_rates h hk hz hs⟩

end TensorEngine.BorelFeedback
