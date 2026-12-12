-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.ZeroStep
import TensorEngine.Proofs.BorelFeedback.PositiveReindexMaps
import TensorEngine.Proofs.BorelFeedback.ScalarPrefixCausality

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (mem_retained_iff resGen_init)

variable {M L K k : ℕ} {P : Program M L} {dead : Set ℕ} {c : Coefficients L}

private lemma initG {n : ℕ} (E : Fin n → Row (k+1)) (i : Fin n) :
    Fin.init (P.resampled E i) = P.resampled (initCol E) i :=
  resGen_init (mat := P.mat) (tr := P.tr) (X := P.X) E i

/-- A zero step preserves all old exact relations and reconstructs its new coordinate
    either by the live exact relation or as the newly provided dead value. -/
lemma hybrid_zero_rows_on_support (h : HybridHyp P K dead c) (hk : k < K)
    (hz : P.pivot k = 0)
    {s : RowSupport P (.hybrid dead c) k} (hc : s.Hybrid)
    (T : ZeroPrefix P (.hybrid dead c) k) (hsub : ∀ n, T.event n ⊆ s.good n)
    {s' : RowSupport P (.hybrid dead c) (k+1)}
    (he : ∀ n, s'.good n = initCol ⁻¹' T.event n ∩ P.resampled ⁻¹' (StagePolicy.hybrid dead c).event P) :
    ∀ n E, E ∈ s'.good n →
      let G := P.resampled E
      let t := P.evalScalars G
      (∀ i, G i = P.embed dead c (k+1) t (pick (P.pos (k+1)) (G i)) (pick (P.deadAt dead (k+1)) (G i))) ∧
      ∀ j < k+1, P.pivot j = 0 → j ∉ dead →
        GenX.xin P.X G j = ∑ a ∈ P.same j, c j t a • GenX.xin P.X G a := by
  classical
  intro n E hE
  have hE₀ : initCol E ∈ T.event n := ((he n) ▸ hE).1
  have hOld := hsub n hE₀
  obtain ⟨hRows,hExact⟩ := hc.1 n (initCol E) hOld
  let G := P.resampled E
  let G₀ := P.resampled (initCol E)
  let t := P.evalScalars G
  let t₀ := P.evalScalars G₀
  have hInit : initCol G = G₀ := funext (initG (P := P) E)
  have hcoef (j : ℕ) (hj : j ≤ k) : c j t = c j t₀ := by
    apply h.causal j (hj.trans_lt hk)
    intro i hi
    change P.evalScalars G i = P.evalScalars G₀ i
    rw [← hInit]
    exact (evalScalars_restrRow k.le_succ G i (hi.trans hj)).symm
  have hNewInput (hLive : k ∉ dead) : GenX.xin P.X G₀ k = ∑ j ∈ P.same k, c k t₀ j • GenX.xin P.X G₀ j :=
    T.exactInput hLive n (initCol E) hE₀
  refine ⟨?_,?_⟩
  · intro i
    let w := G i
    let v := G₀ i
    have hinit : Fin.init w = v := initG (P := P) E i
    have hpos : P.positiveForgetCLM k (pick (P.pos (k+1)) w) = pick (P.pos k) v := by
      rw [positiveForgetCLM_pick,hinit]
    have hOldRow := hRows i
    funext j
    by_cases hP : j ∈ P.pos (k+1)
    · simp only [Program.embed,hP,if_true]
      exact (picked_pick_of_mem _ _ _ hP).symm
    · by_cases hD : j ∈ P.deadAt dead (k+1)
      · simp only [Program.embed,hP,hD,if_false,if_true]
        exact (picked_pick_of_mem _ _ _ hD).symm
      · by_cases hj : j.val < k
        · let j₀ : Fin k := ⟨j.val,hj⟩
          have hP₀ : j₀ ∉ P.pos k := by simpa [Program.pos,j₀] using hP
          have hD₀ : j₀ ∉ P.deadAt dead k := by simpa [Program.deadAt,Program.zeros,j₀] using hD
          have ho := congrFun hOldRow j₀
          simp only [Program.embed,hP₀,hD₀,if_false] at ho
          simp only [Program.embed,hP,hD,if_false]
          have hv : w j = v j₀ := by
            rw [← hinit]
            exact congrArg w (Fin.ext rfl)
          change v j₀ = ∑ a ∈ P.same j.val, c j.val t₀ a * picked (P.pos k) (pick (P.pos k) v) a at ho
          change w j = ∑ a ∈ P.same j.val, c j.val t a * picked (P.pos (k+1)) (pick (P.pos (k+1)) w) a
          rw [hv,ho,← hcoef j.val hj.le]
          apply sum_congr rfl
          intro a ha
          rw [← hpos,picked_positiveForget _ _ _ a ((mem_retained_iff.1 ha).1.trans hj)]
        · have hJ : j = Fin.last k := Fin.ext (by rw [Fin.val_last]; have := j.isLt; omega)
          have hLive : k ∉ dead := fun h => hD (by simp [Program.deadAt,Program.zeros,hz,hJ,h])
          have hOutput := resampled_zero_col E (hNewInput hLive) i
          change w (Fin.last k) = _ at hOutput
          simp only [Program.embed,hP,hD,if_false]
          change w j = ∑ a ∈ P.same j.val, c j.val t a * picked (P.pos (k+1)) (pick (P.pos (k+1)) w) a
          rw [hJ,hOutput,Fin.val_last,hcoef k le_rfl]
          apply sum_congr rfl
          intro a ha
          obtain ⟨hak,_,hpa⟩ := (mem_retained_population h.standing hk).1 ha
          let a₀ : Fin k := ⟨a,hak⟩
          have hm : a₀ ∈ P.pos k := Finset.mem_filter.2 ⟨mem_univ _,hpa⟩
          rw [← picked_positiveForget _ _ _ a hak,hpos,picked_pick_of_mem _ _ a₀ hm]
          simp [eg,hak,v,G₀,a₀]
  · intro j hj hj₀ hdead
    have hJ := Nat.le_of_lt_succ hj
    rw [← xin_init_eq G j hJ,hInit]
    have heq : GenX.xin P.X G₀ j = ∑ a ∈ P.same j, c j t₀ a • GenX.xin P.X G₀ a := by
      rcases hJ.lt_or_eq with hj | rfl
      · exact hExact j hj hj₀ hdead
      · exact hNewInput hdead
    rw [heq,← hcoef j hJ]
    apply sum_congr rfl
    intro a ha
    change c j t a • GenX.xin P.X G₀ a = c j t a • GenX.xin P.X G a
    rw [← hInit,xin_init_eq G a ((mem_retained_iff.1 ha).1.trans_le hJ).le]

/-- The live zero branch replays the exact input relation and keeps the dead defect unchanged. -/
lemma hybrid_live_zero_reconstruction (h : HybridHyp P K dead c) (hk : k < K)
    (hz : P.pivot k = 0) (hLive : k ∉ dead)
    {s : RowSupport P (.hybrid dead c) k} (hc : s.Hybrid)
    (T : ZeroPrefix P (.hybrid dead c) k) (hsub : ∀ n, T.event n ⊆ s.good n)
    {s' : RowSupport P (.hybrid dead c) (k+1)}
    (he : ∀ n, s'.good n = initCol ⁻¹' T.event n ∩ P.resampled ⁻¹' (StagePolicy.hybrid dead c).event P) :
    s'.Hybrid := by
  classical
  have hLast : Fin.last k ∉ P.deadAt dead (k+1) := by
    simpa [Program.deadAt,Program.zeros,hz] using hLive
  refine ⟨hybrid_zero_rows_on_support h hk hz hc T hsub he,?_⟩
  · intro p hp ε hε
    apply Rate.FastRate.mono _ (resRate_initCol (hc.2 p hp ε hε))
    intro n _
    apply measure_mono
    intro E hE
    have heq (i : Fin n) :
        ‖pick (P.deadAt dead (k+1)) (P.resampled E i) -
            P.surrogate dead (k+1) (pick (P.pos (k+1)) (P.resampled E i))‖ =
          ‖pick (P.deadAt dead k) (P.resampled (initCol E) i) -
            P.surrogate dead k (pick (P.pos k) (P.resampled (initCol E) i))‖ := by
      rw [← surrogate_append_commute_of_last_not_mem hLast,positiveForgetCLM_pick,initG]
      rw [← deadReplayCLM_pick_of_last_not_mem hLast,initG,← map_sub,norm_deadReplayCLM_of_last_not_mem hLast]
    change ε ≤ avg (fun i => ‖pick (P.deadAt dead k) (P.resampled (initCol E) i) -
      P.surrogate dead k (pick (P.pos k) (P.resampled (initCol E) i))‖^(2*p))
    change ε ≤ avg (fun i => ‖pick (P.deadAt dead (k+1)) (P.resampled E i) -
      P.surrogate dead (k+1) (pick (P.pos (k+1)) (P.resampled E i))‖^(2*p)) at hE
    simpa only [heq] using hE

end TensorEngine.BorelFeedback
