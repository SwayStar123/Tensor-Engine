-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.ZeroStep
import TensorEngine.Proofs.BorelFeedback.ZeroAppendMap
import TensorEngine.Proofs.BorelFeedback.RegressionCutoff

open Finset MeasureTheory
open scoped ENNReal Matrix

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable

variable {M L K k : ℕ} {P : Program M L}

private lemma cReg_eq_comb {n : ℕ} (x : ℕ → Row n) (S : Finset ℕ) (hS : IsUnit (gramOn x S).det)
    (a : ℕ) (c : ℕ → ℝ) (he : x a = ∑ j ∈ S, c j • x j) :
    ∀ j ∈ S, cReg x S a j = c j := by
  classical
  let A := gramOn x S
  have hEq : A *ᵥ (fun j : S => c j) = fun j : S => ip (x j) (x a) := by
    funext i
    change (∑ j : S, ip (x i.val) (x j.val)*c j.val) = ip (x i.val) (x a)
    rw [Finset.sum_coe_sort S (fun j => ip (x i.val) (x j)*c j),he,ip_sum_right]
    apply Finset.sum_congr rfl
    intro j _
    rw [ip_smul_right,mul_comm]
  have hc := congrArg (fun v => A⁻¹ *ᵥ v) hEq
  rw [Matrix.mulVec_mulVec,Matrix.nonsing_inv_mul _ hS,Matrix.one_mulVec] at hc
  intro j hj
  simpa only [cReg,solveOn,solveMat,dite_eq_left hj] using (congrFun hc ⟨j,hj⟩).symm

lemma cReg_measurable_prefix (h : Standing P K) (hk : k < K) (n a : ℕ) :
    Measurable (fun E : Fin n → Row k => cReg (GenX.xin P.X (P.resampled E)) (P.same k) k a) := by
  have hRes := measurable_resampled_before h n k hk.le
  have hClip := measurable_clippedInput h
  have hm (j : ℕ) : Measurable (fun E : Fin n → Row k => GenX.xin P.X (P.resampled E) j) := by
    simp_rw [← xin_clippedInput P hk]
    exact GenX.measurable_xin_of hClip hRes j
  exact measurable_solveOn hm (fun j => measurable_ip (hm j) (hm k)) _ _

/-- The same-class empirical zero coefficient approaches its fixed population coefficient. -/
lemma cReg_error_rate {q : StagePolicy L} (h : Standing P K) (hk : k < K) (hseed : SeedRates P q k) :
    ∀ ε > 0, resRate (k := k) fun n => (P.resampled ⁻¹' q.event P) ∩ {E |
      ε ≤ ∑ j ∈ P.same k, |cReg (GenX.xin P.X (P.resampled E)) (P.same k) k j-P.coef k j|} := by
  intro ε hε
  let B := ((P.same k).card:ℝ)+1
  let r := ε/B
  have hB : 0 < B := by dsimp [B]; positivity
  have hr : 0 < r := div_pos hε hB
  obtain ⟨S, hS, hSr, hreg⟩ := feedback_regression_cutoff h hk hseed r hr
  apply Rate.FastRate.mono _ hSr
  intro n _
  apply measure_mono
  intro E hE
  refine ⟨hE.1, ?_⟩
  intro hGood
  have hReg := (hreg n E hGood).1
  have hnorm :
      ‖regCoefN P.mat P.tr 1 P.freeze (P.pop k).law P.X 1 E -
        coefF P.mat P.tr 1 P.freeze (P.pop k).law (popGram 1 P.freeze (P.pop k).law)
          (crossGram 1 P.freeze (P.pop k).law)‖ < r := by
    simpa only [dist_eq_norm] using hReg
  have hc (j : ℕ) (hj : j ∈ P.same k) :
      |cReg (GenX.xin P.X (P.resampled E)) (P.same k) k j-P.coef k j| ≤ r := by
    have h := (PiLp.norm_apply_le _ (Sum.inl ⟨j,hj⟩)).trans hnorm.le
    simpa only [PiLp.sub_apply,regCoefN,coefF,regCoef,PiLp.toLp_apply,Sum.elim_inl,Real.norm_eq_abs,Program.same,
      Program.coef,cStar,cReg,solveOn,Program.resampled] using h
  have hsum : (∑ j ∈ P.same k, |cReg (GenX.xin P.X (P.resampled E)) (P.same k) k j-P.coef k j|) ≤
      ((P.same k).card:ℝ)*r :=
    (Finset.sum_le_sum (s := P.same k) fun j hj => hc j hj).trans_eq (by rw [sum_const,nsmul_eq_mul])
  have hlt : ((P.same k).card:ℝ)*r < ε := by
    change ((P.same k).card:ℝ)*(ε/B) < ε
    rw [← mul_div_assoc]
    apply (div_lt_iff₀ hB).2
    dsimp only [B]
    nlinarith
  exact (not_le_of_gt (hsum.trans_lt hlt)) hE.2

/-- At a restricted zero pivot, the new singular coordinate is the retained regression
    from the earlier prefix, while the old measurable embedding is replayed. -/
lemma restricted_zero_reconstruction (h : (StagePolicy.restricted (L := L)).Valid P K)
    (hk : k < K) (hz : P.pivot k = 0)
    (hseed : SeedRates P (StagePolicy.restricted (L := L)) k)
    {s : RowSupport P (StagePolicy.restricted (L := L)) k} (hc : s.Restricted)
    (T : ZeroPrefix P (StagePolicy.restricted (L := L)) k) (hsub : ∀ n, T.event n ⊆ s.good n)
    {s' : RowSupport P (StagePolicy.restricted (L := L)) (k+1)}
    (he : ∀ n, s'.good n = initCol ⁻¹' T.event n ∩ P.resampled ⁻¹' P.rankEvent) :
    s'.Restricted := by
  classical
  obtain ⟨A,hAm,hA,hAr⟩ := hc
  have hm : Fin.last k ∈ P.deadAt Set.univ (k+1) := by simp [Program.deadAt,Program.zeros,hz]
  let Aold (n : ℕ) (E : Fin n → Row k) := A n (fun i => GenX.restrRow (Nat.sub_le k 1) (E i))
  let b (n : ℕ) (E : Fin n → Row k) := cReg (GenX.xin P.X (P.resampled E)) (P.same k) k
  let A' (n : ℕ) (E : Fin n → Row k) := zeroAppendMap P Set.univ k hm (Aold n E) (b n E)
  have hA' (n : ℕ) (E : Fin n → Row (k+1)) :
      A' n (fun i => GenX.restrRow (Nat.sub_le (k+1) 1) (E i)) = A' n (initCol E) := rfl
  refine ⟨A',?_ ,?_ ,?_⟩
  · intro n
    have hAold : Measurable (Aold n) := (hAm n).comp
      (measurable_pi_iff.2 fun j => (GenX.measurable_restrRow (Nat.sub_le k 1)).comp (measurable_pi_apply j))
    have hcoeff (a : ℕ) : Measurable (fun E => b n E a) := cReg_measurable_prefix h.1 hk n a
    exact (((continuous_const.clm_comp (continuous_id.clm_comp continuous_const)).measurable.comp hAold).add
      (Finset.measurable_sum _ fun a _ => (hcoeff a).smul measurable_const))
  · intro n E hE i
    have hGood : E ∈ initCol ⁻¹' T.event n ∩ P.resampled ⁻¹' P.rankEvent := he n ▸ hE
    have hsE := hsub n hGood.1
    let G := P.resampled E
    let G₀ := P.resampled (initCol E)
    let u := pick (P.pos (k+1)) (G i)
    have hinit : initCol G = G₀ :=
      funext (resGen_init (mat := P.mat) (tr := P.tr) (X := P.X) E)
    have hrow : Fin.init (G i) = G₀ i := congrFun hinit i
    have hp : P.positiveForgetCLM k u = pick (P.pos k) (G₀ i) := by
      rw [positiveForgetCLM_pick,hrow]
    have hOld := hA n (initCol E) hsE i
    have hOldZ : pick (P.deadAt Set.univ k) (G₀ i) = Aold n (initCol E) (pick (P.pos k) (G₀ i)) := by
      have he := congrArg (pick (P.deadAt Set.univ k)) hOld
      rwa [pick_merge_dead] at he
    obtain ⟨a,ha⟩ := hGood.2 k (Nat.lt_succ_self _) hz
    have hRel : GenX.xin P.X G₀ k = ∑ j ∈ P.same k, a j • GenX.xin P.X G₀ j := by
      rw [← hinit,xin_init_eq G k le_rfl,ha]
      apply Finset.sum_congr rfl
      intro j hj
      rw [xin_init_eq G j (mem_retained_iff.1 hj).1.le]
    have hcs := cReg_eq_comb (GenX.xin P.X G₀) (P.same k) (T.gram n (initCol E) hGood.1).1 k a hRel
    have hLast := resampled_zero_col E hRel i
    have hDead : A' n (initCol E) u = pick (P.deadAt Set.univ (k+1)) (G i) := by
      funext j
      let z := (Fintype.equivFin ↑(P.deadAt Set.univ (k+1))).symm j
      by_cases hj : j = Fintype.equivFin ↑(P.deadAt Set.univ (k+1)) ⟨Fin.last k,hm⟩
      · subst j
        change zeroAppendMap P Set.univ k hm _ _ _ _ = _
        rw [zeroAppendMap_last]
        simp only [pick,Equiv.symm_apply_apply]
        change G i (Fin.last k) = _ at hLast
        rw [hLast]
        apply Finset.sum_congr rfl
        intro a ha
        have he := (mem_retained_population h.1 hk).1 ha
        let ia : Fin k := ⟨a,he.1⟩
        have ha' : ia ∈ P.pos k := mem_filter.2 ⟨mem_univ _,he.2.2⟩
        have hba : b n (initCol E) a = _ := hcs a ha
        rw [hba,← picked_positiveForget _ _ _ a he.1,hp,picked_pick_of_mem _ _ ia ha']
        simp [G₀,eg,he.1,ia]
      · have hlt : z.val.val < k := by
          by_contra! hh
          have hEq : z.val = Fin.last k := Fin.ext (by rw [Fin.val_last]; have := z.val.isLt; omega)
          apply hj
          rw [← show Fintype.equivFin ↑(P.deadAt Set.univ (k+1)) z = j by simp [z]]
          exact congrArg (Fintype.equivFin ↑(P.deadAt Set.univ (k+1))) (Subtype.ext hEq)
        let z₀ : Fin k := ⟨z.val.val,hlt⟩
        have hzo : z₀ ∈ P.deadAt Set.univ k := by
          simpa [Program.deadAt,Program.zeros,z₀] using z.property
        change zeroAppendMap P Set.univ k hm _ _ _ _ = _
        rw [zeroAppendMap_old hm _ _ _ _ hj,hp,← hOldZ]
        change picked (P.deadAt Set.univ k) (pick (P.deadAt Set.univ k) (G₀ i)) z₀.val = G i z.val
        rw [picked_pick_of_mem _ _ z₀ hzo,← hrow]
        exact congrArg (G i) (Fin.ext rfl)
    change G i = P.merge (k+1) u (A' n _ u)
    rw [hA',hDead]
    exact (merge_picks P (k+1) (G i)).symm
  · intro ε hε
    have he₂ := half_pos hε
    have hOld := hAr (ε/2) he₂
    have hNew := cReg_error_rate (q := .restricted) h.1 hk hseed (ε/2) he₂
    apply Rate.FastRate.mono _ ((resRate_initCol hOld).add (resRate_initCol hNew))
    intro n _
    refine (measure_mono (t := (_ ∪ _) ) ?_).trans (measure_union_le _ _)
    intro E hE
    have hRank := init_col_event_of_mem (q := .restricted) hE.1
    by_contra H
    have ho : ‖Aold n (initCol E)-P.surrogate Set.univ k‖ < ε/2 :=
      lt_of_not_ge fun hh => H (Or.inl ⟨hRank,hh⟩)
    have hb : (∑ j ∈ P.same k, |b n (initCol E) j-P.coef k j|) < ε/2 :=
      lt_of_not_ge fun hh => H (Or.inr ⟨hRank,hh⟩)
    have heq : ε ≤ ‖A' n (initCol E)-P.surrogate Set.univ (k+1)‖ := by
      have hh : ε ≤ ‖A' n (fun i => GenX.restrRow (Nat.sub_le (k+1) 1) (E i)) -
          P.surrogate Set.univ (k+1)‖ := hE.2
      rw [hA'] at hh
      exact hh
    rw [← zeroAppendMap_surrogate hm] at heq
    have hUpper := zeroAppendMap_sub_norm_le hm (Aold n (initCol E)) (P.surrogate Set.univ k)
      (b n (initCol E)) (P.coef k)
    exact not_lt_of_ge heq (hUpper.trans_lt (by linarith))

end TensorEngine.BorelFeedback
