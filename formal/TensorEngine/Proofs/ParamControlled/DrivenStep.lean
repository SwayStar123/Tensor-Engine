import TensorEngine.Proofs.ParamControlled.DrivenTight

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {M l : ℕ} (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

/-- Finite-dimensional parameter convergence follows from the moment and external tails. -/
private lemma driven_params_close_of_moments (hΘ : ParamCvI ProbRate P Θ e.center) {a : ℕ}
    (h : ∀ b < a, CvI ProbRate (fun _ => P)
      (fun n ω => (e.atParam (Θ n ω)).moment a b n (W.weights n ω)) (e.limit.mstar b)) :
    ParamClose (fun _ => P) (drivenParams e W Θ a) ((fun b => e.limit.mstar b), e.center) := by
  have hm := CvI.norm_pi rateClosed_probRate fun b : Fin a => h b b.isLt
  intro ε hε
  refine rateClosed_probRate.mono (fun n => (measure_mono fun ω hω => ?_).trans (measure_union_le _ _))
    (rateClosed_probRate.add (hm ε hε) (hΘ ε hε))
  have heω : ε ≤ ‖drivenParams e W Θ a n ω - ((fun b : Fin a => e.limit.mstar b), e.center)‖ := hω
  rw [Prod.norm_def, le_max_iff] at heω
  simpa only [drivenParams, Prod.fst_sub, Prod.snd_sub, Set.mem_union, Set.mem_ofPred_eq, sub_zero,
    abs_of_nonneg (norm_nonneg _)] using heω

/-- Use the enlarged prefix in the mixed-growth split for the next moment. -/
lemma driven_grow_moments (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center)
    {a : ℕ} (ha : a < e.K) {S : Set ℕ} (h : DrivenStage e W Θ S a)
    (hc : RowsClose (fun _ => P) (fun n ω => (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω))
      (fun n ω => e.limit.frozenRows (a+1) n (W.weights n ω)))
    (ht : MaskedMomBdd (fun _ => P) S (fun n ω => (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω)))
    (hm : Admissible S 1 (e.ψ (a+1)) ((fun c => e.limit.mstar c), e.center) (e.limit.row (a+1))) :
    ∀ b ≤ a+1, CvI ProbRate (fun _ => P)
      (fun n ω => (e.atParam (Θ n ω)).moment (a+1) b n (W.weights n ω)) (e.limit.mstar b) := by
  have hprev (b : ℕ) (hb : b ≤ a) :
      CvI ProbRate (fun _ => P) (fun n ω => (e.atParam (Θ n ω)).moment (a+1) b n (W.weights n ω))
        (e.limit.mstar b) := by
    refine (h.1 b hb).congr fun n ω => ?_
    let p := e.atParam (Θ n ω)
    have hc := momF_restrict p.ψ (p.rows (a+1) n (W.weights n ω)) (Nat.le_succ a) b hb
    have hrows : (fun i (c : Fin a) => p.rows (a+1) n (W.weights n ω) i
        (Fin.castLE (Nat.le_succ a) c)) = p.rows a n (W.weights n ω) :=
      gvarsT_restrictD e.mat e.tr (xM e.σ p.φ p.ψ) (Nat.le_succ a) (W.weights n ω)
    rwa [hrows] at hc
  intro b hb
  rcases Nat.lt_succ_iff_lt_or_eq.mp (Nat.lt_succ_of_le hb) with hlt | rfl
  · exact hprev b (Nat.lt_succ_iff.mp hlt)
  let c : (Fin (a+1) → ℝ) × (Fin l → ℝ) := ((fun b => e.limit.mstar b), e.center)
  let f := e.ψ (a+1)
  let g := f c
  have hg : NonSmooth.PB g := by
    obtain ⟨δ, hδ, C, r, hC, hb⟩ := hm.1.growth
    refine ⟨hm.1.measurable.comp (measurable_const.prodMk measurable_id), C, r, hC, fun u => hb c u ?_⟩
    change ‖c - c‖ ≤ δ
    simpa only [sub_self, norm_zero] using hδ.le
  have hA := extLocal_freeze e he
  have hF := coupled_frozen_readout e W hA (frozen_readout e.limit hA ha)
  have hnear := driven_params_close_of_moments e W Θ hΘ
    (fun b hb => hprev b (Nat.lt_succ_iff.mp hb))
  have herr := goodBad_split_mixed (Or.inl rfl) hm hF (limit_row_integrable e ha hA) hnear hc ht
  let B (n : ℕ) (ω : Ω) := (∑ i, g (drivenFrozen e W (a+1) n ω i)) / n
  have hB : CvI ProbRate (fun _ => P) B (e.limit.mstar (a+1)) := by
    refine (hF g hg).congr_lim ?_
    unfold Spec.mstar momStar
    congr 1
    funext ξ
    have hmc : (fun b : Fin (a+1) => pg (e.limit.star (a+1)) 4 b b) =
        (fun b : Fin (a+1) => e.limit.mstar b) :=
      funext fun b => pg_star4_eq e.mat e.tr e.σ e.limit.φ e.limit.ψ b.isLt
    rw [hmc] <;> rfl
  have hd : CvI ProbRate (fun _ => P)
      (fun n ω => (e.atParam (Θ n ω)).moment (a+1) (a+1) n (W.weights n ω) - B n ω) 0 := by
    refine CvI.zero_of_abs_le rateClosed_probRate herr fun n ω => ?_
    unfold Spec.moment
    rw [momF_eq, dif_pos le_rfl]
    let D (i : Fin n) := f (drivenParams e W Θ (a+1) n ω) (drivenRows e W Θ (a+1) n ω i) -
      g (drivenFrozen e W (a+1) n ω i)
    have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    unfold B
    rw [← sub_div, abs_div, abs_of_nonneg hn, ← Finset.sum_sub_distrib]
    simp only [readError, pow_one]
    change |∑ i, D i| / n ≤ (∑ i, |D i|) / n
    exact div_le_div_of_nonneg_right (Finset.abs_sum_le_sum_abs D Finset.univ) hn
  have hh := hd.add rateClosed_probRate hB
  rw [zero_add] at hh
  exact hh.congr fun n ω => sub_add_cancel _ _

/-- One mixed stage: input L² via the split, controlled-coordinate moments via the needed directions. -/
lemma driven_stage_succ (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center)
    (S : Set ℕ) (hS : DrivenOpp e W Θ S)
    (hf : PrefixFree e S)
    (hi : ∀ a < e.K, Admissible S 2 (e.φ a) ((fun b => e.limit.mstar b), e.center) (e.limit.row a))
    (hm : ∀ b ≤ e.K, Admissible S 1 (e.ψ b) ((fun c => e.limit.mstar c), e.center) (e.limit.row b))
    {a : ℕ} (ha : a < e.K) (hstage : DrivenStage e W Θ S a) : DrivenStage e W Θ S (a+1) := by
  have hx := driven_input_close e W Θ he hΘ ha hstage (hi a ha)
  have hc := driven_grow_close e W Θ ha hstage (propagate_driven_input e W Θ ha hx)
  have ht := driven_grow_tight e W Θ he hΘ ha hstage hf hS hx
  exact ⟨driven_grow_moments e W Θ he hΘ ha hstage hc ht (hm (a+1) ha), hc, ht⟩

end TensorEngine.Programs.GenX.ParamControlled
