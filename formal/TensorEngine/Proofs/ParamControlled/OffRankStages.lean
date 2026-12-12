import TensorEngine.Proofs.ParamControlled.OffRankUniform
import TensorEngine.Proofs.ParamControlled.StageKernel
import TensorEngine.Proofs.ParamControlled.OffRankPrefix
import TensorEngine.Proofs.ParamControlled.ExtStageRegularity
import TensorEngine.Proofs.Programs.General.X.MRowCvp

open Filter MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {M l : ℕ} (e : ExtSpec M l)

/-- Uniform deviation of the resampled parameter array at a fixed prefix. -/
def UniformStageOff (k : ℕ) : Prop :=
  UniformOff e k
    (fun θ _ E => ‖thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k E - e.limit.star k‖) 0

/-- The parameters at the empty prefix are deterministic and identical. -/
lemma uniformStageOff_zero : UniformStageOff e 0 := by
  intro ε hε
  refine ⟨1, zero_lt_one, 0, by simp, ?_⟩
  intro θ _ n _
  have hab (E : Fin n → Fin 0 → ℝ) :
      thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K 0 E = e.limit.star 0 :=
    funext fun i => i.elim0
  simp only [hab, sub_self, norm_zero, abs_zero, hε.not_ge, Set.ofPred_false, Set.empty_sdiff, measure_empty]
  exact bot_le

/-- Bad rank in the first k columns remains bad after a new column is appended. -/
lemma resampledRank_init_subset (θ : Fin l → ℝ) (k n : ℕ) :
    (initCol : (Fin n → Fin (k+1) → ℝ) → Fin n → Fin k → ℝ) ⁻¹' resampledRank e θ k n ⊆
      resampledRank e θ (k+1) n := by
  rintro E ⟨a, hl, hzero, hp⟩
  refine ⟨Fin.castSucc a, hl, hzero, ?_⟩
  exact (growP_oldM _ _ a a 0).trans_ne hp

/-- An off-rank bound at the old prefix transports through column deletion. -/
lemma uniformOff_init {k : ℕ} {X : (Fin l → ℝ) → ∀ n, (Fin n → Fin k → ℝ) → ℝ} {c : ℝ}
    (h : UniformOff e k X c) :
    UniformOff e (k+1) (fun θ n E => X θ n (initCol E)) c := by
  intro ε hε
  obtain ⟨δ, hδ, C, hC, hb⟩ := h ε hε
  refine ⟨δ, hδ, C, hC, fun θ hθ n hn => ?_⟩
  let A : Set (Fin n → Fin k → ℝ) := {E | ε ≤ |X θ n E - c|} \ resampledRank e θ k n
  have hsub : ({E | ε ≤ |X θ n (initCol E) - c|} \ resampledRank e θ (k+1) n) ⊆ initCol ⁻¹' A :=
    fun _ hE => ⟨hE.1, fun hbad => hE.2 (resampledRank_init_subset e θ k n hbad)⟩
  calc
    _ ≤ Limits.weightLaw n (k+1) (initCol ⁻¹' A) := measure_mono hsub
    _ ≤ ((Limits.weightLaw n (k+1)).map initCol) A :=
      Measure.le_map_apply (measurable_initCol n k).aemeasurable A
    _ ≤ _ := by rw [weightLaw_map_initCol]; exact hb θ hθ n hn

/-- Joint stage parameter on the first k columns, carrying Θ unchanged. -/
private abbrev offPrefix (k : ℕ) (θ : Fin l → ℝ) (n : ℕ) (E : Fin n → Fin (k+1) → ℝ) :
    ParG k × (Fin l → ℝ) :=
  (thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k (initCol E), θ)

/-- Unclamped empirical Gram matrix built from the first k Gaussian columns. -/
private abbrev offGram (k : ℕ) (θ : Fin l → ℝ) (n : ℕ) (E : Fin n → Fin (k+1) → ℝ) :=
  let p := e.atParam θ
  let v := offPrefix e k θ n E
  empGramM e.σ p.φ v.1 (fun i => zG e.mat e.tr e.σ p.φ k v.1 (Fin.init (E i)))

/-- A pivot evaluated on the old prefix is stored on the diagonal of the extended parameter array. -/
private lemma offGram_pivot {k : ℕ} (hk : k < e.K)
    (θ : Fin l → ℝ) {n : ℕ} (E : Fin n → Fin (k+1) → ℝ) (u : Fin (k+1)) :
    thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K (k+1) E u u 0 =
      cholRec (cls e.mat e.tr) (offGram e k θ n E) u u := by
  refine Fin.lastCases ?_ (fun u' => ?_) u
  · exact growP_lastM _ _ _ _
  · let p := e.atParam θ
    have h := rowInv_all e.mat e.tr e.σ p.φ p.ψ k hk.le (initCol E)
    rw [show thetaHatG e.mat e.tr e.σ p.φ p.ψ e.K (k+1) E (Fin.castSucc u') (Fin.castSucc u') 0 =
      (offPrefix e k θ n E).1 u' u' 0 from growP_oldM _ _ _ _ _]
    have hu := h.2.2.2.1 u' u'.isLt
    rw [pg, dite_eq_left u'.isLt, dite_eq_left u'.isLt] at hu
    let R (i : Fin n) := zG e.mat e.tr e.σ p.φ k (offPrefix e k θ n E).1 (Fin.init (E i))
    have hOld : (offPrefix e k θ n E).1 u' u' 0 =
        cholRec (cls e.mat e.tr) (empGram (xM e.σ p.φ p.ψ) R) u' u' := hu
    have hGram : empGramM e.σ p.φ (offPrefix e k θ n E).1 R =
        empGram (xM e.σ p.φ p.ψ) R :=
      empGramM_eq e.σ p.φ p.ψ _ _ h.2.2.2.2.2.2
    exact hOld.trans (congrArg (fun Γ => cholRec (cls e.mat e.tr) Γ u' u') hGram.symm)

private lemma offGram_zero {k : ℕ} (hk : k < e.K) (u : Fin (k+1))
    (hl : usedLater e.mat e.K u) (hz : e.limit.pivotStar u = 0)
    (θ : Fin l → ℝ) (n : ℕ) (E : Fin n → Fin (k+1) → ℝ)
    (hE : E ∉ resampledRank e θ (k+1) n) :
    cholRec (cls e.mat e.tr) (offGram e k θ n E) u u = 0 := by
  by_contra hn
  exact hE ⟨u, hl, hz, (offGram_pivot e hk θ E u).trans_ne hn⟩

set_option maxHeartbeats 2200000 in
/-- The masked boundary uses convergent covariate paths and restricts the width laws off rank failure. -/
lemma uniformStageOff_newRow_of_locReg (he : ExtLocal e) {r : ℝ} (hr : 0 < r)
    {k : ℕ} (hk : k < e.K) (hreg : ExtStageLocReg e r k) (hh : UniformStageOff e k) (t : Fin (k+1)) (q : Fin 5) :
    UniformOff e (k+1)
      (fun θ _ E => newRowHat e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k
        (thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k (initCol E)) E t q)
      (newRowStar e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K k (e.limit.star k) t q) := by
  let v₀ := (e.limit.star k, e.center)
  let s (v : ParG k × (Fin l → ℝ)) := e.atParam (clampBox e.center r v.2)
  have hcenter : clampBox e.center r e.center = e.center := clampBox_eq (by simpa using hr.le)
  let φ := fun v => (s v).φ
  let ψ := fun v => (s v).ψ
  have hφ₀ : φ v₀ = e.limit.φ := by
    change (e.atParam (clampBox e.center r e.center)).φ = e.limit.φ
    rw [hcenter]
  have hψ₀ : ψ v₀ = e.limit.ψ := by
    change (e.atParam (clampBox e.center r e.center)).ψ = e.limit.ψ
    rw [hcenter]
  have reg : StageKernel.Regular e.mat e.tr e.σ Prod.fst φ ψ v₀ := by
    refine ⟨?_, hreg.state, ?_, hreg.moment⟩
    · intro q a b
      exact LocReg.param fun v w => (pg_lipM q a b v.1 w.1).trans (norm_fst_le (v-w))
    · intro a
      by_cases ha : a ≤ k
      · exact hreg.input a ha (ha.trans_lt hk)
      · exact LocReg.congr (fun _ _ => by simp [StageKernel.input, inpM, ha]) (LocReg.const 0)
  have hφ (a : ℕ) : Measurable (stacked (e.limit.φ a)) := by
    let J (v : Fin (a+a) → ℝ) : ((Fin a → ℝ) × (Fin l → ℝ)) × (Fin a → ℝ) :=
      ((fun b => v (Fin.castAdd a b), e.center), fun b => v (Fin.natAdd a b))
    have hJ : Measurable J := ((measurable_pi_iff.2 fun _ => measurable_pi_apply _).prodMk
      measurable_const).prodMk (measurable_pi_iff.2 fun _ => measurable_pi_apply _)
    exact (he.measPhi a).comp hJ
  have hB := measurable_resampledRank e he hk
  apply UniformOff.of_along e hB
  intro θ hθ
  let μ (n : ℕ) := (Limits.weightLaw n (k+1)).restrict (resampledRank e (θ n) (k+1) n)ᶜ
  let T (n : ℕ) (E : Fin n → Fin (k+1) → ℝ) := offPrefix e k (θ n) n E
  have hnear : ∀ᶠ n in atTop, clampBox e.center r (θ n) = θ n :=
    (hθ.eventually (Metric.ball_mem_nhds _ hr)).mono fun n hn =>
      clampBox_eq (le_of_lt (by simpa only [Metric.mem_ball, dist_eq_norm] using hn))
  have hprob (n : ℕ) (A : Set (Fin n → Fin (k+1) → ℝ)) : μ n A ≤ 1 := by
    change (Limits.weightLaw n (k+1)).restrict (resampledRank e (θ n) (k+1) n)ᶜ A ≤ 1
    rw [Measure.restrict_apply' (hB (θ n) n).compl]
    exact prob_le_one
  have hAvg : StageKernel.Average (I := InvSqRate) (μ := μ) v₀ T := by
    intro F hF
    exact UniformOff.along e (UniformOff.average e (X := offPrefix e k)
      (UniformOff.withCovariate e (uniformOff_init e hh)) hF) hB θ hθ
  have hPiv : StageKernel.PivotOK e.mat e.tr e.σ Prod.fst φ (I := InvSqRate) (μ := μ) v₀ T e.K := by
    intro u hu hl
    by_cases hz : e.limit.pivotStar u = 0
    · right
      refine rateIdeal_invSqRate.mono_eventually (b := fun _ => 0) (fun n => hprob n _) ?_
        rateIdeal_invSqRate.zero
      filter_upwards [hnear] with n hn
      let D : Set (Fin n → Fin (k+1) → ℝ) := {E | cholRec (cls e.mat e.tr)
        (StageKernel.prefixGram e.mat e.tr e.σ Prod.fst φ (T n E) E) u u ≠ 0}
      change (Limits.weightLaw n (k+1)).restrict (resampledRank e (θ n) (k+1) n)ᶜ D ≤ 0
      rw [Measure.restrict_apply' (hB (θ n) n).compl]
      have heq : D ∩ (resampledRank e (θ n) (k+1) n)ᶜ = ∅ := by
        refine Set.eq_empty_of_forall_notMem fun E hE => hE.1 ?_
        have hz' := offGram_zero e hk ⟨u, Nat.lt_succ_of_le hu⟩ hl hz (θ n) n E hE.2
        change cholRec _ (StageKernel.prefixGram e.mat e.tr e.σ Prod.fst φ (T n E) E) u u = 0
        simpa only [T, StageKernel.prefixGram, φ, s, offPrefix, hn, offGram] using hz'
      rw [heq, measure_empty]
    · left
      have hEq (a b : ℕ) (ha : a ≤ u) (hb : b ≤ u) :
          gramG e.mat e.tr e.σ e.limit.φ k (e.limit.star k) a b =
            gramG e.mat e.tr e.σ e.limit.φ u (e.limit.star u) a b :=
        gramA_stage e.mat e.tr e.σ hφ (ψ := e.limit.ψ) (K := e.K) hu ha hb
      change cholRec (cls e.mat e.tr) (gramG e.mat e.tr e.σ (φ v₀) k (e.limit.star k)) u u ≠ 0
      rw [hφ₀, cholRec_congr _ u hEq u]
      exact hz
  have hRows := StageKernel.newRow e.mat e.tr e.σ Prod.fst φ rateIdeal_invSqRate ψ v₀ T
    e.K hk reg hAvg hPiv t q
  rw [show newRowStar e.mat e.tr e.σ (φ v₀) (ψ v₀) e.K k (e.limit.star k) t q =
    newRowStar e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K k (e.limit.star k) t q by rw [hφ₀,hψ₀]] at hRows
  intro ε hε
  refine rateIdeal_invSqRate.mono_eventually (fun n => hprob n _) ?_ (hRows ε hε)
  filter_upwards [hnear] with n hn
  apply measure_mono
  intro E hE
  change ε ≤ |newRowHat e.mat e.tr e.σ (φ (T n E)) (ψ (T n E)) e.K k (T n E).1 E t q -
    newRowStar e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K k (e.limit.star k) t q|
  simpa only [T, φ, ψ, s, offPrefix, hn, Set.mem_ofPred_eq] using hE

/-- Control one slot of the added row by the regular LLN and stabilized pivots. -/
lemma uniformStageOff_newRow (he : ExtLocal e) {r : ℝ} (hr : 0 < r) (hg : GlobalNear e r)
    {k : ℕ} (hk : k < e.K) (hh : UniformStageOff e k) (t : Fin (k+1)) (q : Fin 5) :
    UniformOff e (k+1)
      (fun θ _ E => newRowHat e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k
        (thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k (initCol E)) E t q)
      (newRowStar e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K k (e.limit.star k) t q) := by
  exact uniformStageOff_newRow_of_locReg e he hr hk (extStageLocReg_of_local e he hr hg hk.le) hh t q

/-- Lift the old parameter block by column deletion and combine it with the new row by finite union. -/
lemma uniformStageOff_grow (he : ExtLocal e) {k : ℕ} (hk : k+1 ≤ e.K)
    (hh : UniformOff e (k+1)
      (fun θ _ E => ‖thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k (initCol E) -
        e.limit.star k‖) 0)
    (hrow : ∀ t q, UniformOff e (k+1)
      (fun θ _ E => newRowHat e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k
        (thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k (initCol E)) E t q)
      (newRowStar e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K k (e.limit.star k) t q)) :
    UniformStageOff e (k+1) := by
  let μ (θ : ℕ → Fin l → ℝ) (n : ℕ) :=
    (Limits.weightLaw n (k+1)).restrict (resampledRank e (θ n) (k+1) n)ᶜ
  let T (θ : ℕ → Fin l → ℝ) (n : ℕ) (E : Fin n → Fin (k+1) → ℝ) :=
    thetaHatG e.mat e.tr e.σ (e.atParam (θ n)).φ (e.atParam (θ n)).ψ e.K k (initCol E)
  have hB := measurable_resampledRank e he hk
  apply UniformOff.of_along e hB
  intro θ hθ
  have hold := UniformOff.along e hh hB θ hθ
  have hcoord (s t : Fin k) (q : Fin 5) :
      CvI InvSqRate (μ θ) (fun n E => T θ n E s t q) (e.limit.star k s t q) := by
    intro ε hε
    refine rateIdeal_invSqRate.mono (fun n => measure_mono ?_) (hold ε hε)
    intro E hE
    change ε ≤ |T θ n E s t q - e.limit.star k s t q| at hE
    change ε ≤ |‖T θ n E - e.limit.star k‖ - 0|
    simp only [sub_zero, abs_of_nonneg (norm_nonneg _)]
    have hnorm : ε ≤ ‖(T θ n E - e.limit.star k) s t q‖ := by
      simpa only [Pi.sub_apply, Real.norm_eq_abs] using hE
    exact hnorm.trans (((norm_le_pi_norm ((T θ n E - e.limit.star k) s t) q).trans
      (norm_le_pi_norm ((T θ n E - e.limit.star k) s) t)).trans
      (norm_le_pi_norm (T θ n E - e.limit.star k) s))
  have hfull : ∀ s t q, CvI InvSqRate (μ θ)
      (fun n E => thetaHatG e.mat e.tr e.σ (e.atParam (θ n)).φ (e.atParam (θ n)).ψ e.K (k+1) E s t q)
      (e.limit.star (k+1) s t q) := by
    exact cvI_growP InvSqRate rateIdeal_invSqRate hcoord
      (fun t q => UniformOff.along e (hrow t q) hB θ hθ)
  intro ε hε
  simpa only [sub_zero, abs_of_nonneg (norm_nonneg _)] using (cvI_norm_parGM rateIdeal_invSqRate hfull ε hε)

lemma uniform_stage_off_rank (he : ExtLocal e) {r : ℝ} (hr : 0 < r) (hg : GlobalNear e r)
    (k : ℕ) (hk : k ≤ e.K) : UniformStageOff e k := by
  induction k with
  | zero => exact uniformStageOff_zero e
  | succ k ih =>
    have hp := ih (Nat.le_of_succ_le hk)
    exact uniformStageOff_grow e he hk (uniformOff_init e hp) (uniformStageOff_newRow e he hr hg hk hp)

#print axioms uniform_stage_off_rank

end TensorEngine.Programs.GenX.ParamControlled
