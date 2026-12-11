-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.OffRankUniform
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

set_option maxHeartbeats 2000000 in
/-- The regular LLN before appending the independent last column. -/
private lemma offPrefixAverage {k : ℕ} (hh : UniformStageOff e k)
    {F : (ParG k × (Fin l → ℝ)) → (Fin k → ℝ) → ℝ}
    (hF : LocReg F (e.limit.star k, e.center)) :
    UniformOff e (k+1)
      (fun θ n E => (∑ i, F (offPrefix e k θ n E) (Fin.init (E i))) / n)
      (∫ ξ, F (e.limit.star k, e.center) ξ ∂(stdPi k)) :=
  uniformOff_init e (UniformOff.average e
    (X := fun θ _ E => (thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k E, θ))
    (UniformOff.withCovariate e hh) hF)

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

private lemma offGram_uniform {r : ℝ} (hr : 0 < r) {k : ℕ} (hk : k < e.K)
    (reg : ExtStageLocReg e r k) (hh : UniformStageOff e k) (a b : ℕ) :
    UniformOff e (k+1) (fun θ n E => offGram e k θ n E a b)
      (gramG e.mat e.tr e.σ e.limit.φ k (e.limit.star k) a b) := by
  let F (j : ℕ) (v : ParG k × (Fin l → ℝ)) (ξ : Fin k → ℝ) :=
    let p := e.atParam (clampBox e.center r v.2)
    inpM e.σ p.φ v.1 k j (zG e.mat e.tr e.σ p.φ k v.1 ξ)
  have hF (j : ℕ) : LocReg (F j) (e.limit.star k, e.center) := by
    by_cases hj : j ≤ k
    · exact reg.input j hj (hj.trans_lt hk)
    · exact LocReg.congr (fun _ _ => by simp [F, inpM, hj]) (LocReg.const 0)
  have h0 : clampBox e.center r e.center = e.center := clampBox_eq (by simpa using hr.le)
  have hv := offPrefixAverage e hh ((hF a).mul (hF b))
  have hv' : UniformOff e (k+1)
      (fun θ n E => (∑ i, F a (offPrefix e k θ n E) (Fin.init (E i)) *
        F b (offPrefix e k θ n E) (Fin.init (E i))) / n)
      (gramG e.mat e.tr e.σ e.limit.φ k (e.limit.star k) a b) := by
    simpa only [F, h0, gramG] using hv
  refine UniformOff.congrNear e hv' hr fun θ hθ n E => ?_
  have hθ' := clampBox_eq hθ.le
  simp only [F, offPrefix, offGram, empGramM, hθ']

private lemma offChol_uniform (he : ExtLocal e) {r : ℝ} (hr : 0 < r)
    {k : ℕ} (hk : k < e.K) (reg : ExtStageLocReg e r k) (hh : UniformStageOff e k) (t : ℕ) :
    UniformOff e (k+1) (fun θ n E => cholRec (cls e.mat e.tr) (offGram e k θ n E) k t)
      (cholRec (cls e.mat e.tr) (gramG e.mat e.tr e.σ e.limit.φ k (e.limit.star k)) k t) := by
  refine uniformOff_cholRec e (offGram e k) _ (measurable_resampledRank e he hk) (offGram_uniform e hr hk reg hh)
    (fun u hu hcls hz θ n E hE => ?_) t
  have hφ (a : ℕ) : Measurable (stacked (e.limit.φ a)) := by
    let J (v : Fin (a+a) → ℝ) : ((Fin a → ℝ) × (Fin l → ℝ)) × (Fin a → ℝ) :=
      ((fun b => v (Fin.castAdd a b), e.center), fun b => v (Fin.natAdd a b))
    have hJ : Measurable J := ((measurable_pi_iff.2 fun _ => measurable_pi_apply _).prodMk
      measurable_const).prodMk (measurable_pi_iff.2 fun _ => measurable_pi_apply _)
    exact (he.measPhi a).comp hJ
  have hTran (b c : ℕ) (hb : b ≤ u) (hc : c ≤ u) :
      gramG e.mat e.tr e.σ e.limit.φ k (e.limit.star k) b c =
        gramG e.mat e.tr e.σ e.limit.φ u (e.limit.star u) b c :=
    gramA_stage e.mat e.tr e.σ hφ (ψ := e.limit.ψ) (K := e.K) hu.le hb hc
  have hz' : e.limit.pivotStar u = 0 := (cholRec_congr (cls e.mat e.tr) u hTran u).symm.trans hz
  exact offGram_zero e hk ⟨u, hu.trans (Nat.lt_succ_self k)⟩
    (usedLater_of e.mat hu hk ((cls_eq_iff e.mat e.tr).1 hcls).1.symm) hz' θ n E hE

private lemma offInv_uniform (he : ExtLocal e) {r : ℝ} (hr : 0 < r)
    {k : ℕ} (hk : k < e.K) (reg : ExtStageLocReg e r k) (hh : UniformStageOff e k)
    (hl : usedLater e.mat e.K k) :
    UniformOff e (k+1) (fun θ n E => (cholRec (cls e.mat e.tr) (offGram e k θ n E) k k)⁻¹)
      (e.limit.pivotStar k)⁻¹ := by
  have hb := measurable_resampledRank e he hk
  apply UniformOff.of_along e hb
  intro θ hθ
  refine inv_pivot_cvI_deg rateIdeal_invSqRate
    (UniformOff.along e (offChol_uniform e he hr hk reg hh k) hb θ hθ) ?_
  by_cases hz : e.limit.pivotStar k = 0
  · right
    refine rateIdeal_invSqRate.of_eq_zero fun n => ?_
    have hs : {E | cholRec (cls e.mat e.tr) (offGram e k (θ n) n E) k k ≠ 0} ∩
        (resampledRank e (θ n) (k+1) n)ᶜ = ∅ :=
      Set.eq_empty_iff_forall_notMem.mpr fun E hE =>
        hE.1 (offGram_zero e hk (Fin.last k) hl hz (θ n) n E hE.2)
    rw [Measure.restrict_apply' (hb (θ n) n).compl, hs, measure_empty]
  · exact Or.inl hz

private lemma offSlot_zero_const {k : ℕ} : UniformOff e (k+1) (fun _ _ _ => 0) 0 := by
  intro ε hε
  refine ⟨1, zero_lt_one, 0, by simp, fun _ _ _ _ => ?_⟩
  simp only [sub_self, abs_zero, hε.not_ge, Set.ofPred_false, Set.empty_sdiff, measure_empty]
  exact bot_le

private lemma offSlot_moment {r : ℝ} (hr : 0 < r) {k : ℕ}
    (reg : ExtStageLocReg e r k) (hh : UniformStageOff e k) :
    UniformOff e (k+1)
      (fun θ n E => (∑ i, (e.atParam θ).ψ k (fun j => pg (offPrefix e k θ n E).1 4 j j)
        (zG e.mat e.tr e.σ (e.atParam θ).φ k (offPrefix e k θ n E).1 (Fin.init (E i)))) / n)
      (∫ ξ, e.limit.ψ k (fun j => pg (e.limit.star k) 4 j j) (e.limit.row k ξ) ∂(stdPi k)) := by
  have h := offPrefixAverage e hh reg.moment
  have h0 : clampBox e.center r e.center = e.center := clampBox_eq (by simpa using hr.le)
  simp only [h0] at h
  refine UniformOff.congrNear e h hr fun θ hθ n E => ?_
  have heq := clampBox_eq hθ.le
  simp only [heq]

private abbrev offPhi (r : ℝ) (θ : Fin l → ℝ) := (e.atParam (clampBox e.center r θ)).φ

private abbrev offState (k : ℕ) (r : ℝ) (v : ParG k × (Fin l → ℝ)) (ξ : Fin k → ℝ) :=
  stG e.mat e.tr e.σ (offPhi e r v.2) k v.1 ξ

private abbrev offDir (k : ℕ) (r : ℝ) (t : ℕ) (v : ParG k × (Fin l → ℝ)) (ξ : Fin k → ℝ) :=
  sg (offState e k r v ξ) 1 t

set_option maxHeartbeats 2000000 in
private lemma offSlot_noise {r : ℝ} (hr : 0 < r) {k : ℕ}
    (reg : ExtStageLocReg e r k) (hh : UniformStageOff e k) (t : Fin (k+1)) :
    UniformOff e (k+1)
      (fun θ _ E => newRowHat e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k
        (thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k (initCol E)) E t 1) 0 := by
  change UniformOff e (k+1) (fun θ n E =>
    if cls e.mat e.tr t = oppClass e.mat e.tr k then
      (∑ i, sg (stG e.mat e.tr e.σ (e.atParam θ).φ k (offPrefix e k θ n E).1
        (Fin.init (E i))) 1 t * E i (Fin.last k)) / n else 0) 0
  by_cases ht : cls e.mat e.tr t = oppClass e.mat e.tr k
  · simp only [ht]
    have hD : LocReg (offDir e k r t) (e.limit.star k, e.center) := locReg_sg reg.state 1 t
    have hF : LocReg (fun v (ξ : Fin (k+1) → ℝ) => offDir e k r t v (Fin.init ξ) * ξ (Fin.last k))
        (e.limit.star k, e.center) :=
      (hD.comp_map (g := id) rfl (fun _ _ => le_rfl) (r := Fin.init)
        (measurable_init k) norm_init_le (stdPi_map_init k)).mul (LocReg.of_pl (pseudoLipschitz_coord _))
    have h := UniformOff.average e (X := offPrefix e k)
      (UniformOff.withCovariate e (uniformOff_init e hh)) hF
    rw [integral_init_mul_last_meas hD.1] at h
    refine UniformOff.congrNear e h hr fun θ hθ n E => ?_
    simp only [offDir, offState, offPhi, clampBox_eq hθ.le, ite_true]
  · simp only [ht]
    exact offSlot_zero_const e

set_option maxHeartbeats 2000000 in
private lemma offSlot_transpose (he : ExtLocal e) {r : ℝ} (hr : 0 < r)
    {k : ℕ} (hk : k < e.K) (reg : ExtStageLocReg e r k) (hh : UniformStageOff e k) (t : Fin (k+1)) :
    UniformOff e (k+1)
      (fun θ _ E => newRowHat e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k
        (thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k (initCol E)) E t 2)
      (newRowStar e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K k (e.limit.star k) t 2) := by
  let v₀ := (e.limit.star k, e.center)
  let A (v : ParG k × (Fin l → ℝ)) (ξ : Fin k → ℝ) :=
    aRow e.mat e.tr v.1 (offState e k r v ξ) (eg ξ) t
  let X (v : ParG k × (Fin l → ℝ)) (ξ : Fin k → ℝ) :=
    inpM e.σ (offPhi e r v.2) v.1 k k (zG e.mat e.tr e.σ (offPhi e r v.2) k v.1 ξ)
  let U (u : Fin k) θ n E :=
    if cls e.mat e.tr u = cls e.mat e.tr k then
      cholRec (cls e.mat e.tr) (offGram e k θ n E) k u *
        ((∑ i, A (offPrefix e k θ n E) (Fin.init (E i)) *
            offDir e k r u (offPrefix e k θ n E) (Fin.init (E i))) / n)
    else 0
  let V (u : Fin k) :=
    if cls e.mat e.tr u = cls e.mat e.tr k then
      cholRec (cls e.mat e.tr) (gramG e.mat e.tr e.σ e.limit.φ k (e.limit.star k)) k u *
        (∫ ξ, A v₀ ξ * offDir e k r u v₀ ξ ∂(stdPi k))
    else 0
  by_cases ht : cls e.mat e.tr t = oppClass e.mat e.tr k
  · have hP : ∀ q a b, LocReg (fun (v : ParG k × (Fin l → ℝ)) (_ : Fin k → ℝ) => pg v.1 q a b) v₀ :=
      fun q a b => LocReg.param fun v w => (pg_lipM q a b v.1 w.1).trans (norm_fst_le (v-w))
    have hA : LocReg A v₀ := locReg_aRow e.mat e.tr (P := Prod.fst) hP reg.state (fun j => locReg_eg j) t
    have hX : LocReg X v₀ := reg.input k le_rfl hk
    have hAX := offPrefixAverage e hh (hA.mul hX)
    have hB := measurable_resampledRank e he hk
    have hL := offChol_uniform e he hr hk reg hh
    have hc := UniformOff.of_along e hB (X := fun θ n E =>
      (∑ i, A (offPrefix e k θ n E) (Fin.init (E i)) * X (offPrefix e k θ n E) (Fin.init (E i))) / n -
        ∑ u, U u θ n E) (c := (∫ ξ, A v₀ ξ * X v₀ ξ ∂(stdPi k)) - ∑ u, V u) (by
      intro θ hθ
      have ha := UniformOff.along e hAX hB θ hθ
      have huv : ∀ u, CvI InvSqRate
          (fun n => (Limits.weightLaw n (k+1)).restrict (resampledRank e (θ n) (k+1) n)ᶜ)
          (fun n E => U u (θ n) n E) (V u) := by
        intro u
        by_cases hu : cls e.mat e.tr u = cls e.mat e.tr k
        · simp only [U, V, hu]
          exact CvI.mul rateIdeal_invSqRate (UniformOff.along e (hL u) hB θ hθ)
            (UniformOff.along e (offPrefixAverage e hh (hA.mul (locReg_sg reg.state 1 u))) hB θ hθ)
        · simp only [U, V, hu]
          exact CvI.const rateIdeal_invSqRate 0
      exact CvI.sub rateIdeal_invSqRate ha (CvI.finset_sum rateIdeal_invSqRate Finset.univ (fun u _ => huv u)))
    have h0 : clampBox e.center r e.center = e.center := clampBox_eq (by simpa using hr.le)
    have hStar : (∫ ξ, A v₀ ξ * X v₀ ξ ∂(stdPi k)) - ∑ u, V u =
        newRowStar e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K k (e.limit.star k) t 2 := by
      simp [V, A, X, offDir, offState, offPhi, v₀, h0, newRowStar, ht]
    rw [hStar] at hc
    refine UniformOff.congrNear e hc hr fun θ hθ n E => ?_
    have hθ' := clampBox_eq hθ.le
    simp [U, A, X, offDir, offState, offPhi, offPrefix, offGram, hθ', newRowHat, ht]
  · simpa [newRowHat, newRowStar, ht] using offSlot_zero_const e (k := k)

/-- Control one slot of the added row by the regular LLN and stabilized pivots. -/
lemma uniformStageOff_newRow_of_locReg (he : ExtLocal e) {r : ℝ} (hr : 0 < r)
    {k : ℕ} (hk : k < e.K) (hreg : ExtStageLocReg e r k) (hh : UniformStageOff e k) (t : Fin (k+1)) (q : Fin 5) :
    UniformOff e (k+1)
      (fun θ _ E => newRowHat e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k
        (thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k (initCol E)) E t q)
      (newRowStar e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K k (e.limit.star k) t q) := by
  fin_cases q
  · exact offChol_uniform e he hr hk hreg hh t
  · exact offSlot_noise e hr hreg hh t
  · exact offSlot_transpose e he hr hk hreg hh t
  · change UniformOff e (k+1) (fun θ n E =>
      if (t : ℕ) = k ∧ usedLater e.mat e.K k then
        (cholRec (cls e.mat e.tr) (offGram e k θ n E) k k)⁻¹ else 0)
      (if (t : ℕ) = k ∧ usedLater e.mat e.K k then (e.limit.pivotStar k)⁻¹ else 0)
    by_cases h : (t : ℕ) = k ∧ usedLater e.mat e.K k
    · simp only [h]
      exact offInv_uniform e he hr hk hreg hh h.2
    · simp only [h]
      exact offSlot_zero_const e
  · change UniformOff e (k+1) (fun θ n E =>
      if (t : ℕ) = k then (∑ i, (e.atParam θ).ψ k (fun j => pg (offPrefix e k θ n E).1 4 j j)
        (zG e.mat e.tr e.σ (e.atParam θ).φ k (offPrefix e k θ n E).1 (Fin.init (E i)))) / n else 0)
      (if (t : ℕ) = k then
        ∫ ξ, e.limit.ψ k (fun j => pg (e.limit.star k) 4 j j) (e.limit.row k ξ) ∂(stdPi k)
      else 0)
    by_cases h : (t : ℕ) = k
    · simp only [h]
      exact offSlot_moment e hr hreg hh
    · simp only [h]
      exact offSlot_zero_const e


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
    intro s t q
    refine Fin.lastCases ?_ (fun s' => ?_) s
    · have h := UniformOff.along e (hrow t q) hB θ hθ
      refine CvI.congr (fun _ _ => (growP_lastM _ _ _ _).symm) ?_
      rw [show e.limit.star (k+1) (Fin.last k) t q =
        newRowStar e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K k (e.limit.star k) t q from growP_lastM _ _ _ _]
      exact h
    · refine Fin.lastCases ?_ (fun t' => ?_) t
      · refine CvI.congr (fun _ _ => (growP_padM _ _ _ _).symm) ?_
        rw [show e.limit.star (k+1) (Fin.castSucc s') (Fin.last k) q = 0 from growP_padM _ _ _ _]
        exact CvI.const rateIdeal_invSqRate 0
      · refine CvI.congr (fun _ _ => (growP_oldM _ _ _ _ _).symm) ?_
        rw [show e.limit.star (k+1) (Fin.castSucc s') (Fin.castSucc t') q = e.limit.star k s' t' q from
          growP_oldM _ _ _ _ _]
        exact hcoord s' t' q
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
