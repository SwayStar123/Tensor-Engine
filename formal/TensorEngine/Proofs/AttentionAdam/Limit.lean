/- The infinite-width limit of T executed μP Adam steps of softmax attention.

   For the consistent Lipschitz family of limit outer functions (`Ostar`, `exists_consistent`), under `Reg c` and
   `RankStableG` of the ideal NETSOR⊤+ program (the hypothesis of the moment master theorem: its vanishing pivots
   stay vanishing at finite width), the executed outputs f_tp and scores ⟨Q_tp, K_tq⟩_n after t ≤ T steps, and the
   executed attendBackP ⟨gA_tp, V_tq⟩_n for t < T, converge in probability to their expectations over the limit
   rows (`out_limit`, `score_limit`, `backP_limit`), and the attention weights to the causal softmax of the limit
   scores (`attn_limit`). The executed quantities are the program's moments by `t_steps_executed`.

   `RankStableG` comes from `GenX.rankStableG_of_localRel` (`limits`): a zero-pivot use of a matrix used again is a
   W_O use (W_Q, W_K, W_V pivots are nonzero for linearly independent tokens, `pivot_fw`; every other matrix is used
   once) of a step t ≥ 1 (`pivot_fo_init`, `pivot_bo0`). So `limits` assumes, per W_O use of a step t ≥ 1, a nonzero
   limit pivot or `StructRel` near the limit moments, which makes its input an exact combination of earlier inputs
   (`fo_rel`, `localRel_fo`). With S ≥ 2 a step-1 pivot vanishes (`step1_pivot_vanishes`), so the second branch is
   needed. The hypothesis holds when only position 0 carries loss (`limits_pos0`) and, for every loss, at T = 1 when
   ⟨x_0, k_0⟩ ≠ 0 (`limits_step1`). -/
import TensorEngine.Proofs.AttentionAdam.CloseInd
import TensorEngine.Proofs.AttentionAdam.Exec
import TensorEngine.Proofs.AttentionAdam.PivotWitness
import TensorEngine.Proofs.AttentionAdam.Relation
import TensorEngine.Proofs.Programs.Degenerate.LocalRel

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open Stab GenX Limits InProb Ops AttnNet

variable {S d : ℕ} {c : Cfg S d} {T : ℕ}

variable (hc : Reg c)
  (hRS : RankStableG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (idealPsi c (Ostar c T))
    (K S d T))
include hc hRS

/-- Every executed moment inside the program converges in probability to its limit. -/
theorem mom_limit {s : Slot S d} (hs : IsMom s) (hK : idx s < K S d T) :
    ToConst (mE c T s) (momLim c T s) :=
  ToConst.of_toZero (toConst_mI hc (outerPL_star T hc) hRS s)
    ((good_all hc (outerPL_star T hc) (consistent_star c T) hRS).mom s hs hK)

/-- **The executed outputs converge in probability.** -/
theorem out_limit {t : ℕ} (ht : t ≤ T) (p : Fin S) :
    ToConst (fun _ Ws => nF (exRun c T Ws t).weights (Htok c T Ws) p) (momLim c T (.fm t p)) := by
  have h := mom_limit hc hRS (s := .fm t p) trivial (idx_lt_K T (by simp only [Slot.major]; omega))
  refine fun ε hε => (h ε hε).congr' (Filter.Eventually.of_forall fun _ => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq, ((t_steps_executed c T Ws).2.2 t ht).1 p]
  rfl

/-- **The executed scores converge in probability.** -/
theorem score_limit {t : ℕ} (ht : t ≤ T) (p q : Fin S) :
    ToConst (fun _ Ws => nSc (exRun c T Ws t).weights (Htok c T Ws) p q) (momLim c T (.sc t p q)) := by
  have h := mom_limit hc hRS (s := .sc t p q) trivial (idx_lt_K T (by simp only [Slot.major]; omega))
  refine fun ε hε => (h ε hε).congr' (Filter.Eventually.of_forall fun _ => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq, ((t_steps_executed c T Ws).2.2 t ht).2.1 p q]
  rfl

/-- **The executed attendBackP moments converge in probability** (t < T). -/
theorem backP_limit {t : ℕ} (ht : t < T) (p q : Fin S) :
    ToConst (fun _ Ws => bPm c.dl (exRun c T Ws t).weights (Htok c T Ws) p q) (momLim c T (.dp t p q)) := by
  have h := mom_limit hc hRS (s := .dp t p q) trivial (idx_lt_K T (by simp only [Slot.major]; omega))
  refine fun ε hε => (h ε hε).congr' (Filter.Eventually.of_forall fun _ => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq, ((t_steps_executed c T Ws).2.2 t ht.le).2.2.2.2.2 ht p q]
  rfl

/-- **The executed attention weights converge in probability** to the causal softmax of the limit scores. -/
theorem attn_limit {t : ℕ} (ht : t ≤ T) (p q : Fin S) :
    ToConst (fun _ Ws => nP (exRun c T Ws t).weights (Htok c T Ws) p q)
      (causalSoftmaxRow p (fun k => momLim c T (.sc t p k)) q) := by
  have hs : ToZero (M := K S d T + 4) fun n Ws => ∑ k, |nSc (exRun c T Ws t).weights (Htok c T Ws) p k
      - momLim c T (.sc t p k)| :=
    toZero_sum _ fun k _ => toZero_of_le (fun _ _ => le_of_eq (abs_abs _)) (score_limit hc hRS ht p k)
  refine toZero_of_le (fun _ Ws => ?_) (toZero_const_mul hs 2)
  dsimp only
  rw [nP_apply]
  refine (AttnNet.softmaxRow_lip p q _ _).trans ?_
  rw [abs_of_nonneg (mul_nonneg zero_le_two (sum_nonneg fun k _ => abs_nonneg _))]
  refine mul_le_mul_of_nonneg_left ((pi_norm_le_iff_of_nonneg (sum_nonneg fun k _ => abs_nonneg _)).2 fun k => ?_)
    zero_le_two
  rw [Pi.sub_apply, Real.norm_eq_abs]
  exact single_le_sum (f := fun k => |nSc (exRun c T Ws t).weights (Htok c T Ws) p k - momLim c T (.sc t p k)|)
    (fun _ _ => abs_nonneg _) (mem_univ k)

end TensorEngine.Programs.AttentionAdam.Prog

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX InProb AttnNet Ops Filter Topology

variable {S d : ℕ} {c : Cfg S d} {T : ℕ}

/-- A W_O forward use whose `StructRel` holds near the limit moments satisfies `LocalRel` (`fo_rel`). -/
lemma localRel_fo (hc : Reg c) {t : ℕ} (ht : 1 ≤ t) (p : Fin S) (hK : idx (.fo t p : Slot S d) ≤ K S d T)
    (h : ∀ᶠ m in 𝓝 (mStar c T (Ostar c T)), StructRel c t p m) :
    LocalRel (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (idealPsi c (Ostar c T)) (K S d T)
      (idx (.fo t p : Slot S d)) := by
  set u := idx (.fo t p : Slot S d)
  -- the stage-u moments, completed by the limit moments above u
  set E : (Fin u → ℝ) → ℕ → ℝ := fun m i => if hi : i < u then m ⟨i, hi⟩ else mStar c T (Ostar c T) i
  have hE : Continuous E := continuous_pi fun i => by
    by_cases hi : i < u
    · simpa only [E, hi, ↓reduceDIte] using continuous_apply (⟨i, hi⟩ : Fin u)
    · simpa only [E, hi, ↓reduceDIte] using continuous_const
  have hE0 : E (fun b : Fin u => GenX.pg (pTh c T u) 4 b b) = mStar c T (Ostar c T) := funext fun i => by
    by_cases hi : i < u
    · simpa only [E, hi, ↓reduceDIte, eg] using pMom_mStar hK i hi
    · simp only [E, hi, ↓reduceDIte]
  rw [← hE0] at h
  refine (hE.continuousAt.tendsto.eventually h).mono fun m hm => ?_
  have hagree : Agree (base S d (8 + 10 * t)) (E m) (eg m) := fun i hi => by
    have hiu : i < u := hi.trans_le (base_le_fo t le_rfl p)
    simp only [E, eg, hiu, ↓reduceDIte]
  obtain ⟨β, hβ⟩ := fo_rel T hc ht p m ((structRel_congr hagree).1 hm)
  exact ⟨β, fun v => by simpa only [one_mul] using hβ v⟩

/-- **The attention Adam limit**: under `Reg`, linearly independent tokens and, for each W_O use at a step t' ≥ 1,
    a nonzero limit pivot or `StructRel` at every moment vector near the limit moments (transposed uses: a nonzero
    pivot), the outputs, scores and attention weights after t ≤ T steps and attendBackP for t < T converge in
    probability to their limits. -/
theorem limits (hc : Reg c) (hx : LinearIndependent ℝ c.x)
    (hW : ∀ t', 1 ≤ t' →
      (∀ p : Fin S, idx (.fo t' p : Slot S d) < K S d T →
        pPiv c T (idx (.fo t' p : Slot S d)) ∨ ∀ᶠ m in 𝓝 (mStar c T (Ostar c T)), StructRel c t' p m) ∧
      (idx (.bo t' : Slot S d) < K S d T → pPiv c T (idx (.bo t' : Slot S d))))
    (t : ℕ) (ht : t ≤ T) :
    (∀ p, ToConst (fun _ Ws => nF (exRun c T Ws t).weights (Htok c T Ws) p) (momLim c T (.fm t p))) ∧
    (∀ p q, ToConst (fun _ Ws => nSc (exRun c T Ws t).weights (Htok c T Ws) p q) (momLim c T (.sc t p q))) ∧
    (∀ p q, ToConst (fun _ Ws => nP (exRun c T Ws t).weights (Htok c T Ws) p q)
      (causalSoftmaxRow p (fun k => momLim c T (.sc t p k)) q)) ∧
    (t < T → ∀ p q, ToConst (fun _ Ws => bPm c.dl (exRun c T Ws t).weights (Htok c T Ws) p q)
      (momLim c T (.dp t p q))) := by
  -- a zero-pivot use of a matrix used again is a W_O use of a step t' ≥ 1 with `StructRel` near the limit
  have hRS : RankStableG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c (Ostar c T)) (idealPsi c (Ostar c T))
      (K S d T) := by
    refine rankStableG_of_localRel (aMat S d T) (aTr S d) (fun _ => 1) (jointPL_idealPhi hc (outerPL_star T hc))
      (jointPL_idealPsi hc (outerPL_star T hc)) (K S d T) fun u j huj hjK hm h0 => ?_
    have huK := huj.trans hjK
    have h3 : (aMat S d T u : ℕ) ≤ 3 := by
      have hm' := congrArg Fin.val hm
      rcases aMat_cases huK with h | h
      · exact h
      · rcases aMat_cases hjK with h' | h' <;> omega
    rcases h3.lt_or_eq with h3 | h3
    · obtain ⟨μ, q, rfl⟩ := fw_of_aMat huK h3
      exact absurd h0 (pivot_fw T hc hx μ q)
    rcases WO_of_aMat huK h3 with ⟨t', p, rfl⟩ | ⟨t', rfl⟩
    · rcases Nat.eq_zero_or_pos t' with rfl | ht'
      · exact absurd h0 (pivot_fo_init T hc hx p)
      rcases (hW t' ht').1 p huK with hp | hrel
      · exact absurd h0 hp
      · exact localRel_fo hc ht' p huK.le hrel
    · rcases Nat.eq_zero_or_pos t' with rfl | ht'
      · refine absurd h0 (pivot_bo0 T hc (Nat.pos_of_ne_zero fun hT => ?_))
        subst hT
        exact lt_irrefl _ huK
      · exact absurd h0 ((hW t' ht').2 huK)
  exact ⟨fun p => out_limit hc hRS ht p, fun p q => score_limit hc hRS ht p q,
    fun p q => attn_limit hc hRS ht p q, fun h p q => backP_limit hc hRS h p q⟩

/-- **The attention Adam limit when only position 0 carries loss** (ℓ'_p = 0 for p ≠ 0), at every S ≥ 1 and T:
    under `Reg`, linearly independent tokens, η ≠ 0, 0 ≤ β₁ < 1 and ℓ'_0 nonzero at the limit outputs f_t0, t < T. -/
theorem limits_pos0 [NeZero S] (h0 : ∀ p : Fin S, p ≠ 0 → c.dl p = 0) (hc : Reg c) (hx : LinearIndependent ℝ c.x)
    (hη : c.adam.η ≠ 0) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1)
    (hdl : ∀ t < T, c.dl 0 (momLim c T (.fm t 0)) ≠ 0) (t : ℕ) (ht : t ≤ T) :
    (∀ p, ToConst (fun _ Ws => nF (exRun c T Ws t).weights (Htok c T Ws) p) (momLim c T (.fm t p))) ∧
    (∀ p q, ToConst (fun _ Ws => nSc (exRun c T Ws t).weights (Htok c T Ws) p q) (momLim c T (.sc t p q))) ∧
    (∀ p q, ToConst (fun _ Ws => nP (exRun c T Ws t).weights (Htok c T Ws) p q)
      (causalSoftmaxRow p (fun k => momLim c T (.sc t p k)) q)) ∧
    (t < T → ∀ p q, ToConst (fun _ Ws => bPm c.dl (exRun c T Ws t).weights (Htok c T Ws) p q)
      (momLim c T (.dp t p q))) := by
  have hP := pivots_pos0 h0 hc hx hη hβ0 hβ1 hdl
  refine limits hc hx (fun t' _ => ⟨fun p hp => ?_, (hP t').2⟩) t ht
  by_cases hp0 : p = 0
  · subst hp0
    exact Or.inl ((hP t').1 hp)
  · exact Or.inr (Filter.Eventually.of_forall fun m =>
      structRel_loss0 c (Fin.val_zero S) h0 t' (Nat.one_le_iff_ne_zero.2 fun h => hp0 (Fin.ext h)) m)

/-- **The attention Adam limit after one step, for every loss and every S ≥ 1** (T = 1): under `Reg`, linearly
    independent tokens, η ≠ 0, 0 ≤ β₁ < 1 and ⟨x_0, k_0⟩ ≠ 0, k_0 = Σ_q κ_0 q x_q at the limit moments. -/
theorem limits_step1 [NeZero S] (hc : Reg c) (hx : LinearIndependent ℝ c.x) (hη : c.adam.η ≠ 0)
    (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1)
    (hk : ∑ b, c.x 0 b * kTok c (kapW c (mStar c 1 (Ostar c 1)) 0) b ≠ 0) (t : ℕ) (ht : t ≤ 1) :
    (∀ p, ToConst (fun _ Ws => nF (exRun c 1 Ws t).weights (Htok c 1 Ws) p) (momLim c 1 (.fm t p))) ∧
    (∀ p q, ToConst (fun _ Ws => nSc (exRun c 1 Ws t).weights (Htok c 1 Ws) p q) (momLim c 1 (.sc t p q))) ∧
    (∀ p q, ToConst (fun _ Ws => nP (exRun c 1 Ws t).weights (Htok c 1 Ws) p q)
      (causalSoftmaxRow p (fun k => momLim c 1 (.sc t p k)) q)) ∧
    (t < 1 → ∀ p q, ToConst (fun _ Ws => bPm c.dl (exRun c 1 Ws t).weights (Htok c 1 Ws) p q)
      (momLim c 1 (.dp t p q))) := by
  -- m ↦ ⟨x_0, k_0(m)⟩ is continuous: the causal softmax is 2-Lipschitz, ℓ' Lipschitz
  have hsm : ∀ p q : Fin S, Continuous fun s : Fin S → ℝ => causalSoftmaxRow p s q := fun p q =>
    (LipschitzWith.of_dist_le_mul (K := 2) fun s s' => by
      simpa [Real.dist_eq, dist_eq_norm] using AttnNet.softmaxRow_lip p q s' s).continuous
  have hcont : Continuous fun m : ℕ → ℝ => ∑ b, c.x 0 b * kTok c (kapW c m 0) b :=
    continuous_finsetSum _ fun b _ => continuous_const.mul (continuous_finsetSum _ fun q _ =>
      (continuous_finsetSum _ fun p _ => ((hsm p q).comp (continuous_pi fun k => continuous_apply _)).mul
        ((hc.dl p).continuous.comp (continuous_apply _))).mul continuous_const)
  have hnear := hcont.continuousAt.eventually_ne hk
  refine limits hc hx (fun t' ht' => ⟨fun p hp => ?_, fun hb => ?_⟩) t ht
  · obtain rfl : t' = 1 := by
      by_contra h
      exact absurd hp (not_lt.2 (base_le_fo t' (m := 11 + 10 * 1) (by omega) p))
    by_cases hp0 : p = 0
    · subst hp0
      exact Or.inl (pivot_fo1_pos0 hc hη hβ0 hβ1 le_rfl hk)
    · exact Or.inr (hnear.mono fun m hm =>
        structRel_one c (Fin.val_zero S) (Nat.one_le_iff_ne_zero.2 fun h => hp0 (Fin.ext h)) m hm)
  · exact absurd hb (not_lt.2 (base_le_bo t' (m := 11 + 10 * 1) (by omega)))

end TensorEngine.Programs.AttentionAdam.Prog
