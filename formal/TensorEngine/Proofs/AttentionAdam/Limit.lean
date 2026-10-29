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
   ⟨x_0, k_0⟩ ≠ 0 (`limits_step1`). At T = 2 a use where `StructRel` fails at the limit moments has a nonzero pivot
   (`pivot_fo2`), so the dichotomy reduces to: `StructRel` false at the limit or true near it (`limits_step2`). The
   β₁ = 0 corner (`structRel_corner`: ⟨k_0, k_1⟩ = 0 is codimension one) generically has `StructRel` at the limit
   and on no neighbourhood, the open case. A nonzero step-2 determinant with β₁ > 0 or ⟨k_0, k_1⟩ ≠ 0 gives the
   condition at every position (`structRel_det_cases`); on a two-position configuration with loss at both positions
   the determinant is nonzero because f*_10 ≠ 0 (`out10_sign`), so `limits_step2` applies (`limits_step2_wit2`). -/
import TensorEngine.Proofs.AttentionAdam.CloseInd
import TensorEngine.Proofs.AttentionAdam.Exec
import TensorEngine.Proofs.AttentionAdam.PivotT
import TensorEngine.Proofs.AttentionAdam.WitnessTwo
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

/-- The attention weights and the κ_r read the moments continuously (the causal softmax is 2-Lipschitz, ℓ'
    Lipschitz). -/
lemma continuous_attnW (t : ℕ) (p q : Fin S) : Continuous fun m : ℕ → ℝ => attnW (d := d) m t p q :=
  (LipschitzWith.of_dist_le_mul (f := fun s : Fin S → ℝ => causalSoftmaxRow p s q) (K := 2) fun s s' => by
    simpa [Real.dist_eq, dist_eq_norm] using AttnNet.softmaxRow_lip p q s' s).continuous.comp
    (continuous_pi fun k => continuous_apply _)

lemma continuous_kapW (hc : Reg c) (r : ℕ) (q : Fin S) : Continuous fun m : ℕ → ℝ => kapW c m r q :=
  continuous_finsetSum _ fun p _ => (continuous_attnW r p q).mul ((hc.dl p).continuous.comp (continuous_apply _))

lemma continuous_kTok_kapW (hc : Reg c) (r : ℕ) (b : Fin d) : Continuous fun m : ℕ → ℝ => kTok c (kapW c m r) b :=
  continuous_finsetSum _ fun q _ => (continuous_kapW hc r q).mul continuous_const

lemma continuous_xk (hc : Reg c) (r : ℕ) {q : Fin S} :
    Continuous fun m : ℕ → ℝ => ∑ b, c.x q b * kTok c (kapW c m r) b :=
  continuous_finsetSum _ fun b _ => continuous_const.mul (continuous_kTok_kapW hc r b)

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
  · exact Or.inr (Filter.Eventually.of_forall fun m => structRel_of_perp hc
      (perpRel_loss0 c (Fin.val_zero S) h0 t' (Nat.one_le_iff_ne_zero.2 fun h => hp0 (Fin.ext h)) m))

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
  have hnear := (continuous_xk hc 0).continuousAt.eventually_ne hk
  refine limits hc hx (fun t' ht' => ⟨fun p hp => ?_, fun hb => ?_⟩) t ht
  · obtain rfl : t' = 1 := by
      by_contra h
      exact absurd hp (not_lt.2 (base_le_fo t' (m := 11 + 10 * 1) (by omega) p))
    by_cases hp0 : p = 0
    · subst hp0
      exact Or.inl (pivot_fo1_pos0 hc hη hβ0 hβ1 le_rfl hk)
    · exact Or.inr (hnear.mono fun m hm => structRel_of_perp hc
        (perpRel_one c (Fin.val_zero S) (Nat.one_le_iff_ne_zero.2 fun h => hp0 (Fin.ext h)) m hm))
  · exact absurd hb (not_lt.2 (base_le_bo t' (m := 11 + 10 * 1) (by omega)))

/-- A transposed use inside the program is of a step r < T. -/
lemma lt_of_bo_lt {r : ℕ} (h : idx (.bo r : Slot S d) < K S d T) : r < T := by
  by_contra hr
  exact absurd h (not_lt.2 (base_le_bo r (m := 11 + 10 * T) (by omega)))

/-- **The attention Adam limit at every T, for every loss and every S ≥ 1**: under `Reg`, linearly independent tokens,
    η ≠ 0, 0 ≤ β₁ < 1 and, at the limit moments, ⟨x_0, k_0⟩ ≠ 0, ⟨k_r, k_(r−1)⟩ ≠ 0 for 1 ≤ r ≤ T − 2 (the transposed
    pivots, `pivot_bo1`, `pivot_bo`, `not_evtRel`) and, for each step 2 ≤ t' ≤ T and position p, `StructRel c t' p`
    false at the limit moments (then the pivot is nonzero, `pivot_fo`) or true near them. -/
theorem limits_general [NeZero S] (hc : Reg c) (hx : LinearIndependent ℝ c.x) (hη : c.adam.η ≠ 0)
    (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1)
    (hk : ∑ b, c.x 0 b * kTok c (kapW c (mStar c T (Ostar c T)) 0) b ≠ 0)
    (hkk : ∀ r, 1 ≤ r → r + 2 ≤ T → ∑ b, kTok c (kapW c (mStar c T (Ostar c T)) r) b
      * kTok c (kapW c (mStar c T (Ostar c T)) (r - 1)) b ≠ 0)
    (hrel : ∀ t', 2 ≤ t' → t' ≤ T → ∀ p : Fin S, ¬ StructRel c t' p (mStar c T (Ostar c T)) ∨
      ∀ᶠ m in 𝓝 (mStar c T (Ostar c T)), StructRel c t' p m) (t : ℕ) (ht : t ≤ T) :
    (∀ p, ToConst (fun _ Ws => nF (exRun c T Ws t).weights (Htok c T Ws) p) (momLim c T (.fm t p))) ∧
    (∀ p q, ToConst (fun _ Ws => nSc (exRun c T Ws t).weights (Htok c T Ws) p q) (momLim c T (.sc t p q))) ∧
    (∀ p q, ToConst (fun _ Ws => nP (exRun c T Ws t).weights (Htok c T Ws) p q)
      (causalSoftmaxRow p (fun k => momLim c T (.sc t p k)) q)) ∧
    (t < T → ∀ p q, ToConst (fun _ Ws => bPm c.dl (exRun c T Ws t).weights (Htok c T Ws) p q)
      (momLim c T (.dp t p q))) := by
  -- the transposed pivots, by induction on the step
  have hbo : ∀ r, 1 ≤ r → idx (.bo r : Slot S d) < K S d T → pPiv c T (idx (.bo r : Slot S d)) := by
    intro r
    induction r using Nat.strong_induction_on with
    | _ r ih =>
    intro hr hK
    rcases (show r = 1 ∨ 2 ≤ r by omega) with rfl | h2
    · exact pivot_bo1 hc hx hη hβ0 hβ1 hK hk
    · obtain ⟨s, rfl⟩ : ∃ s, r = s + 1 := ⟨r - 1, by omega⟩
      have hT := lt_of_bo_lt hK
      refine pivot_bo hc hη hβ0 hβ1 hK (fun r' h1 h2' => ih r' (by omega) h1
        ((idx_lt_idx (by simp only [Slot.major]; omega)).trans hK)) (not_evtRel hc hβ0 hβ1 (by omega) ?_)
      simpa only [Nat.add_sub_cancel] using hkk s (by omega) (by omega)
  have hnear := (continuous_xk hc 0).continuousAt.eventually_ne hk
  refine limits hc hx (fun t' ht' => ⟨fun p hp => ?_, hbo t' ht'⟩) t ht
  have hT : t' ≤ T := by
    by_contra h
    exact absurd hp (not_lt.2 (base_le_fo t' (m := 11 + 10 * T) (by omega) p))
  rcases (show t' = 1 ∨ 2 ≤ t' by omega) with rfl | h2
  · by_cases hp0 : p = 0
    · subst hp0
      exact Or.inl (pivot_fo1_pos0 hc hη hβ0 hβ1 (by omega) hk)
    · exact Or.inr (hnear.mono fun m hm => structRel_of_perp hc
        (perpRel_one c (Fin.val_zero S) (Nat.one_le_iff_ne_zero.2 fun h => hp0 (Fin.ext h)) m hm))
  · exact (hrel t' h2 hT p).imp (pivot_fo hc hη hp fun r h1 h2' => hbo r h1
      ((idx_lt_base_of (by simp only [Slot.major]; omega)).trans_le (base_le_fo t' le_rfl p) |>.trans hp)) id

/-- **The attention Adam limit after two steps, for every loss and every S ≥ 1** (`limits_general` at T = 2):
    under `Reg`, linearly independent tokens, η ≠ 0, 0 ≤ β₁ < 1, ⟨x_0, k_0⟩ ≠ 0 at the limit moments, and, for each
    position p, `StructRel c 2 p` false at the limit moments or true near them. -/
theorem limits_step2 [NeZero S] (hc : Reg c) (hx : LinearIndependent ℝ c.x) (hη : c.adam.η ≠ 0)
    (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1)
    (hk : ∑ b, c.x 0 b * kTok c (kapW c (mStar c 2 (Ostar c 2)) 0) b ≠ 0)
    (hrel : ∀ p : Fin S, ¬ StructRel c 2 p (mStar c 2 (Ostar c 2)) ∨
      ∀ᶠ m in 𝓝 (mStar c 2 (Ostar c 2)), StructRel c 2 p m) (t : ℕ) (ht : t ≤ 2) :
    (∀ p, ToConst (fun _ Ws => nF (exRun c 2 Ws t).weights (Htok c 2 Ws) p) (momLim c 2 (.fm t p))) ∧
    (∀ p q, ToConst (fun _ Ws => nSc (exRun c 2 Ws t).weights (Htok c 2 Ws) p q) (momLim c 2 (.sc t p q))) ∧
    (∀ p q, ToConst (fun _ Ws => nP (exRun c 2 Ws t).weights (Htok c 2 Ws) p q)
      (causalSoftmaxRow p (fun k => momLim c 2 (.sc t p k)) q)) ∧
    (t < 2 → ∀ p q, ToConst (fun _ Ws => bPm c.dl (exRun c 2 Ws t).weights (Htok c 2 Ws) p q)
      (momLim c 2 (.dp t p q))) :=
  limits_general hc hx hη hβ0 hβ1 hk (fun r h1 h2 => absurd h2 (by omega)) (fun t' h2 h2' => by
    obtain rfl : t' = 2 := by omega
    exact hrel) t ht

/-- **A nonzero step-2 determinant gives the per-position condition of `limits_step2`** (S ≥ 2, β₁ > 0 or
    ⟨k_0, k_1⟩ ≠ 0, ⟨x_0, k_0⟩ ≠ 0 and ⟨x_0, k_0⟩⟨w_1, k_1⟩ − ⟨x_0, k_1⟩⟨w_1, k_0⟩ ≠ 0 at the limit moments, `detTwo`,
    w_1 = Σ_q P_2,1q x_q): `StructRel` fails at p ≤ 1 and holds near the limit at p ≥ 2. -/
theorem structRel_det_cases [NeZero S] (hS : 1 < S) (hc : Reg c) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1)
    (hβk : 0 < c.adam.β₁ ∨ ∑ b, kTok c (kapW c (mStar c 2 (Ostar c 2)) 0) b * kTok c (kapW c (mStar c 2 (Ostar c 2)) 1) b ≠ 0)
    (hk : ∑ b, c.x 0 b * kTok c (kapW c (mStar c 2 (Ostar c 2)) 0) b ≠ 0)
    (hdet : detTwo c hS (mStar c 2 (Ostar c 2)) ≠ 0) (p : Fin S) :
    ¬ StructRel c 2 p (mStar c 2 (Ostar c 2)) ∨ ∀ᶠ m in 𝓝 (mStar c 2 (Ostar c 2)), StructRel c 2 p m := by
  have hW : ∀ r, Continuous fun m : ℕ → ℝ =>
      ∑ b, kTok c (attnW (d := d) m 2 ⟨1, hS⟩) b * kTok c (kapW c m r) b :=
    fun r => continuous_finsetSum _ fun b _ => (continuous_finsetSum _ fun q _ =>
      (continuous_attnW 2 _ q).mul continuous_const).mul (continuous_kTok_kapW hc r b)
  have hnear := (((continuous_xk hc 0).mul (hW 1)).sub ((continuous_xk hc 1).mul (hW 0))).continuousAt.eventually_ne
    hdet
  have hperp := fun p => mt (perpRel_of_structRel_two (p := p) hc hβ0 hβ1 hβk (kTok_one_ne hdet))
  by_cases hp0 : p = 0
  · subst hp0
    exact Or.inl (hperp 0 (not_perpRel_zero c (by norm_num) hk))
  by_cases hp : p = ⟨1, hS⟩
  · subst hp
    exact Or.inl (hperp _ (not_perpRel_det hdet))
  · have h2 : 2 ≤ (p : ℕ) := by
      have a0 : (p : ℕ) ≠ 0 := fun e => hp0 (Fin.ext e)
      have a1 : (p : ℕ) ≠ 1 := fun e => hp (Fin.ext e)
      omega
    exact Or.inr (hnear.mono fun m hm => structRel_of_perp hc (perpRel_det h2 hm))

/-- **The hypotheses of `limits_step2` hold on `wit2Cfg`** (S = d = 2, ℓ'_0(f) = f − 1, ℓ'_1 ≡ 1, loss at both
    positions): `wit2_hyps` and `structRel_det_cases`. -/
theorem wit2_step2_hyps : Reg wit2Cfg ∧ LinearIndependent ℝ wit2Cfg.x ∧ wit2Cfg.adam.η ≠ 0 ∧
    0 ≤ wit2Cfg.adam.β₁ ∧ wit2Cfg.adam.β₁ < 1 ∧
    ∑ b, wit2Cfg.x 0 b * kTok wit2Cfg (kapW wit2Cfg (mStar wit2Cfg 2 (Ostar wit2Cfg 2)) 0) b ≠ 0 ∧
    ∀ p : Fin 2, ¬ StructRel wit2Cfg 2 p (mStar wit2Cfg 2 (Ostar wit2Cfg 2)) ∨
      ∀ᶠ m in 𝓝 (mStar wit2Cfg 2 (Ostar wit2Cfg 2)), StructRel wit2Cfg 2 p m := by
  obtain ⟨hc, hx, hη, hβ0, hβ1, hβ, hk, hdet⟩ := wit2_hyps
  exact ⟨hc, hx, hη, hβ0, hβ1, hk, structRel_det_cases (by norm_num) hc hβ0 hβ1 (Or.inl hβ) hk hdet⟩

/-- **The two-position limit after two steps with loss at both positions** (`limits_step2` on `wit2Cfg`). -/
theorem limits_step2_wit2 (t : ℕ) (ht : t ≤ 2) :
    (∀ p, ToConst (fun _ Ws => nF (exRun wit2Cfg 2 Ws t).weights (Htok wit2Cfg 2 Ws) p) (momLim wit2Cfg 2 (.fm t p))) ∧
    (∀ p q, ToConst (fun _ Ws => nSc (exRun wit2Cfg 2 Ws t).weights (Htok wit2Cfg 2 Ws) p q) (momLim wit2Cfg 2 (.sc t p q))) ∧
    (∀ p q, ToConst (fun _ Ws => nP (exRun wit2Cfg 2 Ws t).weights (Htok wit2Cfg 2 Ws) p q)
      (causalSoftmaxRow p (fun k => momLim wit2Cfg 2 (.sc t p k)) q)) ∧
    (t < 2 → ∀ p q, ToConst (fun _ Ws => bPm wit2Cfg.dl (exRun wit2Cfg 2 Ws t).weights (Htok wit2Cfg 2 Ws) p q)
      (momLim wit2Cfg 2 (.dp t p q))) := by
  obtain ⟨hc, hx, hη, hβ0, hβ1, hk, hrel⟩ := wit2_step2_hyps
  exact limits_step2 hc hx hη hβ0 hβ1 hk hrel t ht

/-- **The hypotheses of `limits_general` are satisfiable at every S ≥ 1 and every T**, by position-0 loss
    (`pos0Cfg`, a case `limits_pos0` covers): every k_r = κ_r,0 x_0 with κ_r,0 ≠ 0, so ⟨k_r, k_(r−1)⟩ ≠ 0, `StructRel`
    holds at every p ≠ 0 and every moment vector, and fails at p = 0 at the limit moments (`not_structRel_zero`). -/
theorem general_witness (S : ℕ) [NeZero S] : ∃ c : Cfg S S, Reg c ∧ LinearIndependent ℝ c.x ∧ c.adam.η ≠ 0 ∧
    0 ≤ c.adam.β₁ ∧ c.adam.β₁ < 1 ∧ ∀ T, ∑ b, c.x 0 b * kTok c (kapW c (mStar c T (Ostar c T)) 0) b ≠ 0 ∧
      (∀ r, 1 ≤ r → r + 2 ≤ T → ∑ b, kTok c (kapW c (mStar c T (Ostar c T)) r) b
        * kTok c (kapW c (mStar c T (Ostar c T)) (r - 1)) b ≠ 0) ∧
      ∀ t', 2 ≤ t' → t' ≤ T → ∀ p : Fin S, ¬ StructRel c t' p (mStar c T (Ostar c T)) ∨
        ∀ᶠ m in 𝓝 (mStar c T (Ostar c T)), StructRel c t' p m := by
  have hk : ∀ κ : Fin S → ℝ, kTok (pos0Cfg S) κ = κ := fun κ => funext fun b => by
    simp [kTok, pos0Cfg, Pi.single_apply]
  have hκ : ∀ (m : ℕ → ℝ) r q, q ≠ 0 → kapW (pos0Cfg S) m r q = 0 := fun m r q hq => sum_eq_zero fun p _ => by
    by_cases hp : p = 0
    · subst hp
      rw [attnW, causalSoftmaxRow_masked _ _ _ fun h => hq (le_antisymm h (Fin.zero_le _)), zero_mul]
    · simp [pos0Cfg, hp]
  have h0 : ∀ (m : ℕ → ℝ) r, kapW (pos0Cfg S) m r 0 ≠ 0 := fun m r => by
    unfold kapW
    rw [Fintype.sum_eq_single 0 fun p hp => by simp [pos0Cfg, hp]]
    simpa [pos0Cfg, attnW] using mul_ne_zero (softmax_diag_pos (0 : Fin S) _).ne' (GenX.ylogistic_ne_zero one_ne_zero
      (m (idx (.fm r 0 : Slot S S))))
  have hx0 : ∀ (m : ℕ → ℝ) r, ∑ b, (pos0Cfg S).x 0 b * kTok (pos0Cfg S) (kapW (pos0Cfg S) m r) b ≠ 0 :=
    fun m r => by
      rw [hk]
      simpa [pos0Cfg, Pi.single_apply] using h0 m r
  have hβ : 0 ≤ (pos0Cfg S).adam.β₁ ∧ (pos0Cfg S).adam.β₁ < 1 := by norm_num [pos0Cfg, witAdam]
  refine ⟨pos0Cfg S, pos0Cfg_reg, (Pi.basisFun ℝ (Fin S)).linearIndependent, by norm_num [pos0Cfg, witAdam],
    hβ.1, hβ.2, fun T => ⟨hx0 _ 0, fun r _ _ => ?_, fun t' h2 _ p => ?_⟩⟩
  · rw [hk, hk, Fintype.sum_eq_single 0 fun b hb => by rw [hκ _ _ _ hb, zero_mul]]
    exact mul_ne_zero (h0 _ _) (h0 _ _)
  · by_cases hp : p = 0
    · subst hp
      exact Or.inl (not_structRel_zero pos0Cfg_reg hβ.1 hβ.2 (by omega) (hx0 _ _))
    · exact Or.inr (Filter.Eventually.of_forall fun m => structRel_of_perp pos0Cfg_reg
        (perpRel_loss0 _ (Fin.val_zero S) (fun p' hp' => by simp [pos0Cfg, hp']) t'
          (Nat.one_le_iff_ne_zero.2 fun h => hp (Fin.ext h)) m))

/-- **The hypotheses of `limits_step2` are satisfiable at every S ≥ 1** (`general_witness` at T = 2). -/
theorem step2_witness (S : ℕ) [NeZero S] : ∃ c : Cfg S S, Reg c ∧ LinearIndependent ℝ c.x ∧ c.adam.η ≠ 0 ∧
    0 ≤ c.adam.β₁ ∧ c.adam.β₁ < 1 ∧ ∑ b, c.x 0 b * kTok c (kapW c (mStar c 2 (Ostar c 2)) 0) b ≠ 0 ∧
    ∀ p : Fin S, ¬ StructRel c 2 p (mStar c 2 (Ostar c 2)) ∨
      ∀ᶠ m in 𝓝 (mStar c 2 (Ostar c 2)), StructRel c 2 p m := by
  obtain ⟨c, hc, hx, hη, hβ0, hβ1, h⟩ := general_witness S
  exact ⟨c, hc, hx, hη, hβ0, hβ1, (h 2).1, (h 2).2.2 2 le_rfl le_rfl⟩

end TensorEngine.Programs.AttentionAdam.Prog
