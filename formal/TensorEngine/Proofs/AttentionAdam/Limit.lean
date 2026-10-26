/- The infinite-width limit of T executed μP Adam steps of softmax attention.

   For the consistent Lipschitz family of limit outer functions (`Ostar`, `exists_consistent`), under `Reg c` and
   `RankStableG` of the ideal NETSOR⊤+ program (the hypothesis of the moment master theorem: its vanishing pivots
   stay vanishing at finite width), the executed outputs f_tp and scores ⟨Q_tp, K_tq⟩_n after t ≤ T steps, and the
   executed attendBackP ⟨gA_tp, V_tq⟩_n for t < T, converge in probability to their expectations over the limit
   rows (`out_limit`, `score_limit`, `backP_limit`), and the attention weights to the causal softmax of the limit
   scores (`attn_limit`). The executed quantities are the program's moments by `t_steps_executed`. `RankStableG`
   follows from nonzero limit pivots of the W_O uses (`rankStable_of_pivots`); those of step 0 hold when the token
   inputs x_p are linearly independent (`pivot_fo_init`, `pivot_bo0`), so `limits_of_pivots` assumes the W_O pivots of
   the steps t ≥ 1 only. With one position and one step they hold too (`pivot_fo1`), so `limits_one_position` assumes
   none; with two or more positions and T ≥ 1 they cannot all hold (`step1_pivots_fail`). -/
import TensorEngine.Proofs.AttentionAdam.CloseInd
import TensorEngine.Proofs.AttentionAdam.Exec
import TensorEngine.Proofs.AttentionAdam.PivotWitness

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open Stab GenX Limits InProb Ops AttnNet

variable {S d : ℕ} {c : Cfg S d} {T : ℕ}

/-- The limit of the moment of slot s: its summand's expectation over the limit rows of `Ostar`. -/
def momLim (c : Cfg S d) (T : ℕ) (s : Slot S d) : ℝ :=
  ∫ ξ, psiSlot c s (uStar c T (Ostar c T) ξ) (zStar c T (Ostar c T) ξ) ∂(stdPi (K S d T))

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

open GenX InProb AttnNet Ops

variable {S d : ℕ} {c : Cfg S d} {T : ℕ}

/-- **The attention Adam limit under nonzero W_O pivots**: outputs, scores and attention weights after t ≤ T steps
    and attendBackP for t < T converge in probability to their limits. -/
theorem limits_of_pivots (hc : Reg c) (hx : LinearIndependent ℝ c.x)
    (hP : ∀ t', 1 ≤ t' → (∀ p : Fin S, idx (.fo t' p : Slot S d) < K S d T → pPiv c T (idx (.fo t' p : Slot S d))) ∧
      (idx (.bo t' : Slot S d) < K S d T → pPiv c T (idx (.bo t' : Slot S d)))) (t : ℕ) (ht : t ≤ T) :
    (∀ p, ToConst (fun _ Ws => nF (exRun c T Ws t).weights (Htok c T Ws) p) (momLim c T (.fm t p))) ∧
    (∀ p q, ToConst (fun _ Ws => nSc (exRun c T Ws t).weights (Htok c T Ws) p q) (momLim c T (.sc t p q))) ∧
    (∀ p q, ToConst (fun _ Ws => nP (exRun c T Ws t).weights (Htok c T Ws) p q)
      (causalSoftmaxRow p (fun k => momLim c T (.sc t p k)) q)) ∧
    (t < T → ∀ p q, ToConst (fun _ Ws => bPm c.dl (exRun c T Ws t).weights (Htok c T Ws) p q)
      (momLim c T (.dp t p q))) := by
  have hall : ∀ u < K S d T, IsWO S d u → pPiv c T u := by
    rintro u hu (⟨t', p, rfl⟩ | ⟨t', rfl⟩)
    · rcases Nat.eq_zero_or_pos t' with h0 | h0
      · subst h0
        exact pivot_fo_init T hc hx p
      · exact (hP t' h0).1 p hu
    · rcases Nat.eq_zero_or_pos t' with h0 | h0
      · subst h0
        refine pivot_bo0 T hc (Nat.pos_of_ne_zero fun hT => ?_)
        subst hT
        exact lt_irrefl _ hu
      · exact (hP t' h0).2 hu
  have hRS := rankStable_of_pivots hc T (outerPL_star T hc) hall
  exact ⟨fun p => out_limit hc hRS ht p, fun p q => score_limit hc hRS ht p q,
    fun p q => attn_limit hc hRS ht p q, fun h p q => backP_limit hc hRS h p q⟩

lemma major_lt_of_idx_lt {s : Slot S d} {m : ℕ} (h : idx s < base S d m) : s.major < m :=
  Nat.lt_of_mul_lt_mul_right (lt_of_le_of_lt (base_le_idx s) h)

/-- **The attention Adam limit at one position after one step, with no pivot hypothesis** (S = 1, T = 1): under
    `Reg`, x ≠ 0, η ≠ 0, β₁ ≠ 1 and a nowhere-vanishing ℓ'. -/
theorem limits_one_position {c : Cfg 1 d} (hc : Reg c) (hx : LinearIndependent ℝ c.x) (hη : c.adam.η ≠ 0)
    (hβ₁ : c.adam.β₁ ≠ 1) (hdl : ∀ f, c.dl 0 f ≠ 0) (t : ℕ) (ht : t ≤ 1) :
    (∀ p, ToConst (fun _ Ws => nF (exRun c 1 Ws t).weights (Htok c 1 Ws) p) (momLim c 1 (.fm t p))) ∧
    (∀ p q, ToConst (fun _ Ws => nSc (exRun c 1 Ws t).weights (Htok c 1 Ws) p q) (momLim c 1 (.sc t p q))) ∧
    (∀ p q, ToConst (fun _ Ws => nP (exRun c 1 Ws t).weights (Htok c 1 Ws) p q)
      (causalSoftmaxRow p (fun k => momLim c 1 (.sc t p k)) q)) ∧
    (t < 1 → ∀ p q, ToConst (fun _ Ws => bPm c.dl (exRun c 1 Ws t).weights (Htok c 1 Ws) p q)
      (momLim c 1 (.dp t p q))) := by
  refine limits_of_pivots hc hx (fun t' ht' => ⟨fun p hp => ?_, fun hb => ?_⟩) t ht
  · have := major_lt_of_idx_lt hp
    simp only [Slot.major] at this
    rw [Subsingleton.elim p 0, show t' = 1 by omega]
    exact pivot_fo1 hc hx hη hβ₁ hdl le_rfl
  · have := major_lt_of_idx_lt hb
    simp only [Slot.major] at this
    omega

end TensorEngine.Programs.AttentionAdam.Prog
