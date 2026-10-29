/- The infinite-width limit of T executed μP Adam steps of softmax attention, for every S, T and every Lipschitz loss.

   The executed program is compared with the frozen ideal program (`idX`: its inputs read the limit moments m*), which
   is moment-free, so the master theorem holds for it with no rank hypothesis (`ideal_rows_lln`), with the limit rows
   of the consistent Lipschitz family of limit outer functions (`Ostar`, `exists_consistent`). Every executed column,
   event and moment is close to the frozen one (`good_all`: the executed moments converge to m*), so under `Reg c`
   the executed outputs f_tp and scores ⟨Q_tp, K_tq⟩_n after t ≤ T steps, and the executed attendBackP ⟨gA_tp, V_tq⟩_n
   for t < T, converge in probability to their expectations over the limit rows (`out_limit`, `score_limit`,
   `backP_limit`), and the attention weights to the causal softmax of the limit scores (`attn_limit`); `limits`
   collects them. The executed quantities are the program's moments by `t_steps_executed`. No pivot is assumed: the
   ideal program with its own moments is degenerate for S ≥ 2 (`step1_pivot_vanishes`), the frozen one needs none. -/
import TensorEngine.Proofs.AttentionAdam.CloseInd
import TensorEngine.Proofs.AttentionAdam.Exec
import TensorEngine.Proofs.AttentionAdam.MomLim

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open Stab GenX Limits InProb Ops AttnNet

variable {S d : ℕ} {c : Cfg S d} {T : ℕ}

variable (hc : Reg c)
include hc

/-- Every executed moment inside the program converges in probability to its limit. -/
theorem mom_limit {s : Slot S d} (hs : IsMom s) (hK : idx s < K S d T) :
    ToConst (mE c T s) (momLim c T s) :=
  ToConst.of_toZero (Y' := mI c T (Ostar c T) s) (by simpa [ToConst, mI, mStar_momLim hc hK] using toZero_zero)
    ((good_all hc (outerPL_star T hc) (consistent_star c T)).mom s hs hK)

/-- **The executed outputs converge in probability.** -/
theorem out_limit {t : ℕ} (ht : t ≤ T) (p : Fin S) :
    ToConst (fun _ Ws => nF (exRun c T Ws t).weights (Htok c T Ws) p) (momLim c T (.fm t p)) := by
  have h := mom_limit hc (s := .fm t p) trivial (idx_lt_K T (by simp only [Slot.major]; omega))
  refine fun ε hε => (h ε hε).congr' (Filter.Eventually.of_forall fun _ => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq, ((t_steps_executed c T Ws).2.2 t ht).1 p]
  rfl

/-- **The executed scores converge in probability.** -/
theorem score_limit {t : ℕ} (ht : t ≤ T) (p q : Fin S) :
    ToConst (fun _ Ws => nSc (exRun c T Ws t).weights (Htok c T Ws) p q) (momLim c T (.sc t p q)) := by
  have h := mom_limit hc (s := .sc t p q) trivial (idx_lt_K T (by simp only [Slot.major]; omega))
  refine fun ε hε => (h ε hε).congr' (Filter.Eventually.of_forall fun _ => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq, ((t_steps_executed c T Ws).2.2 t ht).2.1 p q]
  rfl

/-- **The executed attendBackP moments converge in probability** (t < T). -/
theorem backP_limit {t : ℕ} (ht : t < T) (p q : Fin S) :
    ToConst (fun _ Ws => bPm c.dl (exRun c T Ws t).weights (Htok c T Ws) p q) (momLim c T (.dp t p q)) := by
  have h := mom_limit hc (s := .dp t p q) trivial (idx_lt_K T (by simp only [Slot.major]; omega))
  refine fun ε hε => (h ε hε).congr' (Filter.Eventually.of_forall fun _ => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq, ((t_steps_executed c T Ws).2.2 t ht.le).2.2.2.2.2 ht p q]
  rfl

/-- **The executed attention weights converge in probability** to the causal softmax of the limit scores. -/
theorem attn_limit {t : ℕ} (ht : t ≤ T) (p q : Fin S) :
    ToConst (fun _ Ws => nP (exRun c T Ws t).weights (Htok c T Ws) p q)
      (causalSoftmaxRow p (fun k => momLim c T (.sc t p k)) q) := by
  have hs : InProb.ToZero (M := K S d T + 4) fun n Ws => ∑ k, |nSc (exRun c T Ws t).weights (Htok c T Ws) p k
      - momLim c T (.sc t p k)| :=
    toZero_sum _ fun k _ => toZero_of_le (fun _ _ => le_of_eq (abs_abs _)) (score_limit hc ht p k)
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

/-- **The attention Adam limit**: under `Reg`, the outputs, scores and attention weights after t ≤ T steps and
    attendBackP for t < T converge in probability to their limits. -/
theorem limits (hc : Reg c) (t : ℕ) (ht : t ≤ T) :
    (∀ p, ToConst (fun _ Ws => nF (exRun c T Ws t).weights (Htok c T Ws) p) (momLim c T (.fm t p))) ∧
    (∀ p q, ToConst (fun _ Ws => nSc (exRun c T Ws t).weights (Htok c T Ws) p q) (momLim c T (.sc t p q))) ∧
    (∀ p q, ToConst (fun _ Ws => nP (exRun c T Ws t).weights (Htok c T Ws) p q)
      (causalSoftmaxRow p (fun k => momLim c T (.sc t p k)) q)) ∧
    (t < T → ∀ p q, ToConst (fun _ Ws => bPm c.dl (exRun c T Ws t).weights (Htok c T Ws) p q)
      (momLim c T (.dp t p q))) :=
  ⟨fun p => out_limit hc ht p, fun p q => score_limit hc ht p q, fun p q => attn_limit hc ht p q,
    fun h p q => backP_limit hc h p q⟩

end TensorEngine.Programs.AttentionAdam.Prog
