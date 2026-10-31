/- The infinite-width limit of T executed Adam steps of an AdamNet, for every network of the IR (the Tensor Programs
   IVb limit of `AttentionAdam.Prog.limits`, for the general IR).

   The executed program is compared with the frozen ideal program (`idX`) of the consistent Lipschitz family `Ostar`
   (`Close.lean`). By induction over the slots (`good_succ`) every executed column, event and moment is close to the
   ideal one: a G-var by the program stability theorem `GenX.rows_close` (its input is close once the earlier columns
   are: `input_close`); a use event because the executed outer average is close to the same average over the ideal rows,
   which is close to its limit, which IS the ideal event (consistency: `RowsLLN.outer_close`, `idealZ_use`); a moment
   because the executed one, an average of products of close rows, is close to the average over the ideal rows
   (`avg_mul_close`), which converges to the limit moment (`toConst_avgI`). Then the executed network's moments
   converge to the limit moments (`mom_limit`) and every degree-1 pseudo-Lipschitz average of the executed network's row
   expressions converges to its expectation over the limit rows (`avg_limit`), by `exec_eq`. -/
import TensorEngine.Proofs.AdamNet.Close
import TensorEngine.Proofs.AdamNet.ExecEq

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX InProb
open Limits (PseudoLipschitz)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat] {net : Net Tag Mat Vec} {T : ℕ}
  {Of : net.OuterFns}

namespace Net

/-- An event that is 0 on both programs is close. -/
lemma CQ_ev_zero {e : ℕ} (h1 : ∀ n Ws (i : Fin n), net.aZ T Ws i e = 0)
    (h2 : ∀ n Ws (i : Fin n), net.idZ T Of Ws i e = 0) : net.CQ T Of fun _ z => z e := by
  refine close_of_eq ?_ ?_ (close_refl (M := net.nMat T) fun _ _ _ => (0 : ℝ))
  · funext n Ws i
    exact h1 n Ws i
  · funext n Ws i
    exact h2 n Ws i

/-- A constant row functional is close. -/
lemma CQ_const (c : ℝ) : net.CQ T Of fun _ _ => c := rowClose_const c

section Ind

variable (hreg : net.Reg) (hwf : net.WF) (hO : net.OuterPL Of) (hcons : net.Consistent T Of)
include hreg hwf hO hcons

omit hcons in
/-- The moment at the slot B < K converges to the limit moment once everything below B is close. -/
lemma mom_succ {B : ℕ} (hB : B < net.K T) (hG : net.Good T Of B) :
    ToZero fun n Ws => net.mE T B n Ws - net.mI T Of B n Ws := by
  have hz : (∀ u z, net.psiR u z B = 0) → ToZero fun n Ws => net.mE T B n Ws - net.mI T Of B n Ws := fun h0 =>
    mom_close hreg hwf hO hB (q := fun _ _ => 0) (q' := fun _ _ => 0) (fun u z => by simp [h0 u z])
      (CQ_const 0) (CQ_const 0) (genPL_const 0) (genPL_const 0)
  rcases hl : net.lab B with _ | ⟨a, t⟩
  · exact hz fun u z => by simp only [psiR, hl]
  · obtain rfl := slot_of_lab hl
    have he := hreg.ins a
    have hR := hwf a
    rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · exact hz fun u z => by simp only [psiR, hl, hi]
    · exact hz fun u z => by simp only [psiR, hl, hi]
    · exact hz fun u z => by simp only [psiR, hl, hi]
    · rw [hi] at he hR
      exact mom_close hreg hwf hO hB (q := fun u z => net.reR u z t e) (q' := fun u z => net.reR u z t e')
        (fun u z => psiR_mom hi) (CQ_reR_rank hreg hwf hO hG le_rfl he.1 hR.1)
        (CQ_reR_rank hreg hwf hO hG le_rfl he.2 hR.2) (genPL_reR hreg t he.1) (genPL_reR hreg t he.2)

/-- The event at the slot B < K is close once everything below B is. -/
lemma ev_succ {B : ℕ} (hB : B < net.K T) (hG : net.Good T Of B) : net.CQ T Of fun _ z => z B := by
  rcases hl : net.lab B with _ | ⟨a, t⟩
  · exact CQ_ev_zero (fun n Ws i => aZ_none Ws hwf hl i) fun n Ws i => idealZ_none hl _ _
  · obtain rfl := slot_of_lab hl
    have he := hreg.ins a
    have hR := hwf a
    rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · rw [hi] at he hR
      exact (rowsLLN hreg hO).outer_close (R := fun d u z => net.oRow k false e t u z d)
        (fun d => genPL_oRow hreg k false he t d) (fun d => CQ_oRow hreg hwf hO hG le_rfl k false he hR d)
        (net.oQ_regular hreg k t).1 (net.oQ_regular hreg k t).2 (fun n Ws i => aZ_fwd T Ws hwf hi i)
        fun n Ws i => idealZ_use hcons (Or.inl ⟨hi, rfl⟩) _ _
    · rw [hi] at he hR
      exact (rowsLLN hreg hO).outer_close (R := fun d u z => net.oRow k true e t u z d)
        (fun d => genPL_oRow hreg k true he t d) (fun d => CQ_oRow hreg hwf hO hG le_rfl k true he hR d)
        (net.oQ_regular hreg k t).1 (net.oQ_regular hreg k t).2 (fun n Ws i => aZ_bwd T Ws hwf hi i)
        fun n Ws i => idealZ_use hcons (Or.inr ⟨hi, rfl⟩) _ _
    · exact CQ_ev_zero (fun n Ws i => aZ_row Ws hwf hi t i) fun n Ws i => idealZ_row hi t _ _
    · exact rowClose_ev (mom_succ hreg hwf hO hB hG) (fun n Ws i => aZ_mom T Ws hwf hi i)
        fun n Ws i => idealZ_mom hi t _ _

/-- The slot B < K is close once everything below B is and its column is. -/
lemma good_succ {B : ℕ} (hB : B < net.K T) (hG : net.Good T Of B) (hcol : net.CQ T Of fun u _ => u B) :
    net.Good T Of (B + 1) := by
  refine ⟨fun b hb => ?_, fun e he => ?_, fun j hj => ?_⟩
  · rcases (show b < B ∨ b = B by omega) with h | rfl
    · exact hG.col b h
    · exact hcol
  · rcases (show e < B ∨ e = B by omega) with h | rfl
    · exact hG.ev e h
    · exact ev_succ hreg hwf hO hcons hB hG
  · rcases (show j < B ∨ j = B by omega) with h | rfl
    · exact hG.mom j h
    · exact mom_succ hreg hwf hO hB hG

/-- With the columns below B close, everything below B is close. -/
lemma good_of_cols : ∀ B ≤ net.K T, (∀ b < B, net.CQ T Of fun u _ => u b) → net.Good T Of B
  | 0, _, _ => ⟨fun _ h => absurd h (Nat.not_lt_zero _), fun _ h => absurd h (Nat.not_lt_zero _),
      fun _ h => absurd h (Nat.not_lt_zero _)⟩
  | B + 1, hB, hcols => good_succ hreg hwf hO hcons (by omega)
      (good_of_cols B (by omega) fun b hb => hcols b (by omega)) (hcols B (by omega))

/-- **Every input of the executed program is close to the ideal one** once the earlier G-vars are. -/
theorem input_close {k : ℕ} (hk : k < net.K T) (hcols : ∀ b < k, net.CQ T Of fun u _ => u b) :
    net.CQ T Of fun u z => net.phiR u z k := by
  have hG := good_of_cols hreg hwf hO hcons k hk.le hcols
  have h1 : (∀ u z, net.phiR u z k = 1) → net.CQ T Of fun u z => net.phiR u z k := fun h0 => by
    have : (fun u z => net.phiR u z k) = fun _ _ => 1 := funext fun u => funext fun z => h0 u z
    rw [this]
    exact CQ_const 1
  rcases hl : net.lab k with _ | ⟨a, t⟩
  · exact h1 fun u z => by simp only [phiR, hl]
  · obtain rfl := slot_of_lab hl
    have he := hreg.ins a
    have hR := hwf a
    rcases hi : net.ins a with ⟨k', e⟩ | ⟨k', e⟩ | e | ⟨e, e'⟩
    · rw [hi] at he hR
      have : (fun u z => net.phiR u z (net.slot a t)) = fun u z => net.reR u z t e :=
        funext fun u => funext fun z => phiR_fwd hi
      rw [this]
      exact CQ_reR_rank hreg hwf hO hG le_rfl he hR
    · rw [hi] at he hR
      have : (fun u z => net.phiR u z (net.slot a t)) = fun u z => net.reR u z t e :=
        funext fun u => funext fun z => phiR_bwd hi
      rw [this]
      exact CQ_reR_rank hreg hwf hO hG le_rfl he hR
    · exact h1 fun u z => by simp only [phiR, hl, hi]
    · exact h1 fun u z => by simp only [phiR, hl, hi]

/-- **Every G-var of the executed program is close to the ideal one.** -/
theorem gvars_close : ∀ b < net.K T, net.CQ T Of fun u _ => u b :=
  rows_close (net.pMat T) net.pTr (fun k u z => net.phiR u z k) (fun Ws _ hk j => xin_Xexec T Ws hwf hk.le j)
    (fun Ws _ hk j => xin_ideal Ws hwf hk j) fun _ hk hcol => input_close hreg hwf hO hcons hk hcol

/-- **Everything of the executed program is close to the ideal one.** -/
theorem good_all : net.Good T Of (net.K T) :=
  good_of_cols hreg hwf hO hcons _ le_rfl (gvars_close hreg hwf hO hcons)

end Ind

/-! ### The executed network -/

/-- Variables that agree for n ≥ 1 have the same limit in probability. -/
lemma toConst_congr_pos {M : ℕ} {X X' : RV M} {c : ℝ} (h : ∀ n, 0 < n → ∀ Ws, X n Ws = X' n Ws)
    (hX' : ToConst X' c) : ToConst X c := fun ε hε =>
  (hX' ε hε).congr' (Filter.eventually_atTop.2 ⟨1, fun n hn => by
    congr 1
    ext Ws
    simp only [Set.mem_ofPred_eq, h n hn Ws]⟩)

variable (hreg : net.Reg) (hwf : net.WF)
include hreg hwf

/-- **The executed moments converge in probability** to the limit moments, for every instruction and every step
    t ≤ T. -/
theorem mom_limit {t : ℕ} (ht : t ≤ T) (a : Tag) :
    ToConst (M := net.nMat T) (fun _ Ws => net.momW (net.exRun T Ws t).W (net.exRun T Ws t).w a)
      (net.momR (net.mStar T (net.Ostar T)) t a) := by
  have hG := good_all hreg hwf (outerPL_star T hreg) (consistent_star T hwf)
  have hexec : ∀ n (hn : 0 < n) (Ws : Idx (net.nMat T) n → ℝ),
      net.momW (net.exRun T Ws t).W (net.exRun T Ws t).w a = net.momR (net.aZ T Ws ⟨0, hn⟩) t a :=
    fun n hn Ws => (exec_eq hwf ht Ws ⟨0, hn⟩).2.1 a
  rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
  · refine toConst_congr_pos (X' := fun _ _ => 0) (fun n hn Ws => (hexec n hn Ws).trans ?_) ?_
    · simp only [momR, hi]
    · simpa [momR, hi] using toConst_const (M := net.nMat T) 0
  · refine toConst_congr_pos (X' := fun _ _ => 0) (fun n hn Ws => (hexec n hn Ws).trans ?_) ?_
    · simp only [momR, hi]
    · simpa [momR, hi] using toConst_const (M := net.nMat T) 0
  · refine toConst_congr_pos (X' := fun _ _ => 0) (fun n hn Ws => (hexec n hn Ws).trans ?_) ?_
    · simp only [momR, hi]
    · simpa [momR, hi] using toConst_const (M := net.nMat T) 0
  · refine toConst_congr_pos (X' := net.mE T (net.slot a t)) (fun n hn Ws => (hexec n hn Ws).trans ?_) ?_
    · simp only [momR, hi]
      exact aZ_mom T Ws hwf hi _
    · simp only [momR, hi]
      exact ToConst.of_toZero (toConst_mI _) (hG.mom _ (slot_lt_K ht a))

/-- **Every degree-1 pseudo-Lipschitz average of the executed network's row expressions converges in probability** to
    its expectation over the limit rows. -/
theorem avg_limit {D : ℕ} (sel : Fin D → RE Tag Vec × ℕ) (hsel : ∀ d, (sel d).1.Reg net.Bdd ∧ (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := net.nMat T)
      (fun n Ws => (∑ i, f fun d =>
        net.reW (net.exRun T Ws (sel d).2).W (net.exRun T Ws (sel d).2).w (sel d).1 i) / n)
      (∫ ξ, f (fun d => net.reR (net.uStar T (net.Ostar T) ξ) (net.zStar T (net.Ostar T) ξ) (sel d).2 (sel d).1)
        ∂(stdPi (net.K T))) := by
  have hO := outerPL_star T hreg
  have hG := good_all hreg hwf hO (consistent_star T hwf)
  have h := (rowsLLN hreg hO).avg_transfer (q := fun d u z => net.reR u z (sel d).2 (sel d).1)
    (fun d => genPL_reR hreg _ (hsel d).1) (fun d => CQ_reR_all hreg hwf hO hG
      (fun b => slot_lt_K (hsel d).2 b) (fun v => vslot_lt_K T v) (hsel d).1) hf
  have e : (fun n (Ws : Idx (net.nMat T) n → ℝ) => (∑ i, f fun d =>
      net.reW (net.exRun T Ws (sel d).2).W (net.exRun T Ws (sel d).2).w (sel d).1 i) / n) =
      fun (n : ℕ) (Ws : Idx (net.nMat T) n → ℝ) =>
        (∑ i, f fun d => net.reR (net.aA T Ws i) (net.aZ T Ws i) (sel d).2 (sel d).1) / n := by
    funext n Ws
    simp only [reW_exRun hwf (hsel _).2]
  rw [e]
  exact h

end Net

end TensorEngine.Programs.AdamNet
