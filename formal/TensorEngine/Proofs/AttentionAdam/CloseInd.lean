/- Closeness of the executed and the ideal attention Adam programs: the induction over the program's indices
   (mirrors `AdamMlp.CloseInd`).

   With the columns below B close, so is everything below B (`good_of_cols`): the event at index e is close once
   everything below e is: an outer event because the executed outer average is close to the same average over the
   ideal rows, which is close to its limit, which IS the ideal event (consistency: `GenX.RowsLLN.outer_close`); a moment because the executed one, an average of products of close rows, is
   close to the same average over the ideal rows (`avg_mul_close`), which converges to the frozen ideal event m*
   (`toConst_avgI`). Then every input is close (`input_close`), every G-var column is close by the program
   stability theorem (`GenX.rows_close`), and so is every event of the program (`good_all`). -/
import TensorEngine.Proofs.AttentionAdam.CloseRows
import TensorEngine.Proofs.Programs.Adam.OuterClose

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open Stab GenX Limits InProb

variable {S d : ℕ} {c : Cfg S d} [AdamMlp.Plan c.adam] {T : ℕ} {Of : OuterFns S}

section Ind

variable (hc : EntryReg c) (hO : OuterPL Of) (hcons : Consistent c T Of)
include hc hO hcons

omit hO hcons in
lemma Q_lipT (t : ℕ) : ∃ L B, 0 ≤ L ∧ 0 ≤ B ∧ OuterLipT (Q c t) L B := by
  obtain ⟨B, hB⟩ := Uf_bound hc t
  obtain ⟨L, hL0, hL⟩ := Uf_lip hc t
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hB 0)
  exact ⟨L, B, hL0, hB0, AdamMlp.adam_lipT (Uf c t) hL0 hB0 hB hL iA iB (iC t)⟩

/-- The executed outer event of (o, t, p) is close to the ideal one once its row coordinates are. -/
lemma close_outer_event (o : Outer S) (t : ℕ) (hR : ∀ k, CQ c T Of fun u z => oRow c o t u z k) :
    CQ c T Of fun _ z => z (idx (oSlot o t : Slot S d)) :=
  (rowsLLN hc T hO).outer_close (genPL_oRow hc o t) hR (Q_lipT hc t) (regular_Q hc t)
    (fun _ Ws i => by
      rw [aZ_idx]
      cases o
      · exact evSlot_zf c _ _ _ _ _ i
      · exact evSlot_za c _ _ _ i)
    fun _ Ws i => idZ_outer c T Of Ws hcons o t i

omit hcons in
/-- The executed moment converges to the limit moment once its two factors are close: it is close to the average
    over the ideal rows, which converges to m* (`toConst_avgI`). -/
lemma mom_close {s : Slot S d} (hs : idx s < K S d T) {q q' : (ℕ → ℝ) → (ℕ → ℝ) → ℝ}
    (he : ∀ u z, psiSlot c s u z = q u z * q' u z) (hq : CQ c T Of q) (hq' : CQ c T Of q') (hqPL : GenPL q)
    (hqPL' : GenPL q') : ToZero fun n Ws => mE c T s n Ws - mI c T Of s n Ws := by
  have h := avg_mul_close hq hq' ((rowsLLN hc T hO).msBdd hqPL) ((rowsLLN hc T hO).msBdd hqPL')
  have h1 : ToZero fun n Ws => mE c T s n Ws - avgI c T Of s n Ws :=
    toZero_of_le (fun n Ws => le_of_eq (by simp only [mE, avgI, he])) h
  refine toZero_of_le (fun n Ws => le_of_eq (congrArg _ ?_)) (toZero_add h1 (toConst_avgI hc hO s hs))
  simp only [mI]
  ring

/-- The event at index B < K is close once everything below B is. -/
lemma good_succ {B : ℕ} (hB : B < K S d T) (hG : Good c T Of B) (hcol : CQ c T Of fun u _ => u B) :
    Good c T Of (B + 1) := by
  have hzero : (∀ n (Ws : Idx (K S d T + 4) n → ℝ) i, aZ c T Ws i B = 0) →
      (∀ n (Ws : Idx (K S d T + 4) n → ℝ) i, idZ c T Of Ws i B = 0) → CQ c T Of fun _ z => z B := by
    intro h1 h2
    refine close_of_eq ?_ ?_ (close_refl (M := K S d T + 4) fun _ _ _ => (0 : ℝ))
    · funext n Ws i; exact h1 n Ws i
    · funext n Ws i; exact h2 n Ws i
  have hGs : ∀ s : Slot S d, idx s = B → Good c T Of (base S d s.major) := fun s hs =>
    hG.mono (hs ▸ base_le_idx s)
  -- the moment at B, if B is a moment slot
  have hmom : ∀ s : Slot S d, IsMom s → idx s = B →
      ToZero fun n Ws => mE c T s n Ws - mI c T Of s n Ws := by
    intro s hs hsB
    have hg := hGs s hsB
    cases s with
    | sc t p q =>
        simp only [Slot.major] at hg
        exact mom_close hc hO (hsB ▸ hB) (fun u z => rfl) (CQ_xR hg 0 p) (CQ_xR hg 1 q) (genPL_xR 0 t p)
          (genPL_xR 1 t q)
    | fm t p =>
        simp only [Slot.major] at hg
        exact mom_close hc hO (hsB ▸ hB) (fun u z => rfl) (CQ_vR hc hO (hg.below (by omega)))
          (CQ_yR hg p) (genPL_vR hc t) (genPL_yR t p)
    | dp t p q =>
        simp only [Slot.major] at hg
        exact mom_close hc hO (hsB ▸ hB) (fun u z => rfl) (CQ_gAR hc hO hg p) (CQ_xR (hg.below (by omega)) 2 q)
          (genPL_gAR hc t p) (genPL_xR 2 t q)
    | _ => exact absurd hs id
  have hev : CQ c T Of fun _ z => z B := by
    rcases hd : dec (S := S) (d := d) B with _ | s
    · refine hzero (fun n Ws i => ?_) (fun n Ws i => ?_)
      · show execZ c _ B i = 0
        rw [execZ_eq]
        simp only [evExec, hd, Pi.zero_apply]
      · show idealZ c Of _ _ B = 0
        rw [idealZ_eq]
        simp only [evIdeal, hd]
    · have hsB := idx_of_dec hd
      have hg := hGs s hsB
      subst hsB
      cases s with
      | zf μ t p =>
          exact close_outer_event hc hO hcons (.fwd μ p) t fun k =>
            CQ_oRow hc hO (.fwd μ p) hg k
      | za t =>
          exact close_outer_event hc hO hcons .bwd t fun k =>
            CQ_oRow hc hO .bwd hg k
      | sc t p q =>
          exact rowClose_ev (hmom (.sc t p q) trivial rfl) (fun _ Ws i => aZ_mom (s := Slot.sc t p q) trivial Ws i)
            fun _ Ws i => idZ_mom c T Of Ws (s := Slot.sc t p q) trivial i
      | fm t p =>
          exact rowClose_ev (hmom (.fm t p) trivial rfl) (fun _ Ws i => aZ_mom (s := Slot.fm t p) trivial Ws i)
            fun _ Ws i => idZ_mom c T Of Ws (s := Slot.fm t p) trivial i
      | dp t p q =>
          exact rowClose_ev (hmom (.dp t p q) trivial rfl) (fun _ Ws i => aZ_mom (s := Slot.dp t p q) trivial Ws i)
            fun _ Ws i => idZ_mom c T Of Ws (s := Slot.dp t p q) trivial i
      | _ =>
          refine hzero (fun n Ws i => ?_) (fun n Ws i => ?_)
          · rw [aZ_idx]
            simp [evSlot, psiSlot]
          · show idealZ c Of _ _ _ = 0
            rw [idealZ_eq]
            simp only [evIdeal, dec_idx, evIdealSlot]
  refine ⟨fun b hb => ?_, fun e he => ?_, fun s hs hsB => ?_⟩
  · rcases (show b < B ∨ b = B by omega) with h | rfl
    · exact hG.col b h
    · exact hcol
  · rcases (show e < B ∨ e = B by omega) with h | rfl
    · exact hG.ev e h
    · exact hev
  · rcases (show idx s < B ∨ idx s = B by omega) with h | h
    · exact hG.mom s hs h
    · exact hmom s hs h

/-- With the columns below B close, everything below B is close. -/
lemma good_of_cols : ∀ B ≤ K S d T, (∀ b < B, CQ c T Of fun u _ => u b) → Good c T Of B
  | 0, _, _ => ⟨fun _ h => absurd h (Nat.not_lt_zero _), fun _ h => absurd h (Nat.not_lt_zero _),
      fun _ _ h => absurd h (Nat.not_lt_zero _)⟩
  | B + 1, hB, hcols => good_succ hc hO hcons (by omega)
      (good_of_cols B (by omega) fun b hb => hcols b (by omega)) (hcols B (by omega))

/-- **Every input of the executed program is close to the ideal one** once the earlier G-vars are. -/
theorem input_close {k : ℕ} (hk : k < K S d T) (hcols : ∀ b < k, CQ c T Of fun u _ => u b) :
    CQ c T Of (phiRow c k) := by
  have hG := good_of_cols hc hO hcons k hk.le hcols
  rcases hd : dec (S := S) (d := d) k with _ | s
  · refine close_of_eq ?_ ?_ (close_refl (M := K S d T + 4) fun _ _ _ => (1 : ℝ))
    · funext n Ws i; simp only [phiRow, hd]
    · funext n Ws i; simp only [phiRow, hd]
  · have hsk := idx_of_dec hd
    subst hsk
    have he : phiRow c (idx s) = phiSlot c s := by funext u z; exact phiRow_idx c s u z
    rw [he]
    exact CQ_phiSlot hc hO s (hG.mono (base_le_idx s))

/-- **Every G-var of the executed program is close to the ideal one.** -/
theorem gvars_close : ∀ b < K S d T, CQ c T Of fun u _ => u b :=
  rows_close (aMat S d T) (aTr S d) (phiRow c) (fun Ws _ hk j => xin_Xexec c T Ws hk.le j)
    (fun Ws _ hk j => xin_ideal c T Of Ws hk j) fun _ hk hcol => input_close hc hO hcons hk hcol

/-- **Everything of the executed program is close to the ideal one.** -/
theorem good_all : Good c T Of (K S d T) :=
  good_of_cols hc hO hcons _ le_rfl (gvars_close hc hO hcons)

end Ind

end TensorEngine.Programs.AttentionAdam.Prog
