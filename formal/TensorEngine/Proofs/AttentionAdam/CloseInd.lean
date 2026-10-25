/- Closeness of the executed and the ideal attention Adam programs: the induction over the program's indices
   (mirrors `AdamMlp.CloseInd`).

   With the columns below B close, so is everything below B (`good_of_cols`): the event at index e is close once
   everything below e is: an outer event because the executed outer average is close to the same average over the
   ideal rows (`InProb.close_outer`), which is close to its limit (`Outer.outer_lln` with the ideal-row LLN), which
   IS the ideal event (consistency); a moment because both are averages of products of close rows
   (`avg_mul_close`). Then every input is close (`input_close`), every G-var column is close by the program
   stability theorem (`Stab.gvars_msClose'`), and so is every event of the program (`good_all`). -/
import TensorEngine.Proofs.AttentionAdam.CloseRows
import TensorEngine.Proofs.Programs.Adam.OuterClose
import TensorEngine.Proofs.Programs.Stability.Program

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open Stab GenX Limits InProb

variable {S d : ℕ} {c : Cfg S d} {T : ℕ} {Of : OuterFns S}

/-- A row-constant pair of vectors is close when the constants converge together. -/
lemma close_const_rows {α α' : RV (K S d T + 4)} (h : ToZero fun n Ws => α n Ws - α' n Ws) :
    Close (M := K S d T + 4) (fun n Ws _ => α n Ws) (fun n Ws _ => α' n Ws) := by
  rw [Close, msToZero_iff]
  have h2 : ToZero (M := K S d T + 4) fun n Ws => (α n Ws - α' n Ws) * (α n Ws - α' n Ws) :=
    toZero_of_le_mul h (bdd_of_toZero h) fun n Ws => le_of_eq (abs_mul _ _)
  refine toZero_of_le (fun n Ws => ?_) h2
  rw [abs_of_nonneg (ms_nonneg _)]
  refine (ms_le_sq_of_abs_le (B := |α n Ws - α' n Ws|) fun _ => le_rfl).trans ?_
  rw [sq_abs, ← sq]
  exact le_abs_self _

section Ind

variable (hc : Reg c) (hO : OuterPL Of) (hcons : Consistent c T Of)
  (hRS : RankStableG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c Of) (idealPsi c Of) (K S d T))
include hc hO hcons hRS

omit hO hcons hRS in
lemma Q_lipT (t : ℕ) : ∃ L B, 0 ≤ L ∧ 0 ≤ B ∧ OuterLipT (Q c t) L B := by
  obtain ⟨B, hB⟩ := Uf_bound hc t
  obtain ⟨L, hL0, hL⟩ := Uf_lip hc t
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hB 0)
  exact ⟨L, B, hL0, hB0, AdamMlp.adam_lipT (Uf c t) hL0 hB0 hB hL iA iB (iC t)⟩

omit hcons in
/-- The executed outer event of (o, t, p) is close to the ideal one once its row coordinates are. -/
lemma close_outer_event (hcons : Consistent c T Of) (o : Outer) (t : ℕ) (p : Fin S)
    (hR : ∀ k, CQ c T Of fun u z => oRow c o t p u z k) : CQ c T Of fun _ z => z (idx (oSlot o t p : Slot S d)) := by
  obtain ⟨L, B, hL, hB, hQ⟩ := Q_lipT hc t
  have h1 := close_outer (M := K S d T + 4) (D := t * S + t * S + 1) (Q := Q c t)
    (R := fun n Ws i => oRow c o t p (aA c T Ws i) (aZ c T Ws i))
    (R' := fun n Ws i => oRow c o t p (idA c T Of Ws i) (idZ c T Of Ws i)) hL hB hQ (fun k => hR k)
    (fun k => msBdd_iq hc hO hRS (fun u z => oRow c o t p u z k) (genPL_oRow hc o t p k))
  obtain ⟨hcont, hmom⟩ := AdamMlp.gauss_row_regular _ (PhiRow_pl hc T hO o t p)
  obtain ⟨B', L', -, hreg⟩ := regular_Q hc t
  have h2 := Outer.outer_lln (stdPi (K S d T)) (PhiRow c T Of o t p) hcont.measurable.aemeasurable hmom
    (fun n Ws i => oRow c o t p (idA c T Of Ws i) (idZ c T Of Ws i))
    (fun f Lf hf ε hε => ideal_rows_lln hc T hO hRS (fun k u z => oRow c o t p u z k)
      (fun k => idealPL_of_gen hc hO (genPL_oRow hc o t p k)) f hf ε hε) (Q c t) hreg
  have e1 : eq c T (fun _ z => z (idx (oSlot o t p : Slot S d))) = fun (n : ℕ) Ws i =>
      (∑ j, Q c t (oRow c o t p (aA c T Ws i) (aZ c T Ws i)) (oRow c o t p (aA c T Ws j) (aZ c T Ws j))) / n := by
    funext n Ws i
    show aZ c T Ws i _ = _
    rw [aZ_idx]
    cases o
    · exact evSlot_zf c _ _ _ _ _ i
    · exact evSlot_za c _ _ _ _ i
  have e2 : iq c T Of (fun _ z => z (idx (oSlot o t p : Slot S d))) = fun n Ws i => Outer.outerLim
      (stdPi (K S d T)) (PhiRow c T Of o t p) (Q c t) (oRow c o t p (idA c T Of Ws i) (idZ c T Of Ws i)) := by
    funext n Ws i
    exact idZ_outer c T Of Ws hcons o t p i
  unfold CQ
  rw [e1, e2]
  exact close_trans h1 h2

omit hcons in
/-- The executed and the ideal value of a moment converge together once its two factors are close. -/
lemma mom_close {s : Slot S d} {q q' : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (he : ∀ u z, psiSlot c s u z = q u z * q' u z)
    (hq : CQ c T Of q) (hq' : CQ c T Of q') (hqPL : GenPL q) (hqPL' : GenPL q') :
    ToZero fun n Ws => mE c T s n Ws - mI c T Of s n Ws := by
  have h := avg_mul_close hq hq' (msBdd_iq hc hO hRS q hqPL) (msBdd_iq hc hO hRS q' hqPL')
  refine toZero_of_le (fun n Ws => le_of_eq ?_) h
  simp only [mE, mI, he]

/-- The event at index B < K is close once everything below B is. -/
lemma good_succ {B : ℕ} (hB : B < K S d T) (hG : Good c T Of B) (hcol : CQ c T Of fun u _ => u B) :
    Good c T Of (B + 1) := by
  have hzero : (∀ n (Ws : Idx (K S d T + 4) n → ℝ) i, aZ c T Ws i B = 0) →
      (∀ n (Ws : Idx (K S d T + 4) n → ℝ) i, idZ c T Of Ws i B = 0) → CQ c T Of fun _ z => z B := by
    intro h1 h2
    refine close_of_eq ?_ ?_ (close_refl (M := K S d T + 4) fun _ _ _ => (0 : ℝ))
    · funext n Ws i; exact h1 n Ws i
    · funext n Ws i; exact h2 n Ws i
  have hT : ∀ s : Slot S d, idx s = B → s.major < 11 + 10 * T := fun s hs => by
    by_contra h
    exact absurd hB (not_lt.2 ((base_mono (by omega)).trans (hs ▸ base_le_idx s)))
  have hGs : ∀ s : Slot S d, idx s = B → Good c T Of (base S d s.major) := fun s hs =>
    hG.mono (hs ▸ base_le_idx s)
  -- the moment at B, if B is a moment slot
  have hmom : ∀ s : Slot S d, IsMom s → idx s = B → ToZero fun n Ws => mE c T s n Ws - mI c T Of s n Ws := by
    intro s hs hsB
    have hm := hT s hsB
    have hg := hGs s hsB
    cases s with
    | sc t p q =>
        simp only [Slot.major] at hm hg
        exact mom_close hc hO hRS (fun u z => rfl) (CQ_xR hg 0 p) (CQ_xR hg 1 q) (genPL_xR 0 t p)
          (genPL_xR 1 t q)
    | fm t p =>
        simp only [Slot.major] at hm hg
        exact mom_close hc hO hRS (fun u z => rfl) (CQ_vR hc hO hRS (hg.below (by omega)) (by omega))
          (CQ_yR hg p) (genPL_vR hc t) (genPL_yR t p)
    | dp t p q =>
        simp only [Slot.major] at hm hg
        exact mom_close hc hO hRS (fun u z => rfl) (CQ_gAR hg p) (CQ_xR (hg.below (by omega)) 2 q)
          (genPL_gAR t p) (genPL_xR 2 t q)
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
      have hm := hT s hsB
      have hg := hGs s hsB
      subst hsB
      cases s with
      | zf μ t p =>
          simp only [Slot.major] at hm
          exact close_outer_event hc hO hRS hcons (.fwd μ) t p fun k =>
            CQ_oRow hc hO hRS (.fwd μ) p hg (by omega) (fun h => by cases h) k
      | za t p =>
          simp only [Slot.major] at hm
          exact close_outer_event hc hO hRS hcons .bwd t p fun k =>
            CQ_oRow hc hO hRS .bwd p hg (by omega) (fun _ => by omega) k
      | sc t p q =>
          refine close_of_eq ?_ ?_ (close_const_rows (hmom (.sc t p q) trivial rfl))
          · funext n Ws i; exact aZ_mom (s := Slot.sc t p q) trivial Ws i
          · funext n Ws i; exact idZ_mom' (s := Slot.sc t p q) trivial hB Ws i
      | fm t p =>
          refine close_of_eq ?_ ?_ (close_const_rows (hmom (.fm t p) trivial rfl))
          · funext n Ws i; exact aZ_mom (s := Slot.fm t p) trivial Ws i
          · funext n Ws i; exact idZ_mom' (s := Slot.fm t p) trivial hB Ws i
      | dp t p q =>
          refine close_of_eq ?_ ?_ (close_const_rows (hmom (.dp t p q) trivial rfl))
          · funext n Ws i; exact aZ_mom (s := Slot.dp t p q) trivial Ws i
          · funext n Ws i; exact idZ_mom' (s := Slot.dp t p q) trivial hB Ws i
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
  | B + 1, hB, hcols => good_succ hc hO hcons hRS (by omega)
      (good_of_cols B (by omega) fun b hb => hcols b (by omega)) (hcols B (by omega))

/-- **Every input of the executed program is close to the ideal one** once the earlier G-vars are. -/
theorem input_close {k : ℕ} (hk : k < K S d T) (hcols : ∀ b < k, CQ c T Of fun u _ => u b) :
    CQ c T Of (phiRow c k) := by
  have hG := good_of_cols hc hO hcons hRS k hk.le hcols
  rcases hd : dec (S := S) (d := d) k with _ | s
  · refine close_of_eq ?_ ?_ (close_refl (M := K S d T + 4) fun _ _ _ => (1 : ℝ))
    · funext n Ws i; simp only [phiRow, hd]
    · funext n Ws i; simp only [phiRow, hd]
  · have hsk := idx_of_dec hd
    subst hsk
    have he : phiRow c (idx s) = phiSlot c s := by funext u z; exact phiRow_idx c s u z
    rw [he]
    exact CQ_phiSlot hc hO hRS s (hG.mono (base_le_idx s)) hk

/-- **Every G-var of the executed program is close to the ideal one.** -/
theorem gvars_close : ∀ b < K S d T, CQ c T Of fun u _ => u b := by
  have h := gvars_msClose' (aMat S d T) (aTr S d) (Xexec c) (idX c Of) (K S d T) fun k hk hprev => by
    have hcol : ∀ b < k, CQ c T Of fun u _ => u b := fun b hb => by
      have := hprev ⟨b, by omega⟩ hb
      refine close_of_eq ?_ ?_ this <;> funext n Ws i
      · show eg _ b = _
        simp only [eg, show b < K S d T by omega, ↓reduceDIte]
      · show eg _ b = _
        simp only [eg, show b < K S d T by omega, ↓reduceDIte]
    refine close_of_eq ?_ ?_ (input_close hc hO hcons hRS hk hcol)
    · funext n Ws j; exact xin_Xexec c T Ws hk.le j
    · funext n Ws j; exact xin_ideal c T Of Ws hk.le j
  intro b hb
  refine close_of_eq ?_ ?_ (h ⟨b, hb⟩) <;> funext n Ws i
  · show eg _ b = _
    simp only [eg, hb, ↓reduceDIte]
  · show eg _ b = _
    simp only [eg, hb, ↓reduceDIte]

/-- **Everything of the executed program is close to the ideal one.** -/
theorem good_all : Good c T Of (K S d T) :=
  good_of_cols hc hO hcons hRS _ le_rfl (gvars_close hc hO hcons hRS)

end Ind

end TensorEngine.Programs.AttentionAdam.Prog
