/- Closeness of the executed and the ideal attention Adam programs, row function by row function.

   `Good B`: the G-var columns and the events below index B are close (`CQ`) and the moments below B converge
   together. Under `Good (base m)` every row function reading below major m is close: sums, Lipschitz maps of
   histories (Adam), and products of a row with a close random scalar (the attention weights, the score signals and
   the loss derivatives at the outputs, functions of the moments: `GenX.RowsLLN.rowClose_mul_scl`). -/
import TensorEngine.Proofs.AttentionAdam.Close

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open Stab GenX Limits InProb Ops

variable {S d : ℕ} {c : Cfg S d} [AdamMlp.Plan c.adam] {T : ℕ} {Of : OuterFns S}

/-! ### Everything below an index is close -/

variable (c T Of) in
/-- The columns and the events below B are close, and so are the moments below B. -/
structure Good (B : ℕ) : Prop where
  col : ∀ b < B, CQ c T Of fun u _ => u b
  ev : ∀ e < B, CQ c T Of fun _ z => z e
  mom : ∀ s : Slot S d, IsMom s → idx s < B → ToZero fun n Ws => mE c T s n Ws - mI c T Of s n Ws

lemma Good.mono {B B' : ℕ} (h : Good c T Of B) (hB : B' ≤ B) : Good c T Of B' :=
  ⟨fun b hb => h.col b (by omega), fun e he => h.ev e (by omega), fun s hs h' => h.mom s hs (by omega)⟩

lemma Good.below {m m' : ℕ} (h : Good c T Of (base S d m)) (hm : m' ≤ m) : Good c T Of (base S d m') :=
  h.mono (base_mono hm)

lemma Good.slot_col {m : ℕ} (h : Good c T Of (base S d m)) (s : Slot S d) (hs : s.major < m) :
    CQ c T Of fun u _ => u (idx s) :=
  h.col _ (idx_lt_base_of hs)

lemma Good.slot_ev {m : ℕ} (h : Good c T Of (base S d m)) (s : Slot S d) (hs : s.major < m) :
    CQ c T Of fun _ z => z (idx s) :=
  h.ev _ (idx_lt_base_of hs)

section Rows

variable (hc : EntryReg c) (hO : OuterPL Of)
include hc hO

omit hc hO in
/-- A moment below B is a close scalar. -/
lemma Good.scl {B : ℕ} (h : Good c T Of B) {s : Slot S d} (hs : IsMom s) (hsB : idx s < B) :
    SCl (mE c T s) (mI c T Of s) :=
  SCl.of_toConst (h.mom s hs hsB) (toConst_mI s)

omit hc hO in
lemma CQ_hR {m : ℕ} (hG : Good c T Of (base S d m)) (hm : 1 ≤ m) (p : Fin S) : CQ c T Of fun u _ => hR c u p :=
  rowClose_sum fun a => rowClose_const_mul (hG.slot_col _ (by simp only [Slot.major]; omega)) _

omit hc hO in
lemma CQ_xR {t : ℕ} (hG : Good c T Of (base S d (7 + 10 * t))) (μ : Fin 3) (p : Fin S) :
    CQ c T Of fun u z => xR c u z μ t p := by
  simp only [xR, AdamMlp.mCarry_eq]
  exact rowClose_sub (rowClose_const_mul (hG.slot_col _ (by major_tac)) _) (rowClose_const_mul (hG.slot_ev _ (by major_tac)) _)

lemma CQ_aR {t : ℕ} (hG : Good c T Of (base S d (8 + 10 * t))) (p : Fin S) :
    CQ c T Of fun u z => aR c u z t p :=
  rowClose_sum fun q => (rowsLLN hc T hO).rowClose_mul_scl (CQ_xR (hG.below (by omega)) 2 q) (genPL_xR 2 t q)
    (SCl_P (fun k => hG.scl trivial (idx_lt_base_of (by simp only [Slot.major]; omega))) q)
    (fun _ Ws i => pR_aZ Ws i t p q) (fun _ Ws i => pR_idZ Ws i t p q)

omit hc hO in
lemma CQ_yR {t : ℕ} (hG : Good c T Of (base S d (10 + 10 * t))) (p : Fin S) : CQ c T Of fun u z => yR c u z t p := by
  simp only [yR, AdamMlp.mCarry_eq]
  exact rowClose_sub (rowClose_const_mul (hG.slot_col _ (by major_tac)) _) (rowClose_const_mul (hG.slot_ev _ (by major_tac)) _)

omit hO in
/-- The loss derivative at an output is a close scalar. -/
lemma Good.scl_dl {t : ℕ} (hG : Good c T Of (base S d (11 + 10 * t))) (p : Fin S) :
    SCl (fun n Ws => c.dl p (mE c T (.fm t p) n Ws)) (fun n Ws => c.dl p (mI c T Of (.fm t p) n Ws)) := by
  obtain ⟨L, hL0, hL⟩ := hc.dl p
  exact (hG.scl (s := .fm t p) trivial (idx_lt_base_of (by simp only [Slot.major]; omega))).lip hL0 hL

lemma CQ_dl_mul {t : ℕ} (hG : Good c T Of (base S d (11 + 10 * t))) (p : Fin S)
    {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Of q) (hqPL : GenPL q) :
    CQ c T Of fun u z => c.dl p (fR (d := d) z t p) * q u z :=
  (rowsLLN hc T hO).rowClose_mul_scl hq hqPL (hG.scl_dl hc p)
    (fun _ Ws i => by rw [fR, aZ_mom (s := Slot.fm t p) trivial])
    (fun n Ws i => by
      rw [fR, idZ_mom c T Of Ws (s := Slot.fm t p) trivial i]
      rfl)

lemma CQ_gvR {r : ℕ} (hG : Good c T Of (base S d (11 + 10 * r))) : CQ c T Of fun u z => gvR c u z r :=
  rowClose_sum fun p => CQ_dl_mul hc hO hG p (CQ_yR (hG.below (by omega)) p) (genPL_yR r p)

lemma CQ_vR {t : ℕ} (hG : Good c T Of (base S d (4 + 10 * t))) : CQ c T Of fun u z => vR c u z t := by
  simp only [vR, AdamMlp.vCarry_eq]
  refine rowClose_sub (rowClose_const_mul (hG.slot_col _ (by simp only [Slot.major]; omega)) _)
    (rowClose_const_mul (rowClose_sum fun s => rowClose_const_mul ?_ _) _)
  obtain ⟨-, L, -, hL⟩ := hc.readout s
  refine rowClose_vec (fun r => ?_) hL
  have := r.isLt
  have := s.isLt
  exact CQ_gvR hc hO (hG.below (by omega))

lemma CQ_gyR {t : ℕ} (hG : Good c T Of (base S d (11 + 10 * t))) (p : Fin S) :
    CQ c T Of fun u z => gyR c u z t p :=
  CQ_dl_mul hc hO hG p (CQ_vR hc hO (hG.below (by omega))) (genPL_vR hc t)

lemma CQ_gAR {t : ℕ} (hG : Good c T Of (base S d (13 + 10 * t))) (p : Fin S) :
    CQ c T Of fun u z => gAR c u z t p := by
  simp only [gAR, AdamMlp.mCarry_eq]
  exact CQ_dl_mul hc hO (hG.below (by omega)) p
    (rowClose_sub (rowClose_const_mul (hG.slot_col _ (by major_tac)) _) (rowClose_const_mul (hG.slot_ev _ (by major_tac)) _))
    (GenPL.sub (genPL_mul (genPL_const _) (genPL_col _)) (genPL_mul (genPL_const _) (genPL_ev _)))

section Signals

variable {t : ℕ} (hG : Good c T Of (base S d (14 + 10 * t)))
include hG

omit hc hO in
lemma SCl_dS_step (p q : Fin S) : SCl (dSE c T t p q) (dSI c T Of t p q) :=
  SCl_dS (fun k => hG.scl trivial (idx_lt_base_of (by simp only [Slot.major]; omega)))
    (fun k => hG.scl trivial (idx_lt_base_of (by simp only [Slot.major]; omega))) q

lemma CQ_dS_mul (p q : Fin S) {r : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hr : CQ c T Of r) (hrPL : GenPL r) :
    CQ c T Of fun u z => dSR (d := d) z t p q * r u z :=
  (rowsLLN hc T hO).rowClose_mul_scl hr hrPL (SCl_dS_step hG p q)
    (fun _ Ws i => dSR_aZ Ws i t p q) (fun _ Ws i => dSR_idZ Ws i t p q)

lemma CQ_gVR (q : Fin S) : CQ c T Of fun u z => gVR c u z t q :=
  rowClose_sum fun p => (rowsLLN hc T hO).rowClose_mul_scl (CQ_gAR hc hO (hG.below (by omega)) p) (genPL_gAR hc t p)
    (SCl_P (fun k => hG.scl trivial (idx_lt_base_of (by simp only [Slot.major]; omega))) q)
    (fun _ Ws i => pR_aZ Ws i t p q) (fun _ Ws i => pR_idZ Ws i t p q)

lemma CQ_gQR (p : Fin S) : CQ c T Of fun u z => gQR c u z t p :=
  rowClose_sum fun k => CQ_dS_mul hc hO hG p k (CQ_xR (hG.below (by omega)) 1 k) (genPL_xR 1 t k)

lemma CQ_gKR (q : Fin S) : CQ c T Of fun u z => gKR c u z t q :=
  rowClose_sum fun p => CQ_dS_mul hc hO hG p q (CQ_xR (hG.below (by omega)) 0 p) (genPL_xR 0 t p)

lemma CQ_lft (μ : Fin 4) (p : Fin S) : CQ c T Of fun u z => lft c u z μ t p := by
  fin_cases μ
  · exact CQ_gQR hc hO hG p
  · exact CQ_gKR hc hO hG p
  · exact CQ_gVR hc hO hG p
  · exact CQ_gyR hc hO (hG.below (by omega)) p

end Signals

/-- The right factor of matrix μ at step r, below the major of its forward event. -/
lemma CQ_rgt (μ : Fin 4) {r : ℕ} (p : Fin S) (hG : Good c T Of (base S d (Slot.zf μ r p : Slot S d).major))
    : CQ c T Of fun u z => rgt c u z μ r p := by
  have h1 : 1 ≤ (Slot.zf μ r p : Slot S d).major := by major_tac
  have h3 : (μ : ℕ) = 3 → 8 + 10 * r ≤ (Slot.zf μ r p : Slot S d).major := fun h => by
    simp only [Slot.major, h]
    omega
  fin_cases μ
  · exact CQ_hR hG h1 p
  · exact CQ_hR hG h1 p
  · exact CQ_hR hG h1 p
  · exact CQ_aR hc hO (hG.below (h3 rfl)) p

/-- The row of outer event (o, t), below the major of its slot. -/
lemma CQ_oRow (o : Outer S) {t : ℕ} (hG : Good c T Of (base S d (oSlot o t : Slot S d).major))
    (k : Fin (t * S + t * S + 1)) : CQ c T Of fun u z => oRow c o t u z k := by
  have hm : 4 + 10 * t ≤ (oSlot o t : Slot S d).major := by cases o <;> oslot_tac
  unfold oRow
  by_cases h1 : (k : ℕ) < t * S
  · simp only [h1, ↓reduceDIte]
    have hr := (unflat (S := S) (t := t) ⟨k, h1⟩).1.isLt
    have hG' : Good c T Of (base S d (14 + 10 * (unflat (S := S) (t := t) ⟨k, h1⟩).1)) := hG.below (by omega)
    cases o with
    | fwd μ _ => exact CQ_lft hc hO hG' μ _
    | bwd => exact CQ_rgt hc hO 3 _ (hG.below (by oslot_tac))
  simp only [h1, ↓reduceDIte]
  by_cases h2 : (k : ℕ) < t * S + t * S
  · simp only [h2, ↓reduceDIte]
    have hr := (unflat (S := S) (t := t) ⟨k - t * S, by omega⟩).1.isLt
    cases o with
    | fwd μ _ => exact CQ_rgt hc hO μ _ (hG.below (by oslot_tac))
    | bwd => exact CQ_lft hc hO (hG.below (by omega)) 3 _
  simp only [h2, ↓reduceDIte]
  cases o with
  | fwd μ p => exact CQ_rgt hc hO μ p hG
  | bwd => exact CQ_vR hc hO (hG.below (by oslot_tac))

/-- The input of a slot. -/
lemma CQ_phiSlot (s : Slot S d) (hG : Good c T Of (base S d s.major)) : CQ c T Of (phiSlot c s) := by
  cases s with
  | fw μ p => exact CQ_hR hG (by simp only [Slot.major]; omega) p
  | fo t p => exact CQ_aR hc hO hG p
  | bo t => exact CQ_vR hc hO (hG.below (by major_tac))
  | _ => exact close_refl _

end Rows

end TensorEngine.Programs.AttentionAdam.Prog
