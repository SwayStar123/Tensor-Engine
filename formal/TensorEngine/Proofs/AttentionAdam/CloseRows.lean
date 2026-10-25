/- Closeness of the executed and the ideal attention Adam programs, row function by row function.

   `Good B`: the G-var columns and the events below index B are close (`CQ`) and the moments below B converge
   together. Under `Good (base m)` every row function reading below major m is close: sums, Lipschitz maps of
   histories (Adam), and products of a row with a close random scalar (the attention weights, the score signals and
   the loss derivatives at the outputs, functions of the moments: `CQ_mul_scl`). -/
import TensorEngine.Proofs.AttentionAdam.Close

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open Stab GenX Limits InProb Ops

variable {S d : ℕ} {c : Cfg S d} {T : ℕ} {Of : OuterFns S}

/-! ### The calculus on row functionals -/

section Calc

lemma CQ_add {q q' : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Of q) (hq' : CQ c T Of q') :
    CQ c T Of fun u z => q u z + q' u z :=
  close_add (X := eq c T q) (X' := iq c T Of q) (Y := eq c T q') (Y' := iq c T Of q') hq hq'

lemma CQ_sub {q q' : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Of q) (hq' : CQ c T Of q') :
    CQ c T Of fun u z => q u z - q' u z :=
  close_sub (X := eq c T q) (X' := iq c T Of q) (Y := eq c T q') (Y' := iq c T Of q') hq hq'

lemma CQ_const_mul {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Of q) (a : ℝ) : CQ c T Of fun u z => a * q u z :=
  close_const_mul (X := eq c T q) (X' := iq c T Of q) hq a

lemma CQ_vec {t : ℕ} {Q : Fin t → (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (h : ∀ r, CQ c T Of (Q r)) {g : (Fin t → ℝ) → ℝ}
    {L : ℝ} (hg : ∀ x y, |g x - g y| ≤ L * ‖x - y‖) : CQ c T Of fun u z => g fun r => Q r u z :=
  close_vec_lip (X := fun r => eq c T (Q r)) (X' := fun r => iq c T Of (Q r)) h hg

lemma CQ_fsum {ι : Type*} (s : Finset ι) {Q : ι → (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (h : ∀ r ∈ s, CQ c T Of (Q r)) :
    CQ c T Of fun u z => ∑ r ∈ s, Q r u z := by
  classical
  induction s using Finset.induction_on with
  | empty =>
      simp only [Finset.sum_empty]
      exact close_refl _
  | insert j s hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact CQ_add (h j (mem_insert_self j s)) (ih fun r hr => h r (mem_insert_of_mem hr))

lemma CQ_sum {ι : Type*} [Fintype ι] {Q : ι → (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (h : ∀ r, CQ c T Of (Q r)) :
    CQ c T Of fun u z => ∑ r, Q r u z :=
  CQ_fsum _ fun r _ => h r

/-- A row times a close random scalar read from the events. -/
lemma CQ_mul_scl {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Of q) (hqM : MsBdd (iq c T Of q))
    {σ : (ℕ → ℝ) → ℝ} {α α' : RV (K S d T + 4)} (hα : SCl α α')
    (he : ∀ n (Ws : Idx (K S d T + 4) n → ℝ) i, σ (aZ c T Ws i) = α n Ws)
    (hi : ∀ n (Ws : Idx (K S d T + 4) n → ℝ) i, σ (idZ c T Of Ws i) = α' n Ws) :
    CQ c T Of fun u z => σ z * q u z := by
  refine close_of_eq ?_ ?_ (close_scl hα hq hqM)
  · funext n Ws i
    exact congrArg (· * _) (he n Ws i)
  · funext n Ws i
    exact congrArg (· * _) (hi n Ws i)

end Calc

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

variable (hc : Reg c) (hO : OuterPL Of)
  (hRS : RankStableG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c Of) (idealPsi c Of) (K S d T))
include hc hO hRS

/-- A moment below the program's end and below B is a close scalar. -/
lemma Good.scl {B : ℕ} (h : Good c T Of B) {s : Slot S d} (hs : IsMom s) (hsB : idx s < B) :
    SCl (mE c T s) (mI c T Of s) :=
  SCl.of_toConst (h.mom s hs hsB) (toConst_mI hc hO hRS s)

omit hc hO hRS in
lemma CQ_hR {m : ℕ} (hG : Good c T Of (base S d m)) (hm : 1 ≤ m) (p : Fin S) : CQ c T Of fun u _ => hR c u p :=
  CQ_sum fun a => CQ_const_mul (hG.slot_col _ (by simp only [Slot.major]; omega)) _

omit hc hO hRS in
lemma CQ_xR {t : ℕ} (hG : Good c T Of (base S d (7 + 10 * t))) (μ : Fin 3) (p : Fin S) :
    CQ c T Of fun u z => xR c u z μ t p :=
  CQ_sub (hG.slot_col _ (by major_tac)) (CQ_const_mul (hG.slot_ev _ (by major_tac)) _)

lemma CQ_aR {t : ℕ} (hG : Good c T Of (base S d (8 + 10 * t))) (hT : t ≤ T) (p : Fin S) :
    CQ c T Of fun u z => aR c u z t p :=
  CQ_sum fun q => CQ_mul_scl (CQ_xR (hG.below (by omega)) 2 q) (msBdd_iq hc hO hRS _ (genPL_xR 2 t q))
    (SCl_P (fun k => hG.scl hc hO hRS trivial (idx_lt_base_of (by simp only [Slot.major]; omega))) q)
    (fun _ Ws i => pR_aZ Ws i t p q) (fun _ Ws i => pR_idZ (by omega) Ws i p q)

omit hc hO hRS in
lemma CQ_yR {t : ℕ} (hG : Good c T Of (base S d (10 + 10 * t))) (p : Fin S) : CQ c T Of fun u z => yR c u z t p :=
  CQ_sub (hG.slot_col _ (by major_tac)) (CQ_const_mul (hG.slot_ev _ (by major_tac)) _)

/-- The loss derivative at an output is a close scalar. -/
lemma Good.scl_dl {t : ℕ} (hG : Good c T Of (base S d (11 + 10 * t))) (p : Fin S) :
    SCl (fun n Ws => c.dl p (mE c T (.fm t p) n Ws)) (fun n Ws => c.dl p (mI c T Of (.fm t p) n Ws)) := by
  obtain ⟨L, hL0, hL⟩ := hc.dl p
  exact (hG.scl hc hO hRS (s := .fm t p) trivial (idx_lt_base_of (by simp only [Slot.major]; omega))).lip hL0 hL

lemma CQ_dl_mul {t : ℕ} (hG : Good c T Of (base S d (11 + 10 * t))) (hT : t ≤ T) (p : Fin S)
    {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hq : CQ c T Of q) (hqPL : GenPL q) :
    CQ c T Of fun u z => c.dl p (fR (d := d) z t p) * q u z :=
  CQ_mul_scl hq (msBdd_iq hc hO hRS q hqPL) (hG.scl_dl hc hO hRS p)
    (fun _ Ws i => by rw [fR, aZ_mom (s := Slot.fm t p) trivial])
    (fun n Ws i => by
      rw [fR, idZ_mom' (s := Slot.fm t p) trivial (idx_lt_K T (by simp only [Slot.major]; omega))])

lemma CQ_gvR {r : ℕ} (hG : Good c T Of (base S d (11 + 10 * r))) (hT : r ≤ T) : CQ c T Of fun u z => gvR c u z r :=
  CQ_sum fun p => CQ_dl_mul hc hO hRS hG hT p (CQ_yR (hG.below (by omega)) p) (genPL_yR r p)

lemma CQ_vR {t : ℕ} (hG : Good c T Of (base S d (4 + 10 * t))) (hT : t ≤ T) : CQ c T Of fun u z => vR c u z t := by
  refine CQ_sub (hG.slot_col _ (by simp only [Slot.major]; omega)) (CQ_const_mul (CQ_sum fun s => ?_) _)
  obtain ⟨L, -, hL⟩ := AdamMlp.adS_lip hc.β₂pos hc.β₂lt hc.εpos (c := c.adam) (s + 1)
  refine CQ_vec (fun r => ?_) hL
  have := r.isLt
  have := s.isLt
  exact CQ_gvR hc hO hRS (hG.below (by omega)) (by omega)

lemma CQ_gyR {t : ℕ} (hG : Good c T Of (base S d (11 + 10 * t))) (hT : t ≤ T) (p : Fin S) :
    CQ c T Of fun u z => gyR c u z t p :=
  CQ_dl_mul hc hO hRS hG hT p (CQ_vR hc hO hRS (hG.below (by omega)) hT) (genPL_vR hc t)

lemma CQ_gAR {t : ℕ} (hG : Good c T Of (base S d (13 + 10 * t))) (hT : t ≤ T) (p : Fin S) :
    CQ c T Of fun u z => gAR c u z t p :=
  CQ_dl_mul hc hO hRS (hG.below (by omega)) hT p
    (CQ_sub (hG.slot_col _ (by major_tac)) (CQ_const_mul (hG.slot_ev _ (by major_tac)) _))
    (GenPL.sub (genPL_col _) (GenPL.const_mul (genPL_ev _) _))

section Signals

variable {t : ℕ} (hG : Good c T Of (base S d (14 + 10 * t))) (hT : t < T)
include hG hT

omit hT in
lemma SCl_dS_step (p q : Fin S) : SCl (dSE c T t p q) (dSI c T Of t p q) :=
  SCl_dS (fun k => hG.scl hc hO hRS trivial (idx_lt_base_of (by simp only [Slot.major]; omega)))
    (fun k => hG.scl hc hO hRS trivial (idx_lt_base_of (by simp only [Slot.major]; omega))) q

lemma CQ_dS_mul (p q : Fin S) {r : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} (hr : CQ c T Of r) (hrPL : GenPL r) :
    CQ c T Of fun u z => dSR (d := d) z t p q * r u z :=
  CQ_mul_scl hr (msBdd_iq hc hO hRS r hrPL) (SCl_dS_step hc hO hRS hG p q)
    (fun _ Ws i => dSR_aZ Ws i t p q) (fun _ Ws i => dSR_idZ hT Ws i p q)

lemma CQ_gVR (q : Fin S) : CQ c T Of fun u z => gVR c u z t q :=
  CQ_sum fun p => CQ_mul_scl (CQ_gAR hc hO hRS (hG.below (by omega)) hT.le p) (msBdd_iq hc hO hRS _ (genPL_gAR hc t p))
    (SCl_P (fun k => hG.scl hc hO hRS trivial (idx_lt_base_of (by simp only [Slot.major]; omega))) q)
    (fun _ Ws i => pR_aZ Ws i t p q) (fun _ Ws i => pR_idZ (by omega) Ws i p q)

lemma CQ_gQR (p : Fin S) : CQ c T Of fun u z => gQR c u z t p :=
  CQ_sum fun k => CQ_dS_mul hc hO hRS hG hT p k (CQ_xR (hG.below (by omega)) 1 k) (genPL_xR 1 t k)

lemma CQ_gKR (q : Fin S) : CQ c T Of fun u z => gKR c u z t q :=
  CQ_sum fun p => CQ_dS_mul hc hO hRS hG hT p q (CQ_xR (hG.below (by omega)) 0 p) (genPL_xR 0 t p)

lemma CQ_lft (μ : Fin 4) (p : Fin S) : CQ c T Of fun u z => lft c u z μ t p := by
  fin_cases μ
  · exact CQ_gQR hc hO hRS hG hT p
  · exact CQ_gKR hc hO hRS hG hT p
  · exact CQ_gVR hc hO hRS hG hT p
  · exact CQ_gyR hc hO hRS (hG.below (by omega)) hT.le p

end Signals

/-- The right factor of matrix μ at step r, below the major of its forward event. -/
lemma CQ_rgt (μ : Fin 4) {r : ℕ} (p : Fin S) (hG : Good c T Of (base S d (Slot.zf μ r p : Slot S d).major))
    (hT : r ≤ T) : CQ c T Of fun u z => rgt c u z μ r p := by
  have h1 : 1 ≤ (Slot.zf μ r p : Slot S d).major := by major_tac
  have h3 : (μ : ℕ) = 3 → 8 + 10 * r ≤ (Slot.zf μ r p : Slot S d).major := fun h => by
    simp only [Slot.major, h]
    omega
  fin_cases μ
  · exact CQ_hR hG h1 p
  · exact CQ_hR hG h1 p
  · exact CQ_hR hG h1 p
  · exact CQ_aR hc hO hRS (hG.below (h3 rfl)) hT p

/-- The row of outer event (o, t), below the major of its slot. -/
lemma CQ_oRow (o : Outer S) {t : ℕ} (hG : Good c T Of (base S d (oSlot o t : Slot S d).major))
    (hT : t ≤ T) (k : Fin (t * S + t * S + 1)) : CQ c T Of fun u z => oRow c o t u z k := by
  have hm : 4 + 10 * t ≤ (oSlot o t : Slot S d).major := by cases o <;> oslot_tac
  unfold oRow
  by_cases h1 : (k : ℕ) < t * S
  · simp only [h1, ↓reduceDIte]
    have hr := (unflat (S := S) (t := t) ⟨k, h1⟩).1.isLt
    have hG' : Good c T Of (base S d (14 + 10 * (unflat (S := S) (t := t) ⟨k, h1⟩).1)) := hG.below (by omega)
    cases o with
    | fwd μ _ => exact CQ_lft hc hO hRS hG' (by omega) μ _
    | bwd => exact CQ_rgt hc hO hRS 3 _ (hG.below (by oslot_tac)) (by omega)
  simp only [h1, ↓reduceDIte]
  by_cases h2 : (k : ℕ) < t * S + t * S
  · simp only [h2, ↓reduceDIte]
    have hr := (unflat (S := S) (t := t) ⟨k - t * S, by omega⟩).1.isLt
    cases o with
    | fwd μ _ => exact CQ_rgt hc hO hRS μ _ (hG.below (by oslot_tac)) (by omega)
    | bwd => exact CQ_lft hc hO hRS (hG.below (by omega)) (by omega) 3 _
  simp only [h2, ↓reduceDIte]
  cases o with
  | fwd μ p => exact CQ_rgt hc hO hRS μ p hG hT
  | bwd => exact CQ_vR hc hO hRS (hG.below (by oslot_tac)) hT

/-- The input of a slot. -/
lemma CQ_phiSlot (s : Slot S d) (hG : Good c T Of (base S d s.major)) (hs : idx s < K S d T) :
    CQ c T Of (phiSlot c s) := by
  have hm : s.major < 11 + 10 * T := by
    by_contra h
    exact absurd hs (not_lt.2 ((base_mono (by omega)).trans (base_le_idx s)))
  cases s with
  | fw μ p => exact CQ_hR hG (by simp only [Slot.major]; omega) p
  | fo t p => exact CQ_aR hc hO hRS hG (by simp only [Slot.major] at hm; omega) p
  | bo t => exact CQ_vR hc hO hRS (hG.below (by major_tac)) (by simp only [Slot.major] at hm; omega)
  | _ => exact close_refl _

end Rows

end TensorEngine.Programs.AttentionAdam.Prog
