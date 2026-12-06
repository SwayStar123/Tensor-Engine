/- The outer nonlinearities of the attention Adam program in the form of `Outer.outer_lln`.

   Outer event (o, t): rows R ∈ ℝ^(tS + tS + 1) (`oRow`: the outer history `oHist`, the summed history `sHist`,
   the summed current value `sCur`). The event at row i is (1/n) Σ_j Q_t(R_i, R_j) with
   Q_t(u, w) = Uf_t(u_a ⊙ w_b) w_c, Uf_t(x) = Σ_(s<t) adS(Σ_p x_(r,p), r ≤ s) the accumulated rank-S Adam update of
   one matrix entry (`Uf_bound`, `Uf_lip`), so Q_t is `Outer.Regular` (`regular_Q`). The executed events are
   these averages (`evSlot_zf`, `evSlot_za`). -/
import TensorEngine.Proofs.AttentionAdam.PL
import TensorEngine.Proofs.AttentionAdam.OuterRegular
import TensorEngine.Proofs.Programs.Adam.History
import TensorEngine.Proofs.Programs.Outer.Regular

open Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Limits

variable {S d : ℕ} (c : Cfg S d) [plan : AdamMlp.Plan c.adam]

/-! ### The accumulated rank-S Adam update of a matrix entry -/

/-- The step-r ≤ s block of a flattened history. -/
def blockOf {t s : ℕ} (hs : s < t) (x : Fin (t * S) → ℝ) : Fin (s + 1) → Fin S → ℝ :=
  fun r p => x (finProdFinEquiv (⟨r, by omega⟩, p))

/-- Uf_t(x) = Σ_(s<t) adS(Σ_p x_(r,p), r ≤ s) on a flattened history x ∈ ℝ^(tS). -/
def Uf (t : ℕ) (x : Fin (t * S) → ℝ) : ℝ :=
  ∑ s : Fin t, AdamMlp.mCarry c.adam (t - 1 - s)
    (AdamMlp.mDir c.adam s (fun r => ∑ p, blockOf s.isLt x r p))

variable {c}

private lemma Uf_regular (hc : EntryReg c) (t : ℕ) :
    ∃ B L : ℝ, 0 ≤ B ∧ 0 ≤ L ∧ (∀ x, |Uf c t x| ≤ B) ∧
      ∀ x x', |Uf c t x - Uf c t x'| ≤ L * ‖x - x'‖ := by
  let a : Fin t → Fin S → Fin (t * S) := fun r p => finProdFinEquiv (r, p)
  have h := hc.matrix.accumulate_sum plan.matrix.2.c a
  simpa only [historyAccum, Uf, AdamMlp.mCarry_eq, blockOf, a] using h

lemma Uf_bound (hc : EntryReg c) (t : ℕ) : ∃ B, ∀ x : Fin (t * S) → ℝ, |Uf c t x| ≤ B := by
  obtain ⟨B, -, -, -, hB, -⟩ := Uf_regular hc t
  exact ⟨B, hB⟩

lemma Uf_lip (hc : EntryReg c) (t : ℕ) : ∃ L, 0 ≤ L ∧ ∀ x x' : Fin (t * S) → ℝ, |Uf c t x - Uf c t x'| ≤ L * ‖x - x'‖ := by
  obtain ⟨-, L, -, hL0, -, hL⟩ := Uf_regular hc t
  exact ⟨L, hL0, hL⟩

/-! ### Rows and the outer form -/

variable (c)

/-- The summed history of outer event (o, t, ·): rgt_μ (forward) or gy (transposed) at the steps r < t. -/
def sHist (o : Outer S) (t : ℕ) (u z : ℕ → ℝ) : Fin (t * S) → ℝ := fun k =>
  match o with
  | .fwd μ _ => rgt c u z μ (unflat k).1 (unflat k).2
  | .bwd => lft c u z 3 (unflat k).1 (unflat k).2

/-- The summed current value of outer event (o, t): its input rgt_μ,t,p or v_t. -/
def sCur (o : Outer S) (t : ℕ) (u z : ℕ → ℝ) : ℝ :=
  match o with
  | .fwd μ p => rgt c u z μ t p
  | .bwd => vR c u z t

/-- Coordinates of the rows. -/
def iA {t : ℕ} (k : Fin (t * S)) : Fin (t * S + t * S + 1) := ⟨k, by omega⟩
def iB {t : ℕ} (k : Fin (t * S)) : Fin (t * S + t * S + 1) := ⟨t * S + k, by omega⟩
def iC (t : ℕ) : Fin (t * S + t * S + 1) := ⟨t * S + t * S, by omega⟩

/-- The row of outer event (o, t): outer history, summed history, summed current value. -/
def oRow (o : Outer S) (t : ℕ) (u z : ℕ → ℝ) : Fin (t * S + t * S + 1) → ℝ := fun k =>
  if h : (k : ℕ) < t * S then oHist c o t u z ⟨k, h⟩
  else if h' : (k : ℕ) < t * S + t * S then sHist c o t u z ⟨k - t * S, by omega⟩ else sCur c o t u z

/-- Q_t(u, w) = Uf_t(u_a ⊙ w_b) w_c (outer row u, summed row w). -/
def Q (t : ℕ) (u w : Fin (t * S + t * S + 1) → ℝ) : ℝ := Uf c t (fun k => u (iA k) * w (iB k)) * w (iC t)

lemma oRow_iA (o : Outer S) (t : ℕ) (u z : ℕ → ℝ) (k : Fin (t * S)) :
    oRow c o t u z (iA k) = oHist c o t u z k := by
  simp [oRow, iA, k.isLt]

lemma oRow_iB (o : Outer S) (t : ℕ) (u z : ℕ → ℝ) (k : Fin (t * S)) :
    oRow c o t u z (iB k) = sHist c o t u z k := by
  simp [oRow, iB, k.isLt]

lemma oRow_iC (o : Outer S) (t : ℕ) (u z : ℕ → ℝ) : oRow c o t u z (iC t) = sCur c o t u z := by
  simp [oRow, iC]

variable {c}

lemma regular_Q (hc : EntryReg c) (t : ℕ) : ∃ B L, 0 ≤ L ∧ Outer.Regular (Q c t) B L := by
  obtain ⟨B, hB⟩ := Uf_bound hc t
  obtain ⟨L, hL0, hL⟩ := Uf_lip hc t
  exact ⟨B, L, hL0, Outer.elementwise_form_regular (Uf c t) hL0 hB hL iA iB (iC t)⟩

/-- Q_t reads the outer row through its first block only. -/
lemma Q_congr (t : ℕ) {u u' : Fin (t * S + t * S + 1) → ℝ} (h : ∀ k, u (iA k) = u' (iA k))
    (w : Fin (t * S + t * S + 1) → ℝ) : Q c t u w = Q c t u' w := by
  unfold Q
  simp only [h]

/-! ### Causality and regularity of the rows -/

/-- Closes a bound between slot majors, through `oSlot`. -/
macro "oslot_tac" : tactic => `(tactic| (simp only [oSlot, Slot.major, Fin.val_castSucc]; omega))

section Rows

variable {u u' z z' : ℕ → ℝ}

lemma sHist_congr (o : Outer S) (t : ℕ) (hu : Agree (base S d (4 + 10 * t)) u u')
    (hz : Agree (base S d (4 + 10 * t)) z z') : sHist c o t u z = sHist c o t u' z' := by
  funext k
  have hr := (unflat k).1.isLt
  cases o with
  | fwd μ _ =>
      have hm : (Slot.zf μ (unflat k).1 (unflat k).2 : Slot S d).major ≤ 4 + 10 * t := by oslot_tac
      exact rgt_congr c μ _ _ (hu.below hm) (hz.below hm)
  | bwd => exact lft_congr c _ (hu.below (by omega)) (hz.below (by omega)) 3 _

lemma sCur_congr (o : Outer S) (t : ℕ) (hu : Agree (base S d (oSlot o t : Slot S d).major) u u')
    (hz : Agree (base S d (oSlot o t : Slot S d).major) z z') : sCur c o t u z = sCur c o t u' z' := by
  cases o with
  | fwd μ p => exact rgt_congr c μ t p hu hz
  | bwd => exact vR_congr c t (hu.below (by oslot_tac)) (hz.below (by oslot_tac))

/-- The row of outer event (o, t) reads below the major of its slot. -/
lemma oRow_congr (o : Outer S) (t : ℕ) (hu : Agree (base S d (oSlot o t : Slot S d).major) u u')
    (hz : Agree (base S d (oSlot o t : Slot S d).major) z z') : oRow c o t u z = oRow c o t u' z' := by
  have hm : 4 + 10 * t ≤ (oSlot o t : Slot S d).major := by cases o <;> oslot_tac
  funext k
  unfold oRow
  rw [oHist_congr o t (hu.below hm) (hz.below hm), sHist_congr o t (hu.below hm) (hz.below hm),
    sCur_congr o t hu hz]

variable (hc : EntryReg c) {m : ℕ} {U Zs : (Fin m → ℝ) → ℕ → ℝ} (hU : ∀ b, Plx fun v => U v b) {E : ℕ}
  (hZ : ∀ e < E, Plx fun v => Zs v e)
include hc hU hZ

lemma plx_sHist (o : Outer S) {t : ℕ} (hE : base S d (4 + 10 * t) ≤ E) (k : Fin (t * S)) :
    Plx fun v => sHist c o t (U v) (Zs v) k := by
  have hr := (unflat k).1.isLt
  have hE' : base S d (14 + 10 * (unflat k).1) ≤ E := (base_mono (by omega)).trans hE
  cases o with
  | fwd μ _ => exact plx_rgt hU hZ hE' μ _
  | bwd => exact plx_lft hc hU hZ hE' 3 _

lemma plx_oRow (o : Outer S) (t : ℕ) (hE : base S d (oSlot o t : Slot S d).major ≤ E)
    (k : Fin (t * S + t * S + 1)) : Plx fun v => oRow c o t (U v) (Zs v) k := by
  have hm : base S d (4 + 10 * t) ≤ E := (base_mono (by cases o <;> oslot_tac)).trans hE
  unfold oRow
  split_ifs
  · exact plx_oHist hc hU hZ o hm _
  · exact plx_sHist hc hU hZ o hm _
  · cases o with
    | fwd μ p =>
        fin_cases μ
        · exact plx_hR hU p
        · exact plx_hR hU p
        · exact plx_hR hU p
        · exact plx_aR hU hZ ((base_mono (by oslot_tac)).trans hE) p
    | bwd => exact plx_vR hc hU hZ ((base_mono (by oslot_tac)).trans hE)

end Rows

/-! ### The executed outer events are averages of Q -/

section Exec

variable (c) {n : ℕ} (A Z : Fin n → ℕ → ℝ)

lemma unflat_pair {t : ℕ} (r : Fin t) (p : Fin S) : unflat (finProdFinEquiv (r, p)) = (r, p) :=
  finProdFinEquiv.symm_apply_apply _

lemma sum_qM (μ : Fin 4) (p : Fin S) (t : ℕ) (i j : Fin n) :
    ∑ s : Fin t, AdamMlp.mCarry c.adam (t - 1 - s) (qM c μ A Z i j s) =
      Uf c t (fun k => oHist c (.fwd μ p) t (A i) (Z i) k * sHist c (.fwd μ p) t (A j) (Z j) k) := by
  unfold Uf qM blockOf
  refine sum_congr rfl fun s _ => ?_
  apply congrArg (AdamMlp.mCarry c.adam (t - 1 - s))
  apply congrArg (AdamMlp.mDir c.adam s)
  funext r
  refine sum_congr rfl fun p _ => ?_
  simp only [oHist, sHist, unflat_pair]

lemma sum_qM_T (t : ℕ) (l j : Fin n) :
    ∑ s : Fin t, AdamMlp.mCarry c.adam (t - 1 - s) (qM c 3 A Z l j s) =
      Uf c t (fun k => oHist c .bwd t (A j) (Z j) k * sHist c .bwd t (A l) (Z l) k) := by
  unfold Uf qM blockOf
  refine sum_congr rfl fun s _ => ?_
  apply congrArg (AdamMlp.mCarry c.adam (t - 1 - s))
  apply congrArg (AdamMlp.mDir c.adam s)
  funext r
  refine sum_congr rfl fun p _ => ?_
  simp only [oHist, sHist, unflat_pair, mul_comm]

lemma evSlot_zf (μ : Fin 4) (t : ℕ) (p : Fin S) (i : Fin n) :
    evSlot c A Z (.zf μ t p) i =
      (∑ j, Q c t (oRow c (.fwd μ p) t (A i) (Z i)) (oRow c (.fwd μ p) t (A j) (Z j))) / n := by
  simp only [evSlot, Q, oRow_iA, oRow_iB, oRow_iC, sum_qM c A Z μ p]
  rfl

lemma evSlot_za (t : ℕ) (j : Fin n) :
    evSlot c A Z (.za t) j = (∑ l, Q c t (oRow c .bwd t (A j) (Z j)) (oRow c .bwd t (A l) (Z l))) / n := by
  simp only [evSlot, Q, oRow_iA, oRow_iB, oRow_iC, sum_qM_T]
  rfl

end Exec

end TensorEngine.Programs.AttentionAdam.Prog
