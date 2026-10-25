/- The outer nonlinearities of the attention Adam program in the form of `Outer.outer_lln`.

   Outer event (o, t, p): rows R ∈ ℝ^(tS + tS + 1) (`oRow`: the outer history `oHist`, the summed history `sHist`,
   the summed current value `sCur`). The event at row i is (1/n) Σ_j Q_t(R_i, R_j) with
   Q_t(u, w) = Uf_t(u_a ⊙ w_b) w_c, Uf_t(x) = Σ_(s<t) adS(Σ_p x_(r,p), r ≤ s) the accumulated rank-S Adam update of
   one matrix entry (`Uf_bound`, `Uf_lip`), so Q_t is `Outer.Regular` (`regular_Q`). The executed events are
   these averages (`evSlot_zf`, `evSlot_za`). -/
import TensorEngine.Proofs.AttentionAdam.PL
import TensorEngine.Proofs.AttentionAdam.OuterRegular
import TensorEngine.Proofs.Programs.Outer.Regular

open Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Limits

variable {S d : ℕ} (c : Cfg S d)

/-! ### The accumulated rank-S Adam update of a matrix entry -/

/-- The step-r ≤ s block of a flattened history. -/
def blockOf {t s : ℕ} (hs : s < t) (x : Fin (t * S) → ℝ) : Fin (s + 1) → Fin S → ℝ :=
  fun r p => x (finProdFinEquiv (⟨r, by omega⟩, p))

/-- Uf_t(x) = Σ_(s<t) adS(Σ_p x_(r,p), r ≤ s) on a flattened history x ∈ ℝ^(tS). -/
def Uf (t : ℕ) (x : Fin (t * S) → ℝ) : ℝ := ∑ s : Fin t, rankSMap c.adam (blockOf s.isLt x)

variable {c}

lemma norm_blockOf_sub_le {t s : ℕ} (hs : s < t) (x x' : Fin (t * S) → ℝ) :
    ‖blockOf hs x - blockOf hs x'‖ ≤ ‖x - x'‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun r => (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun p => ?_
  rw [Pi.sub_apply, Pi.sub_apply]
  exact norm_le_pi_norm (x - x') _

lemma Uf_bound (hc : Reg c) (t : ℕ) : ∃ B, ∀ x : Fin (t * S) → ℝ, |Uf c t x| ≤ B := by
  choose B _ hB using fun s : ℕ => (rankSMap_bounded_lipschitz c.adam hc.β₂pos hc.β₂lt hc.εpos S (s + 1)).1
  refine ⟨∑ s : Fin t, B s, fun x => ?_⟩
  exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun s _ => hB s _)

lemma Uf_lip (hc : Reg c) (t : ℕ) : ∃ L, 0 ≤ L ∧ ∀ x x' : Fin (t * S) → ℝ, |Uf c t x - Uf c t x'| ≤ L * ‖x - x'‖ := by
  choose L hL0 hL using fun s : ℕ => (rankSMap_bounded_lipschitz c.adam hc.β₂pos hc.β₂lt hc.εpos S (s + 1)).2
  refine ⟨∑ s : Fin t, L s, sum_nonneg fun s _ => hL0 s, fun x x' => ?_⟩
  unfold Uf
  rw [← sum_sub_distrib, sum_mul]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun s _ => ?_)
  exact (hL s _ _).trans (mul_le_mul_of_nonneg_left (norm_blockOf_sub_le s.isLt x x') (hL0 s))

/-! ### Rows and the outer form -/

variable (c)

/-- The summed history of outer event (o, t, ·): rgt_μ (forward) or gy (transposed) at the steps r < t. -/
def sHist (o : Outer) (t : ℕ) (u z : ℕ → ℝ) : Fin (t * S) → ℝ := fun k =>
  match o with
  | .fwd μ => rgt c u z μ (unflat k).1 (unflat k).2
  | .bwd => lft c u z 3 (unflat k).1 (unflat k).2

/-- The summed current value of outer event (o, t, p): its input rgt_μ,t,p or gy_t,p. -/
def sCur (o : Outer) (t : ℕ) (p : Fin S) (u z : ℕ → ℝ) : ℝ :=
  match o with
  | .fwd μ => rgt c u z μ t p
  | .bwd => gyR c u z t p

/-- Coordinates of the rows. -/
def iA {t : ℕ} (k : Fin (t * S)) : Fin (t * S + t * S + 1) := ⟨k, by omega⟩
def iB {t : ℕ} (k : Fin (t * S)) : Fin (t * S + t * S + 1) := ⟨t * S + k, by omega⟩
def iC (t : ℕ) : Fin (t * S + t * S + 1) := ⟨t * S + t * S, by omega⟩

/-- The row of outer event (o, t, p): outer history, summed history, summed current value. -/
def oRow (o : Outer) (t : ℕ) (p : Fin S) (u z : ℕ → ℝ) : Fin (t * S + t * S + 1) → ℝ := fun k =>
  if h : (k : ℕ) < t * S then oHist c o t u z ⟨k, h⟩
  else if h' : (k : ℕ) < t * S + t * S then sHist c o t u z ⟨k - t * S, by omega⟩ else sCur c o t p u z

/-- Q_t(u, w) = Uf_t(u_a ⊙ w_b) w_c (outer row u, summed row w). -/
def Q (t : ℕ) (u w : Fin (t * S + t * S + 1) → ℝ) : ℝ := Uf c t (fun k => u (iA k) * w (iB k)) * w (iC t)

lemma oRow_iA (o : Outer) (t : ℕ) (p : Fin S) (u z : ℕ → ℝ) (k : Fin (t * S)) :
    oRow c o t p u z (iA k) = oHist c o t u z k := by
  simp [oRow, iA, k.isLt]

lemma oRow_iB (o : Outer) (t : ℕ) (p : Fin S) (u z : ℕ → ℝ) (k : Fin (t * S)) :
    oRow c o t p u z (iB k) = sHist c o t u z k := by
  simp [oRow, iB, k.isLt]

lemma oRow_iC (o : Outer) (t : ℕ) (p : Fin S) (u z : ℕ → ℝ) : oRow c o t p u z (iC t) = sCur c o t p u z := by
  simp [oRow, iC]

variable {c}

lemma regular_Q (hc : Reg c) (t : ℕ) : ∃ B L, 0 ≤ L ∧ Outer.Regular (Q c t) B L := by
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

lemma sHist_congr (o : Outer) (t : ℕ) (hu : Agree (base S d (4 + 10 * t)) u u')
    (hz : Agree (base S d (4 + 10 * t)) z z') : sHist c o t u z = sHist c o t u' z' := by
  funext k
  have hr := (unflat k).1.isLt
  cases o with
  | fwd μ =>
      have hm : (Slot.zf μ (unflat k).1 (unflat k).2 : Slot S d).major ≤ 4 + 10 * t := by oslot_tac
      exact rgt_congr c μ _ _ (hu.below hm) (hz.below hm)
  | bwd => exact lft_congr c _ (hu.below (by omega)) (hz.below (by omega)) 3 _

lemma sCur_congr (o : Outer) (t : ℕ) (p : Fin S) (hu : Agree (base S d (oSlot o t p : Slot S d).major) u u')
    (hz : Agree (base S d (oSlot o t p : Slot S d).major) z z') : sCur c o t p u z = sCur c o t p u' z' := by
  cases o with
  | fwd μ => exact rgt_congr c μ t p hu hz
  | bwd => exact gyR_congr c t (hu.below (by oslot_tac)) (hz.below (by oslot_tac)) p

/-- The row of outer event (o, t, p) reads below the major of its slot. -/
lemma oRow_congr (o : Outer) (t : ℕ) (p : Fin S) (hu : Agree (base S d (oSlot o t p : Slot S d).major) u u')
    (hz : Agree (base S d (oSlot o t p : Slot S d).major) z z') : oRow c o t p u z = oRow c o t p u' z' := by
  have hm : 4 + 10 * t ≤ (oSlot o t p : Slot S d).major := by cases o <;> oslot_tac
  funext k
  unfold oRow
  rw [oHist_congr o t (hu.below hm) (hz.below hm), sHist_congr o t (hu.below hm) (hz.below hm),
    sCur_congr o t p hu hz]

variable (hc : Reg c) {m : ℕ} {U Zs : (Fin m → ℝ) → ℕ → ℝ} (hU : ∀ b, Plx fun v => U v b) {E : ℕ}
  (hZ : ∀ e < E, Plx fun v => Zs v e)
include hc hU hZ

lemma plx_sHist (o : Outer) {t : ℕ} (hE : base S d (4 + 10 * t) ≤ E) (k : Fin (t * S)) :
    Plx fun v => sHist c o t (U v) (Zs v) k := by
  have hr := (unflat k).1.isLt
  have hE' : base S d (14 + 10 * (unflat k).1) ≤ E := (base_mono (by omega)).trans hE
  cases o with
  | fwd μ => exact plx_rgt hU hZ hE' μ _
  | bwd => exact plx_lft hc hU hZ hE' 3 _

lemma plx_oRow (o : Outer) (t : ℕ) (p : Fin S) (hE : base S d (oSlot o t p : Slot S d).major ≤ E)
    (k : Fin (t * S + t * S + 1)) : Plx fun v => oRow c o t p (U v) (Zs v) k := by
  have hm : base S d (4 + 10 * t) ≤ E := (base_mono (by cases o <;> oslot_tac)).trans hE
  unfold oRow
  split_ifs
  · exact plx_oHist hc hU hZ o hm _
  · exact plx_sHist hc hU hZ o hm _
  · cases o with
    | fwd μ =>
        fin_cases μ
        · exact plx_hR hU p
        · exact plx_hR hU p
        · exact plx_hR hU p
        · exact plx_aR hU hZ ((base_mono (by oslot_tac)).trans hE) p
    | bwd => exact plx_gyR hc hU hZ ((base_mono (by oslot_tac)).trans hE) p

end Rows

/-! ### The executed outer events are averages of Q -/

section Exec

variable (c) {n : ℕ} (A Z : Fin n → ℕ → ℝ)

lemma unflat_pair {t : ℕ} (r : Fin t) (p : Fin S) : unflat (finProdFinEquiv (r, p)) = (r, p) :=
  finProdFinEquiv.symm_apply_apply _

lemma sum_qM (μ : Fin 4) (t : ℕ) (i j : Fin n) :
    ∑ s : Fin t, qM c μ A Z i j s =
      Uf c t (fun k => oHist c (.fwd μ) t (A i) (Z i) k * sHist c (.fwd μ) t (A j) (Z j) k) := by
  unfold Uf qM rankSMap blockOf
  refine sum_congr rfl fun s _ => ?_
  congr 1
  funext r
  refine sum_congr rfl fun p _ => ?_
  simp only [oHist, sHist, unflat_pair]

lemma sum_qM_T (t : ℕ) (l j : Fin n) :
    ∑ s : Fin t, qM c 3 A Z l j s =
      Uf c t (fun k => oHist c .bwd t (A j) (Z j) k * sHist c .bwd t (A l) (Z l) k) := by
  unfold Uf qM rankSMap blockOf
  refine sum_congr rfl fun s _ => ?_
  congr 1
  funext r
  refine sum_congr rfl fun p _ => ?_
  simp only [oHist, sHist, unflat_pair, mul_comm]

lemma evSlot_zf (μ : Fin 4) (t : ℕ) (p : Fin S) (i : Fin n) :
    evSlot c A Z (.zf μ t p) i =
      (∑ j, Q c t (oRow c (.fwd μ) t p (A i) (Z i)) (oRow c (.fwd μ) t p (A j) (Z j))) / n := by
  simp only [evSlot, Q, oRow_iA, oRow_iB, oRow_iC, sum_qM]
  rfl

lemma evSlot_za (t : ℕ) (p : Fin S) (j : Fin n) :
    evSlot c A Z (.za t p) j = (∑ l, Q c t (oRow c .bwd t p (A j) (Z j)) (oRow c .bwd t p (A l) (Z l))) / n := by
  simp only [evSlot, Q, oRow_iA, oRow_iB, oRow_iC, sum_qM_T]
  rfl

end Exec

end TensorEngine.Programs.AttentionAdam.Prog
