/- Causal reads and execution for the fixed-horizon GenX filter program. The reconstructed weights
   obey the update maps exactly, including their μP width factors. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.MlpT

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

/-! ### The row functions read the G-vars and moments of earlier stages only -/

section Congr

variable {act dact dl : ℝ → ℝ} {U W V : HistoryLinear} {T : ℕ}

/-- The start of block t. -/
abbrev bS (T t : ℕ) : ℕ := 2 + bsz T * t

lemma bIdx_lt_bS {r t : ℕ} (h : r < t) : bIdx T r < bS T t := by
  have := bsz_mul_lt T h; unfold bS bIdx; unfold bsz at this ⊢; omega
lemma qIdx_lt_bIdx {q r : ℕ} (hq : q < T) : qIdx T q r < bIdx T r := by unfold qIdx bIdx; omega
lemma bS_le_bS {s t : ℕ} (h : s ≤ t) : bS T s ≤ bS T t := by
  have := Nat.mul_le_mul_left (bsz T) h; unfold bS; omega
lemma bS_le_fIdx (t : ℕ) : bS T t ≤ fIdx T t := by unfold bS fIdx; omega
lemma pIdx_lt_fIdx {r t : ℕ} (hr : r < T) : pIdx T r t < fIdx T t := by unfold pIdx fIdx; omega
lemma outIdx_lt_fIdx {r t : ℕ} (h : r < t) : outIdx T r < fIdx T t := by
  have := bsz_mul_lt T h; unfold outIdx fIdx; unfold bsz at this ⊢; omega

lemma filterH1_congr (u u' m m' : ℕ → ℝ) :
    ∀ t ≤ T, (∀ i < bS T t, u i = u' i) → (∀ b < bS T t, m b = m' b) →
      filterH1 act dact T U W u m t = filterH1 act dact T U W u' m' t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro htT hu hm
  cases t with
  | zero =>
    rw [filterH1, filterH1]
    exact hu 0 (by unfold bS; omega)
  | succ t =>
    have hrec (s : ℕ) (hs : s ≤ t) :
        filterH1 act dact T U W u m s = filterH1 act dact T U W u' m' s :=
      ih s (by omega) (by omega)
        (fun i hi => hu i (hi.trans_le (bS_le_bS (by omega))))
        (fun b hb => hm b (hb.trans_le (bS_le_bS (by omega))))
    rw [filterH1, filterH1, hrec t le_rfl]
    congr 1
    funext s
    have hs : (s : ℕ) ≤ t := Nat.lt_succ_iff.mp s.isLt
    have hb := bIdx_lt_bS (T := T) s.isLt
    rw [hrec s hs, hu _ hb]
    congr 2
    exact Finset.sum_congr rfl fun r _ => by
      rw [hrec r (r.isLt.le.trans hs), hm _ ((qIdx_lt_bIdx (by omega)).trans hb)]

lemma filterH2_congr (u u' m m' : ℕ → ℝ) :
    ∀ t ≤ T, (∀ i ≤ fIdx T t, u i = u' i) → (∀ b < fIdx T t, m b = m' b) →
      filterH2 act dact dl T W V u m t = filterH2 act dact dl T W V u' m' t ∧
        filterV act dact dl T W V u m t = filterV act dact dl T W V u' m' t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro htT hu hm
  have ih' : ∀ r < t, filterH2 act dact dl T W V u m r = filterH2 act dact dl T W V u' m' r ∧
      filterV act dact dl T W V u m r = filterV act dact dl T W V u' m' r := fun r hr =>
    ih r hr (by omega) (fun i hi => hu i (hi.trans (fIdx_lt_fIdx T hr).le))
      (fun b hb => hm b (hb.trans (fIdx_lt_fIdx T hr)))
  have hv : filterV act dact dl T W V u m t = filterV act dact dl T W V u' m' t := by
    unfold filterV
    rw [hu 1 (one_lt_fIdx T t).le]
    congr 1
    exact Finset.sum_congr rfl fun s _ => by rw [(ih' s s.isLt).1, hm _ (outIdx_lt_fIdx s.isLt)]
  refine ⟨?_, hv⟩
  rw [filterH2_eq, filterH2_eq, hu _ le_rfl]
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  unfold filterD2
  rw [hm _ (pIdx_lt_fIdx (by omega)), hm _ (outIdx_lt_fIdx r.isLt), (ih' r r.isLt).1, (ih' r r.isLt).2]

lemma filterD2_congr (u u' m m' : ℕ → ℝ) {t : ℕ} (htT : t ≤ T) (hu : ∀ i ≤ fIdx T t, u i = u' i)
    (hm : ∀ b ≤ outIdx T t, m b = m' b) :
    filterD2 act dact dl T W V u m t = filterD2 act dact dl T W V u' m' t := by
  have h := filterH2_congr (act := act) (dact := dact) (dl := dl) (W := W) (V := V)
    u u' m m' t htT hu (fun b hb => hm b (hb.trans (fIdx_lt_outIdx T t)).le)
  unfold filterD2
  rw [hm _ le_rfl, h.1, h.2]

end Congr

/-! ### The program's G-vars and moments in terms of the row functions -/

section Prog

variable (act dact dl : ℝ → ℝ) (T : ℕ) (U W V : HistoryLinear) {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ)

lemma eg_castLE {k K : ℕ} (h : k ≤ K) (w : Fin K → ℝ) {i : ℕ} (hi : i < k) :
    eg (fun c : Fin k => w (Fin.castLE h c)) i = eg w i := by
  simp only [eg, dif_pos hi, dif_pos (lt_of_lt_of_le hi h)]
  rfl

lemma eg_mom {k : ℕ} (f : ℕ → ℝ) {b : ℕ} (hb : b < k) : eg (fun c : Fin k => f c) b = f b := by
  simp only [eg, dif_pos hb]

/-- The input of instruction k of the program, read from the full array. -/
lemma filterG_col {k : ℕ} (hk : k < tK T) (i : Fin n) :
    filterG act dact dl T U W V Ws i ⟨k, hk⟩
      = (if tTr T k then Ops.linearT (1 / Real.sqrt n) (blk Ws (tMat T k))
            (fun j => filterPhi act dact dl T U W V k (fun b : Fin k => filterMo act dact dl T U W V Ws b)
              (fun c => filterG act dact dl T U W V Ws j (Fin.castLE hk.le c)))
          else Ops.linear (1 / Real.sqrt n) (blk Ws (tMat T k))
            (fun j => filterPhi act dact dl T U W V k (fun b : Fin k => filterMo act dact dl T U W V Ws b)
              (fun c => filterG act dact dl T U W V Ws j (Fin.castLE hk.le c)))) i := by
  unfold filterG
  rw [gvarsT_col (tMat T) (tTr T) _ Ws hk i]
  have hx : xin (xM (fun _ => 1) (filterPhi act dact dl T U W V) (filterPsi act dact dl T U W V))
      (gvarsT (tMat T) (tTr T) (xM (fun _ => 1) (filterPhi act dact dl T U W V) (filterPsi act dact dl T U W V)) n k Ws) k
      = fun j => filterPhi act dact dl T U W V k (fun b : Fin k => filterMo act dact dl T U W V Ws b)
          (fun c => filterG act dact dl T U W V Ws j (Fin.castLE hk.le c)) := by
    funext j
    rw [xin_xM_gvarsT (tMat T) (tTr T) Ws _ _ _ hk.le j, one_mul]
  rw [hx]

/-- (P1) The forward use at step t ≤ T: g^(fIdx t) = W_0 act(h1_t)/√n. -/
lemma filterG_fIdx {t : ℕ} (htT : t ≤ T) (i : Fin n) :
    filterRow act dact dl T U W V Ws i (fIdx T t)
      = (∑ j, blk Ws 0 i j * act (filterH1 act dact T U W (filterRow act dact dl T U W V Ws j) (filterMo act dact dl T U W V Ws) t))
        * (1 / Real.sqrt n) := by
  have hk := fIdx_lt_tK T htT
  simp only [eg, dif_pos hk]
  rw [filterG_col act dact dl T U W V Ws hk i, tTr_fIdx, tMat_fIdx]
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  unfold filterPhi
  rw [if_pos ⟨two_le_fIdx T t, posOf_fIdx T t⟩, stepOf_fIdx]
  congr 2
  exact filterH1_congr _ _ _ _ t htT (fun i hi => eg_castLE _ _ (lt_of_lt_of_le hi (bS_le_fIdx t)))
    (fun b hb => eg_mom _ (lt_of_lt_of_le hb (bS_le_fIdx t)))

/-- (P2) The transposed use at step t < T: g^(bIdx t) = W_0ᵀ δh2_t/√n. -/
lemma filterG_bIdx {t : ℕ} (htT : t < T) (i : Fin n) :
    filterRow act dact dl T U W V Ws i (bIdx T t)
      = (∑ l, filterD2 act dact dl T W V (filterRow act dact dl T U W V Ws l) (filterMo act dact dl T U W V Ws) t * blk Ws 0 l i)
        * (1 / Real.sqrt n) := by
  have hk := bIdx_lt_tK T htT.le
  simp only [eg, dif_pos hk]
  rw [filterG_col act dact dl T U W V Ws hk i, tTr_bIdx T htT, tMat_bIdx T htT]
  simp only [if_true, Ops.linearT_apply]
  congr 1
  refine Finset.sum_congr rfl fun l _ => ?_
  unfold filterPhi
  rw [if_neg (by rw [posOf_bIdx]; omega), if_pos ⟨two_le_bIdx T t, posOf_bIdx T t, by rwa [stepOf_bIdx]⟩,
    stepOf_bIdx]
  congr 1
  exact filterD2_congr _ _ _ _ htT.le
    (fun i hi => eg_castLE _ _ (lt_of_le_of_lt hi (fIdx_lt_bIdx T t)))
    (fun b hb => eg_mom _ (lt_of_le_of_lt hb (outIdx_lt_bIdx T t)))

lemma idx_lt_tK {p t : ℕ} (hp : p < bsz T) (ht : t ≤ T) : 2 + (p + bsz T * t) < tK T := by
  have := Nat.mul_le_mul_left (bsz T) (show t + 1 ≤ T + 1 by omega)
  rw [Nat.mul_add, mul_one] at this
  unfold tK
  omega

lemma filterMo_eq {b : ℕ} (hb : b < tK T) :
    filterMo act dact dl T U W V Ws b = (∑ i, filterPsi act dact dl T U W V b (fun c : Fin b => filterMo act dact dl T U W V Ws c)
      (fun c => filterG act dact dl T U W V Ws i (Fin.castLE hb.le c))) / n := by
  show momF _ _ b = _
  rw [momF_eq, dif_pos hb.le]

/-- (P3) The output moment f_t = ⟨v_t, act(h2_t)⟩_n (t ≤ T). -/
lemma filterMo_out {t : ℕ} (htT : t ≤ T) :
    filterMo act dact dl T U W V Ws (outIdx T t)
      = (∑ i, filterV act dact dl T W V (filterRow act dact dl T U W V Ws i) (filterMo act dact dl T U W V Ws) t
          * act (filterH2 act dact dl T W V (filterRow act dact dl T U W V Ws i) (filterMo act dact dl T U W V Ws) t)) / n := by
  have hk : outIdx T t < tK T := idx_lt_tK T (by unfold bsz; omega) htT
  rw [filterMo_eq act dact dl T U W V Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  unfold filterPsi
  rw [posOf_outIdx, stepOf_outIdx, if_neg (by omega), if_pos ⟨by unfold outIdx; omega, rfl⟩]
  have h := filterH2_congr (act := act) (dact := dact) (dl := dl) (W := W) (V := V)
    (eg fun c : Fin (outIdx T t) => filterG act dact dl T U W V Ws i (Fin.castLE hk.le c)) (filterRow act dact dl T U W V Ws i)
    (eg fun c : Fin (outIdx T t) => filterMo act dact dl T U W V Ws c) (filterMo act dact dl T U W V Ws) t htT
    (fun j hj => eg_castLE _ _ (lt_of_le_of_lt hj (fIdx_lt_outIdx T t)))
    (fun b hb => eg_mom _ (hb.trans (fIdx_lt_outIdx T t)))
  rw [h.1, h.2]

/-- (P4) The moment ⟨act(h1_r), act(h1_t)⟩_n (r < t ≤ T). -/
lemma filterMo_p {r t : ℕ} (hrt : r < t) (htT : t ≤ T) :
    filterMo act dact dl T U W V Ws (pIdx T r t)
      = (∑ i, act (filterH1 act dact T U W (filterRow act dact dl T U W V Ws i) (filterMo act dact dl T U W V Ws) r)
          * act (filterH1 act dact T U W (filterRow act dact dl T U W V Ws i) (filterMo act dact dl T U W V Ws) t)) / n := by
  have hrT : r < T := lt_of_lt_of_le hrt htT
  have hk : pIdx T r t < tK T := idx_lt_tK T (by unfold bsz; omega) htT
  rw [filterMo_eq act dact dl T U W V Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hp : posOf T (pIdx T r t) = r := posOf_eq T (by unfold bsz; omega)
  have hs : stepOf T (pIdx T r t) = t := stepOf_eq T (by unfold bsz; omega)
  unfold filterPsi
  rw [hp, hs, if_pos ⟨by unfold pIdx; omega, hrT, hrt⟩]
  have hbt : bS T t ≤ pIdx T r t := by unfold bS pIdx; omega
  have hr := filterH1_congr (act := act) (dact := dact) (U := U) (W := W)
    (eg fun c : Fin (pIdx T r t) => filterG act dact dl T U W V Ws i (Fin.castLE hk.le c)) (filterRow act dact dl T U W V Ws i)
    (eg fun c : Fin (pIdx T r t) => filterMo act dact dl T U W V Ws c) (filterMo act dact dl T U W V Ws) r hrT.le
    (fun j hj => eg_castLE _ _ (lt_of_lt_of_le hj ((bS_le_bS hrt.le).trans hbt)))
    (fun b hb => eg_mom _ (lt_of_lt_of_le hb ((bS_le_bS hrt.le).trans hbt)))
  have ht := filterH1_congr (act := act) (dact := dact) (U := U) (W := W)
    (eg fun c : Fin (pIdx T r t) => filterG act dact dl T U W V Ws i (Fin.castLE hk.le c)) (filterRow act dact dl T U W V Ws i)
    (eg fun c : Fin (pIdx T r t) => filterMo act dact dl T U W V Ws c) (filterMo act dact dl T U W V Ws) t htT
    (fun j hj => eg_castLE _ _ (lt_of_lt_of_le hj hbt))
    (fun b hb => eg_mom _ (lt_of_lt_of_le hb hbt))
  rw [hr, ht]

/-- (P5) The moment ⟨δh2_r, δh2_t⟩_n (r < t ≤ T). -/
lemma filterMo_q {r t : ℕ} (hrt : r < t) (htT : t ≤ T) :
    filterMo act dact dl T U W V Ws (qIdx T r t)
      = (∑ i, filterD2 act dact dl T W V (filterRow act dact dl T U W V Ws i) (filterMo act dact dl T U W V Ws) r
          * filterD2 act dact dl T W V (filterRow act dact dl T U W V Ws i) (filterMo act dact dl T U W V Ws) t) / n := by
  have hrT : r < T := lt_of_lt_of_le hrt htT
  have hk : qIdx T r t < tK T := idx_lt_tK T (by unfold bsz; omega) htT
  rw [filterMo_eq act dact dl T U W V Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hp : posOf T (qIdx T r t) = T + 2 + r := posOf_eq T (by unfold bsz; omega)
  have hs : stepOf T (qIdx T r t) = t := stepOf_eq T (by unfold bsz; omega)
  unfold filterPsi
  rw [hp, hs, if_neg (by omega), if_neg (by omega),
    if_pos ⟨by unfold qIdx; omega, by omega, by omega, by omega⟩, show T + 2 + r - (T + 2) = r by omega]
  have hft : fIdx T t < qIdx T r t := by unfold fIdx qIdx; omega
  have hot : outIdx T t < qIdx T r t := by unfold outIdx qIdx; omega
  have hfr : fIdx T r < fIdx T t := fIdx_lt_fIdx T hrt
  have hor : outIdx T r < fIdx T t := outIdx_lt_fIdx hrt
  rw [filterD2_congr (eg fun c : Fin (qIdx T r t) => filterG act dact dl T U W V Ws i (Fin.castLE hk.le c))
      (filterRow act dact dl T U W V Ws i) (eg fun c : Fin (qIdx T r t) => filterMo act dact dl T U W V Ws c)
      (filterMo act dact dl T U W V Ws) hrT.le
      (fun j hj => eg_castLE _ _ (lt_of_le_of_lt hj (hfr.trans hft)))
      (fun b hb => eg_mom _ (lt_of_le_of_lt hb (hor.trans hft))),
    filterD2_congr (eg fun c : Fin (qIdx T r t) => filterG act dact dl T U W V Ws i (Fin.castLE hk.le c))
      (filterRow act dact dl T U W V Ws i) (eg fun c : Fin (qIdx T r t) => filterMo act dact dl T U W V Ws c)
      (filterMo act dact dl T U W V Ws) htT
      (fun j hj => eg_castLE _ _ (lt_of_le_of_lt hj hft))
      (fun b hb => eg_mom _ (lt_of_le_of_lt hb hot))]

end Prog

/-! ### Realization by update maps -/

section Exec

variable (act dact dl : ℝ → ℝ) (T : ℕ) (U W V : HistoryLinear) {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ)

local notation "rH₁" => fun t i => filterH1 act dact T U W (filterRow act dact dl T U W V Ws i)
  (filterMo act dact dl T U W V Ws) t
local notation "rH₂" => fun t i => filterH2 act dact dl T W V (filterRow act dact dl T U W V Ws i)
  (filterMo act dact dl T U W V Ws) t
local notation "rV" => fun t i => filterV act dact dl T W V (filterRow act dact dl T U W V Ws i)
  (filterMo act dact dl T U W V Ws) t
local notation "rD" => fun t i => filterD2 act dact dl T W V (filterRow act dact dl T U W V Ws i)
  (filterMo act dact dl T U W V Ws) t

/-- Weights reconstructed from the rows of the fixed-horizon program. -/
def filterState (t : ℕ) : NetState n :=
  (fun i => ![rH₁ t i, 0],
    fun i j => W.retention t * blk Ws 0 i j +
      (∑ s : Fin t, W.weight t s * (rD s i * act (rH₁ s j))) / Real.sqrt n,
    rV t)

lemma filterState_h1 (t : ℕ) (i : Fin n) :
    netH1 (filterState act dact dl T U W V Ws t).1 ![1, 0] i = rH₁ t i := by
  simp [netH1_apply, filterState, Fin.sum_univ_two]

private theorem linear_history (t : ℕ) (A : Fin n → Fin n → ℝ) (d x : Fin t → Fin n → ℝ)
    (z : Fin n → ℝ) (i : Fin n) :
    (∑ j, (W.retention t * A i j + (∑ s : Fin t, W.weight t s * (d s i * x s j)) / Real.sqrt n) * z j)
      * (1 / Real.sqrt n) =
    W.retention t * ((∑ j, A i j * z j) * (1 / Real.sqrt n)) +
      ∑ s : Fin t, W.weight t s * (((∑ j, x s j * z j) / n) * d s i) := by
  have eq (j : Fin n) :
      (W.retention t * A i j + (∑ s : Fin t, W.weight t s * (d s i * x s j)) / Real.sqrt n) * z j *
        (1 / Real.sqrt n) =
      W.retention t * (A i j * z j * (1 / Real.sqrt n)) +
        ∑ s : Fin t, (W.weight t s * d s i / n) * (x s j * z j) := by
    rw [add_mul, add_mul]
    congr 1
    · ring
    · calc
        _ = (∑ s : Fin t, W.weight t s * (d s i * x s j)) * z j *
            ((1 / Real.sqrt n) * (1 / Real.sqrt n)) := by ring
        _ = _ := by
          rw [inv_sqrt_mul_inv_sqrt n, Finset.sum_mul, Finset.sum_mul]
          exact Finset.sum_congr rfl fun s _ => by ring
  rw [Finset.sum_mul]
  simp_rw [eq, Finset.sum_add_distrib]
  rw [← Finset.mul_sum, ← Finset.sum_mul]
  congr 1
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro s _
  rw [← Finset.mul_sum]
  ring

lemma filterState_linear (t : ℕ) (z : Fin n → ℝ) (i : Fin n) :
    Ops.linear (1 / Real.sqrt n) (filterState act dact dl T U W V Ws t).2.1 z i =
      W.retention t * Ops.linear (1 / Real.sqrt n) (blk Ws 0) z i +
      ∑ s : Fin t, W.weight t s * (((∑ j, act (rH₁ s j) * z j) / n) * rD s i) := by
  simpa only [Ops.linear_apply, filterState] using
    linear_history W t (blk Ws 0) (fun s i => rD s i) (fun s j => act (rH₁ s j)) z i

lemma filterState_linearT (t : ℕ) (z : Fin n → ℝ) (i : Fin n) :
    Ops.linearT (1 / Real.sqrt n) (filterState act dact dl T U W V Ws t).2.1 z i =
      W.retention t * Ops.linearT (1 / Real.sqrt n) (blk Ws 0) z i +
      ∑ s : Fin t, W.weight t s * (((∑ j, rD s j * z j) / n) * act (rH₁ s i)) := by
  simpa only [Ops.linearT_apply, filterState, mul_comm]
    using linear_history W t (fun i j => blk Ws 0 j i) (fun s i => act (rH₁ s i)) (fun s j => rD s j) z i

lemma filterState_h2 {t : ℕ} (ht : t ≤ T) (i : Fin n) :
    netH2 act (filterState act dact dl T U W V Ws t).2.1
      (filterState act dact dl T U W V Ws t).1 ![1, 0] i = rH₂ t i := by
  unfold netH2
  simp_rw [filterState_h1]
  rw [filterState_linear, filterH2_eq, filterG_fIdx act dact dl T U W V Ws ht i, Ops.linear_apply]
  congr 1
  apply Finset.sum_congr rfl
  intro s _
  rw [filterMo_p act dact dl T U W V Ws s.isLt ht]

/-- The visible finite-width output is exactly its program moment. -/
theorem filterState_out {t : ℕ} (ht : t ≤ T) :
    netOut act (filterState act dact dl T U W V Ws t).2.1 (filterState act dact dl T U W V Ws t).1
      (filterState act dact dl T U W V Ws t).2.2 ![1, 0] =
      filterMo act dact dl T U W V Ws (outIdx T t) := by
  rw [netOut_apply, filterMo_out act dact dl T U W V Ws ht, mul_one_div]
  simp_rw [filterState_h2 act dact dl T U W V Ws ht] <;> rfl

lemma filterState_delta {t : ℕ} (ht : t ≤ T) (i : Fin n) :
    netDelta2 act dact dl (filterState act dact dl T U W V Ws t).2.1
      (filterState act dact dl T U W V Ws t).1 (filterState act dact dl T U W V Ws t).2.2 ![1, 0] i =
      rD t i := by
  unfold netDelta2 filterD2
  rw [filterState_out act dact dl T U W V Ws ht, filterState_h2 act dact dl T U W V Ws ht] <;> rfl

lemma filterState_dx1 {t : ℕ} (ht : t < T) (i : Fin n) :
    netDx1 act dact dl (filterState act dact dl T U W V Ws t).2.1
      (filterState act dact dl T U W V Ws t).1 (filterState act dact dl T U W V Ws t).2.2 ![1, 0] i =
      W.retention t * filterRow act dact dl T U W V Ws i (bIdx T t) +
      ∑ s : Fin t, W.weight t s *
        (filterMo act dact dl T U W V Ws (qIdx T s t) * act (rH₁ s i)) := by
  unfold netDx1
  let st := filterState act dact dl T U W V Ws t
  have hd : netDelta2 act dact dl st.2.1 st.1 st.2.2 ![1, 0] = rD t :=
    funext (filterState_delta act dact dl T U W V Ws ht.le)
  change Ops.linearT _ st.2.1 (netDelta2 act dact dl st.2.1 st.1 st.2.2 ![1, 0]) i = _
  rw [hd]
  dsimp only [st]
  rw [filterState_linearT, filterG_bIdx act dact dl T U W V Ws ht i, Ops.linearT_apply]
  congr 1
  apply Finset.sum_congr rfl
  intro s _
  rw [filterMo_q act dact dl T U W V Ws s.isLt ht.le]

lemma filterState_zero :
    filterState act dact dl T U W V Ws 0 =
      (fun i => ![filterRow act dact dl T U W V Ws i 0, 0], blk Ws 0,
        fun i => filterRow act dact dl T U W V Ws i 1) := by
  simp [filterState, filterH1, filterV, HistoryLinear.retention]

/-- The reconstructed trajectory takes the specified map step on its coherent gradients. -/
theorem filterState_succ {t : ℕ} (ht : t < T) :
    filterState act dact dl T U W V Ws (t + 1) =
      historyStep act dact dl U.entry W.matrix V.entry t
        (fun s => filterState act dact dl T U W V Ws s) := by
  have hs (s : Fin (t + 1)) : (s : ℕ) < T := s.isLt.trans_le (Nat.succ_le_of_lt ht)
  have hdx (s : Fin (t + 1)) :=
    filterState_dx1 act dact dl T U W V Ws (hs s)
  have hd (s : Fin (t + 1)) :=
    filterState_delta act dact dl T U W V Ws (hs s).le
  have hh (s : Fin (t + 1)) :=
    filterState_h2 act dact dl T U W V Ws (hs s).le
  have ho (s : Fin (t + 1)) :=
    filterState_out act dact dl T U W V Ws (hs s).le
  apply Prod.ext
  · funext i j
    fin_cases j
    · change (filterState act dact dl T U W V Ws (t + 1)).1 i 0 =
        (historyStep act dact dl U.entry W.matrix V.entry t
          (fun s => filterState act dact dl T U W V Ws s)).1 i 0
      simp only [historyStep, hdx, filterState_h1]
      simp only [filterState, Matrix.cons_val_zero, mul_one]
      rw [filterH1]
    · simp [historyStep, filterState, HistoryLinear.entry]
  · apply Prod.ext
    · funext i j
      simp only [historyStep, hd, filterState_h1]
      simp only [filterState]
      exact (W.matrix_composed t (blk Ws 0)
        (fun s i j => rD s i * act (rH₁ s j)) i j).symm
    · funext i
      simp only [historyStep, ho, hh]
      simp only [filterState, filterV]
      exact (V.entry_composed t _ _).symm

end Exec

/-! ### SGD specialization -/

section SGD

variable {act dact dl : ℝ → ℝ} {η : ℝ} {T n : ℕ} {Ws : Idx (tK T + 1) n → ℝ}

theorem sgd_filterState_eq {t : ℕ} (ht : t ≤ T) :
    filterState act dact dl T (sgdLinear η) (sgdLinear η) (sgdLinear η) Ws t =
      tState act dact dl η T Ws t := by
  induction t with
  | zero => rw [filterState_zero]; rfl
  | succ t ih =>
    rw [filterState_succ _ _ _ _ _ _ _ _ (by omega), sgdLinear_entry, sgdLinear_matrix]
    simp only [historyStep, sgdEnt, Fin.val_last, ih (by omega : t ≤ T)]
    apply Prod.ext
    · funext i j
      have hn := n_ne_zero_of i
      simp only [tState, netStepU, netGradU]
      field_simp
    · apply Prod.ext
      · funext i j
        have hn := n_ne_zero_of i
        simp only [tState, netStepW, netGradW, sgdMat, Fin.val_last, ih (by omega : t ≤ T)]
        field_simp
      · funext i
        have hn := n_ne_zero_of i
        simp only [tState, netStepV, netGradV]
        field_simp

variable (act dact dl η T Ws)

/-- The invariant after t executed steps. -/
def tInv (t : ℕ) : Prop :=
  (∀ i, netH1 (tState act dact dl η T Ws t).1 ![1, 0] i
      = h1F act dact η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) t) ∧
  (∀ i, (tState act dact dl η T Ws t).2.2 i
      = vF act dact dl η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) t) ∧
  (∀ (x : Fin n → ℝ) i, (∑ j, (tState act dact dl η T Ws t).2.1 i j * x j) * (1 / Real.sqrt n)
      = (∑ j, blk Ws 0 i j * x j) * (1 / Real.sqrt n)
        - η * ∑ s : Fin t, ((∑ j, act (h1F act dact η T (tRw act dact dl η T Ws j) (tMo act dact dl η T Ws) s)
            * x j) / n) * d2F act dact dl η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) s) ∧
  (∀ (y : Fin n → ℝ) j, (∑ l, y l * (tState act dact dl η T Ws t).2.1 l j) * (1 / Real.sqrt n)
      = (∑ l, y l * blk Ws 0 l j) * (1 / Real.sqrt n)
        - η * ∑ s : Fin t, ((∑ l, d2F act dact dl η T (tRw act dact dl η T Ws l) (tMo act dact dl η T Ws) s
            * y l) / n) * act (h1F act dact η T (tRw act dact dl η T Ws j) (tMo act dact dl η T Ws) s))

variable {act dact dl η T Ws}

theorem tInv_all (t : ℕ) (ht : t ≤ T) : tInv act dact dl η T Ws t := by
  unfold tInv
  rw [← sgd_filterState_eq ht]
  refine ⟨filterState_h1 act dact dl T _ _ _ Ws t, fun _ => rfl, fun x i => ?_, fun y j => ?_⟩
  · simpa only [Ops.linear_apply, sgdLinear_retention, one_mul, sgdLinear_weight, Finset.mul_sum, ← Finset.sum_neg_distrib,
      neg_mul, sub_eq_add_neg] using filterState_linear act dact dl T (sgdLinear η) (sgdLinear η) (sgdLinear η) Ws t x i
  · simpa only [Ops.linearT_apply, sgdLinear_retention, one_mul, sgdLinear_weight, Finset.mul_sum, ← Finset.sum_neg_distrib,
      neg_mul, sub_eq_add_neg, mul_comm] using
      filterState_linearT act dact dl T (sgdLinear η) (sgdLinear η) (sgdLinear η) Ws t y j

lemma tInv_delta2 {t : ℕ} (htT : t ≤ T) (i : Fin n) :
    netDelta2 act dact dl (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
        (tState act dact dl η T Ws t).2.2 ![1, 0] i
      = d2F act dact dl η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) t := by
  rw [← sgd_filterState_eq htT]
  exact filterState_delta act dact dl T _ _ _ Ws htT i

/-- **The T-step program is T executed SGD steps**: after t ≤ T steps the executed network's output on the training
    input is the program moment f_t, its first and second layers are h1_t and h2_t, its readout weights are v_t. -/
theorem tState_out {t : ℕ} (htT : t ≤ T) :
    netOut act (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
        (tState act dact dl η T Ws t).2.2 ![1, 0]
      = momF (tPsi act dact dl η T) (tG act dact dl η T Ws) (outIdx T t) ∧
    (∀ i, netH1 (tState act dact dl η T Ws t).1 ![1, 0] i
      = h1F act dact η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) t) ∧
    (∀ i, netH2 act (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1 ![1, 0] i
      = h2F act dact dl η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) t) ∧
    (∀ i, (tState act dact dl η T Ws t).2.2 i
      = vF act dact dl η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) t) := by
  rw [← sgd_filterState_eq htT]
  exact ⟨filterState_out act dact dl T _ _ _ Ws htT, filterState_h1 act dact dl T _ _ _ Ws t,
    filterState_h2 act dact dl T _ _ _ Ws htT, fun _ => rfl⟩

end SGD

/-! ### The executed outputs along training converge -/

section ExecLimit

variable {act dact dl : ℝ → ℝ} {η : ℝ} {T : ℕ}

open Filter Topology

/-- **The executed network's output after t ≤ T μP SGD steps converges in probability** to the limit moment f*_t
    (hypotheses of `mlpT_limit`). -/
theorem tExec_out_limit (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hη : η ≠ 0)
    (hinj : Function.Injective act) (hdact : ∀ x, dact x ≠ 0) (hdact2 : ∃ y1 y2, dact y1 ≠ dact y2)
    (hdl : ∀ f, dl f ≠ 0) (hbd : ∃ B, ∀ x, |act x| ≤ B) {t : ℕ} (htT : t ≤ T) :
    ∀ ε > 0, Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ε ≤ |netOut act
        (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0]
      - ∫ ξ, tPsi act dact dl η T (outIdx T t)
          (fun c : Fin (outIdx T t) => pg (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T)
            (tPsi act dact dl η T) (tK T) (outIdx T t)) 4 c c)
          (zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (outIdx T t)
            (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T)
              (outIdx T t)) ξ)
        ∂(stdPi (outIdx T t))|}) atTop (𝓝 0) := by
  intro ε hε
  have hk : outIdx T t < tK T := idx_lt_tK T (by unfold bsz; omega) htT
  have h := (mlpT_limit ha hd hl hη hinj hdact hdact2 hdl hbd).2.2 (outIdx T t) hk.le ε hε
  refine h.congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  rw [(tState_out (act := act) (dact := dact) (dl := dl) (η := η) (Ws := Ws) htT).1]

end ExecLimit

end TensorEngine.Programs.GenX
