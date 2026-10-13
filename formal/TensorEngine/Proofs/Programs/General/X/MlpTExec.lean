/- The T-step program of `MlpTDefs.lean` IS T executed SGD steps (induction on the one-step identification).

   Executed network (`MlpDefs.lean`, section Net): input x0 = (1, 0), weights U : n x 2 (only the first column
   enters, h1 = U x0), W : n x n, v : n; one SGD step = (`netStepU`, `netStepW`, `netStepV`) with learning rate η n
   (gradients = derivatives of the loss: `netGrad*_hasDerivAt`). Starting from the program's arrays as weights
   (U = [g0, 0], W = W_0, v = g1), after t ≤ T executed steps (`tState`): the first layer is h1_t (`h1F`), the
   readout weights are v_t (`vF`), W_t acts as W_0 − η Σ_(s<t) δh2_s act(h1_s)ᵀ/√n, the second layer is h2_t (`h2F`)
   and the output is the program moment f_t (`tState_out`). Every width, every weight value. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MlpT

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

/-! ### The row functions read the G-vars and moments of earlier stages only -/

section Congr

variable {act dact dl : ℝ → ℝ} {η : ℝ} {T : ℕ}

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

lemma h1F_congr2 (u u' m m' : ℕ → ℝ) :
    ∀ t ≤ T, (∀ i < bS T t, u i = u' i) → (∀ b < bS T t, m b = m' b) →
      h1F act dact η T u m t = h1F act dact η T u' m' t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro htT hu hm
  cases t with
  | zero => rw [h1F_zero, h1F_zero]; exact hu 0 (by unfold bS; omega)
  | succ t =>
      have hu' : ∀ i < bS T t, u i = u' i := fun i hi => hu i (lt_of_lt_of_le hi (bS_le_bS (Nat.le_succ t)))
      have hm' : ∀ b < bS T t, m b = m' b := fun b hb => hm b (lt_of_lt_of_le hb (bS_le_bS (Nat.le_succ t)))
      have hr : ∀ r : Fin t, h1F act dact η T u m r = h1F act dact η T u' m' r := fun r =>
        ih r (Nat.lt_succ_of_lt r.isLt) (by have := r.isLt; omega)
          (fun i hi => hu i (lt_of_lt_of_le hi (bS_le_bS (by omega))))
          (fun b hb => hm b (lt_of_lt_of_le hb (bS_le_bS (by omega))))
      have hsum : (∑ r : Fin t, m (qIdx T r t) * act (h1F act dact η T u m r))
          = ∑ r : Fin t, m' (qIdx T r t) * act (h1F act dact η T u' m' r) :=
        Finset.sum_congr rfl fun r _ => by
          rw [hr r, hm _ ((qIdx_lt_bIdx (by omega)).trans (bIdx_lt_bS (Nat.lt_succ_self t)))]
      rw [h1F_succ, h1F_succ, ih t (Nat.lt_succ_self t) (by omega) hu' hm', hsum,
        hu _ (bIdx_lt_bS (Nat.lt_succ_self t))]

lemma h2F_congr2 (u u' m m' : ℕ → ℝ) :
    ∀ t ≤ T, (∀ i ≤ fIdx T t, u i = u' i) → (∀ b < fIdx T t, m b = m' b) →
      h2F act dact dl η T u m t = h2F act dact dl η T u' m' t ∧
        vF act dact dl η T u m t = vF act dact dl η T u' m' t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro htT hu hm
  have ih' : ∀ r < t, h2F act dact dl η T u m r = h2F act dact dl η T u' m' r ∧
      vF act dact dl η T u m r = vF act dact dl η T u' m' r := fun r hr =>
    ih r hr (by omega) (fun i hi => hu i (hi.trans (fIdx_lt_fIdx T hr).le))
      (fun b hb => hm b (hb.trans (fIdx_lt_fIdx T hr)))
  have h1 : u 1 = u' 1 := hu 1 (one_lt_fIdx T t).le
  have hv : vF act dact dl η T u m t = vF act dact dl η T u' m' t := by
    unfold vF
    rw [h1]
    congr 2
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [(ih' s s.isLt).1, hm _ (outIdx_lt_fIdx s.isLt)]
  refine ⟨?_, hv⟩
  rw [h2F_eq, h2F_eq, hu _ le_rfl]
  congr 2
  refine Finset.sum_congr rfl fun r _ => ?_
  unfold d2F
  rw [hm _ (pIdx_lt_fIdx (by omega)), hm _ (outIdx_lt_fIdx r.isLt), (ih' r r.isLt).1, (ih' r r.isLt).2]

lemma d2F_congr2 (u u' m m' : ℕ → ℝ) {t : ℕ} (htT : t ≤ T) (hu : ∀ i ≤ fIdx T t, u i = u' i)
    (hm : ∀ b ≤ outIdx T t, m b = m' b) :
    d2F act dact dl η T u m t = d2F act dact dl η T u' m' t := by
  have h := h2F_congr2 (act := act) (dact := dact) (dl := dl) (η := η) u u' m m' t htT hu (fun b hb => hm b (hb.trans (fIdx_lt_outIdx T t)).le)
  unfold d2F
  rw [hm _ le_rfl, h.1, h.2]

end Congr

/-! ### The program's G-vars and moments in terms of the row functions -/

section Prog

variable (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ)

lemma eg_castLE {k K : ℕ} (h : k ≤ K) (w : Fin K → ℝ) {i : ℕ} (hi : i < k) :
    eg (fun c : Fin k => w (Fin.castLE h c)) i = eg w i := by
  simp only [eg, dif_pos hi, dif_pos (lt_of_lt_of_le hi h)]
  rfl

lemma eg_mom {k : ℕ} (f : ℕ → ℝ) {b : ℕ} (hb : b < k) : eg (fun c : Fin k => f c) b = f b := by
  simp only [eg, dif_pos hb]

/-- The input of instruction k of the program, read from the full array. -/
lemma tG_col {k : ℕ} (hk : k < tK T) (i : Fin n) :
    tG act dact dl η T Ws i ⟨k, hk⟩
      = (if tTr T k then Ops.linearT (1 / Real.sqrt n) (blk Ws (tMat T k))
            (fun j => tPhi act dact dl η T k (fun b : Fin k => tMo act dact dl η T Ws b)
              (fun c => tG act dact dl η T Ws j (Fin.castLE hk.le c)))
          else Ops.linear (1 / Real.sqrt n) (blk Ws (tMat T k))
            (fun j => tPhi act dact dl η T k (fun b : Fin k => tMo act dact dl η T Ws b)
              (fun c => tG act dact dl η T Ws j (Fin.castLE hk.le c)))) i := by
  unfold tG
  rw [gvarsT_col (tMat T) (tTr T) _ Ws hk i]
  have hx : xin (xM (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T))
      (gvarsT (tMat T) (tTr T) (xM (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T)) n k Ws) k
      = fun j => tPhi act dact dl η T k (fun b : Fin k => tMo act dact dl η T Ws b)
          (fun c => tG act dact dl η T Ws j (Fin.castLE hk.le c)) := by
    funext j
    rw [xin_xM_gvarsT (tMat T) (tTr T) Ws _ _ _ hk.le j, one_mul]
  rw [hx]

/-- (P1) The forward use at step t ≤ T: g^(fIdx t) = W_0 act(h1_t)/√n. -/
lemma tG_fIdx {t : ℕ} (htT : t ≤ T) (i : Fin n) :
    tRw act dact dl η T Ws i (fIdx T t)
      = (∑ j, blk Ws 0 i j * act (h1F act dact η T (tRw act dact dl η T Ws j) (tMo act dact dl η T Ws) t))
        * (1 / Real.sqrt n) := by
  have hk := fIdx_lt_tK T htT
  simp only [eg, dif_pos hk]
  rw [tG_col act dact dl η T Ws hk i, tTr_fIdx, tMat_fIdx]
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [tPhi_fIdx]
  congr 2
  exact h1F_congr2 _ _ _ _ t htT (fun i hi => eg_castLE _ _ (lt_of_lt_of_le hi (bS_le_fIdx t)))
    (fun b hb => eg_mom _ (lt_of_lt_of_le hb (bS_le_fIdx t)))

/-- (P2) The transposed use at step t < T: g^(bIdx t) = W_0ᵀ δh2_t/√n. -/
lemma tG_bIdx {t : ℕ} (htT : t < T) (i : Fin n) :
    tRw act dact dl η T Ws i (bIdx T t)
      = (∑ l, d2F act dact dl η T (tRw act dact dl η T Ws l) (tMo act dact dl η T Ws) t * blk Ws 0 l i)
        * (1 / Real.sqrt n) := by
  have hk := bIdx_lt_tK T htT.le
  simp only [eg, dif_pos hk]
  rw [tG_col act dact dl η T Ws hk i, tTr_bIdx T htT, tMat_bIdx T htT]
  simp only [if_true, Ops.linearT_apply]
  congr 1
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [tPhi_bIdx act dact dl η T htT]
  congr 1
  exact d2F_congr2 _ _ _ _ htT.le
    (fun i hi => eg_castLE _ _ (lt_of_le_of_lt hi (fIdx_lt_bIdx T t)))
    (fun b hb => eg_mom _ (lt_of_le_of_lt hb (outIdx_lt_bIdx T t)))

lemma idx_lt_tK {p t : ℕ} (hp : p < bsz T) (ht : t ≤ T) : 2 + (p + bsz T * t) < tK T := by
  have := Nat.mul_le_mul_left (bsz T) (show t + 1 ≤ T + 1 by omega)
  rw [Nat.mul_add, mul_one] at this
  unfold tK
  omega

lemma tMo_eq {b : ℕ} (hb : b < tK T) :
    tMo act dact dl η T Ws b = (∑ i, tPsi act dact dl η T b (fun c : Fin b => tMo act dact dl η T Ws c)
      (fun c => tG act dact dl η T Ws i (Fin.castLE hb.le c))) / n := by
  show momF _ _ b = _
  rw [momF_eq, dif_pos hb.le]

/-- (P3) The output moment f_t = ⟨v_t, act(h2_t)⟩_n (t ≤ T). -/
lemma tMo_out {t : ℕ} (htT : t ≤ T) :
    tMo act dact dl η T Ws (outIdx T t)
      = (∑ i, vF act dact dl η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) t
          * act (h2F act dact dl η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) t)) / n := by
  have hk : outIdx T t < tK T := idx_lt_tK T (by unfold bsz; omega) htT
  rw [tMo_eq act dact dl η T Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  unfold tPsi
  rw [posOf_outIdx, stepOf_outIdx, if_neg (by omega), if_pos ⟨by unfold outIdx; omega, rfl⟩]
  have h := h2F_congr2 (act := act) (dact := dact) (dl := dl) (η := η)
    (eg fun c : Fin (outIdx T t) => tG act dact dl η T Ws i (Fin.castLE hk.le c)) (tRw act dact dl η T Ws i)
    (eg fun c : Fin (outIdx T t) => tMo act dact dl η T Ws c) (tMo act dact dl η T Ws) t htT
    (fun j hj => eg_castLE _ _ (lt_of_le_of_lt hj (fIdx_lt_outIdx T t)))
    (fun b hb => eg_mom _ (hb.trans (fIdx_lt_outIdx T t)))
  rw [h.1, h.2]

/-- (P4) The moment ⟨act(h1_r), act(h1_t)⟩_n (r < t ≤ T). -/
lemma tMo_p {r t : ℕ} (hrt : r < t) (htT : t ≤ T) :
    tMo act dact dl η T Ws (pIdx T r t)
      = (∑ i, act (h1F act dact η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) r)
          * act (h1F act dact η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) t)) / n := by
  have hrT : r < T := lt_of_lt_of_le hrt htT
  have hk : pIdx T r t < tK T := idx_lt_tK T (by unfold bsz; omega) htT
  rw [tMo_eq act dact dl η T Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hp : posOf T (pIdx T r t) = r := posOf_eq T (by unfold bsz; omega)
  have hs : stepOf T (pIdx T r t) = t := stepOf_eq T (by unfold bsz; omega)
  unfold tPsi
  rw [hp, hs, if_pos ⟨by unfold pIdx; omega, hrT, hrt⟩]
  have hbt : bS T t ≤ pIdx T r t := by unfold bS pIdx; omega
  have hr := h1F_congr2 (act := act) (dact := dact) (η := η)
    (eg fun c : Fin (pIdx T r t) => tG act dact dl η T Ws i (Fin.castLE hk.le c)) (tRw act dact dl η T Ws i)
    (eg fun c : Fin (pIdx T r t) => tMo act dact dl η T Ws c) (tMo act dact dl η T Ws) r hrT.le
    (fun j hj => eg_castLE _ _ (lt_of_lt_of_le hj ((bS_le_bS hrt.le).trans hbt)))
    (fun b hb => eg_mom _ (lt_of_lt_of_le hb ((bS_le_bS hrt.le).trans hbt)))
  have ht := h1F_congr2 (act := act) (dact := dact) (η := η)
    (eg fun c : Fin (pIdx T r t) => tG act dact dl η T Ws i (Fin.castLE hk.le c)) (tRw act dact dl η T Ws i)
    (eg fun c : Fin (pIdx T r t) => tMo act dact dl η T Ws c) (tMo act dact dl η T Ws) t htT
    (fun j hj => eg_castLE _ _ (lt_of_lt_of_le hj hbt))
    (fun b hb => eg_mom _ (lt_of_lt_of_le hb hbt))
  rw [hr, ht]

/-- (P5) The moment ⟨δh2_r, δh2_t⟩_n (r < t ≤ T). -/
lemma tMo_q {r t : ℕ} (hrt : r < t) (htT : t ≤ T) :
    tMo act dact dl η T Ws (qIdx T r t)
      = (∑ i, d2F act dact dl η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) r
          * d2F act dact dl η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) t) / n := by
  have hrT : r < T := lt_of_lt_of_le hrt htT
  have hk : qIdx T r t < tK T := idx_lt_tK T (by unfold bsz; omega) htT
  rw [tMo_eq act dact dl η T Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hp : posOf T (qIdx T r t) = T + 2 + r := posOf_eq T (by unfold bsz; omega)
  have hs : stepOf T (qIdx T r t) = t := stepOf_eq T (by unfold bsz; omega)
  unfold tPsi
  rw [hp, hs, if_neg (by omega), if_neg (by omega),
    if_pos ⟨by unfold qIdx; omega, by omega, by omega, by omega⟩, show T + 2 + r - (T + 2) = r by omega]
  have hft : fIdx T t < qIdx T r t := by unfold fIdx qIdx; omega
  have hot : outIdx T t < qIdx T r t := by unfold outIdx qIdx; omega
  have hfr : fIdx T r < fIdx T t := fIdx_lt_fIdx T hrt
  have hor : outIdx T r < fIdx T t := outIdx_lt_fIdx hrt
  rw [d2F_congr2 (eg fun c : Fin (qIdx T r t) => tG act dact dl η T Ws i (Fin.castLE hk.le c))
      (tRw act dact dl η T Ws i) (eg fun c : Fin (qIdx T r t) => tMo act dact dl η T Ws c)
      (tMo act dact dl η T Ws) hrT.le
      (fun j hj => eg_castLE _ _ (lt_of_le_of_lt hj (hfr.trans hft)))
      (fun b hb => eg_mom _ (lt_of_le_of_lt hb (hor.trans hft))),
    d2F_congr2 (eg fun c : Fin (qIdx T r t) => tG act dact dl η T Ws i (Fin.castLE hk.le c))
      (tRw act dact dl η T Ws i) (eg fun c : Fin (qIdx T r t) => tMo act dact dl η T Ws c)
      (tMo act dact dl η T Ws) htT
      (fun j hj => eg_castLE _ _ (lt_of_le_of_lt hj hft))
      (fun b hb => eg_mom _ (lt_of_le_of_lt hb hot))]

end Prog

/-! ### T executed SGD steps -/

section Exec

variable (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ)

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

lemma tInv_zero : tInv act dact dl η T Ws 0 := by
  refine ⟨fun i => ?_, fun i => by simp [tState, vF], fun x i => by simp [tState], fun y j => by simp [tState]⟩
  rw [netH1_apply, h1F_zero]
  simp [tState, Fin.sum_univ_two]

variable {act dact dl η T Ws}

/-- What the network computes at step t, given the invariant. -/
lemma tInv_h2 {t : ℕ} (htT : t ≤ T) (hI : tInv act dact dl η T Ws t) (i : Fin n) :
    netH2 act (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1 ![1, 0] i
      = h2F act dact dl η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) t := by
  obtain ⟨h1, -, h3, -⟩ := hI
  rw [netH2_apply]
  simp_rw [h1]
  rw [h3, h2F_eq, ← tG_fIdx act dact dl η T Ws htT i]
  congr 2
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [tMo_p act dact dl η T Ws s.isLt htT]

lemma tInv_out {t : ℕ} (htT : t ≤ T) (hI : tInv act dact dl η T Ws t) :
    netOut act (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
        (tState act dact dl η T Ws t).2.2 ![1, 0] = tMo act dact dl η T Ws (outIdx T t) := by
  rw [netOut_apply, tMo_out act dact dl η T Ws htT, mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [hI.2.1 i, tInv_h2 htT hI i]

lemma tInv_delta2 {t : ℕ} (htT : t ≤ T) (hI : tInv act dact dl η T Ws t) (i : Fin n) :
    netDelta2 act dact dl (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
        (tState act dact dl η T Ws t).2.2 ![1, 0] i
      = d2F act dact dl η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) t := by
  unfold netDelta2 d2F
  rw [tInv_out htT hI, hI.2.1 i, tInv_h2 htT hI i]

lemma tInv_dx1 {t : ℕ} (htT : t < T) (hI : tInv act dact dl η T Ws t) (i : Fin n) :
    netDx1 act dact dl (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
        (tState act dact dl η T Ws t).2.2 ![1, 0] i
      = tRw act dact dl η T Ws i (bIdx T t) - η * ∑ s : Fin t, tMo act dact dl η T Ws (qIdx T s t)
          * act (h1F act dact η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) s) := by
  rw [netDx1_apply]
  simp_rw [tInv_delta2 htT.le hI]
  rw [hI.2.2.2, tG_bIdx act dact dl η T Ws htT i]
  congr 2
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [tMo_q act dact dl η T Ws s.isLt htT.le]

/-- One executed step preserves the invariant. -/
theorem tInv_succ {t : ℕ} (htT : t < T) (hI : tInv act dact dl η T Ws t) : tInv act dact dl η T Ws (t + 1) := by
  have hr := inv_sqrt_mul_inv_sqrt n
  refine ⟨fun i => ?_, fun i => ?_, fun x i => ?_, fun y j => ?_⟩
  · have hn := n_ne_zero_of i
    show netH1 (netStepU act dact dl η (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
      (tState act dact dl η T Ws t).2.2 ![1, 0]) ![1, 0] i = _
    have h0 : netH1 (tState act dact dl η T Ws t).1 ![1, 0] i = (tState act dact dl η T Ws t).1 i 0 := by
      simp [netH1_apply, Fin.sum_univ_two]
    rw [h1F_succ, ← hI.1 i, ← tInv_dx1 htT hI i]
    simp only [netH1_apply, netStepU, netGradU, Fin.sum_univ_two, h0]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one]
    rw [← h0]
    field_simp
    ring
  · have hn := n_ne_zero_of i
    show netStepV act dl η (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
      (tState act dact dl η T Ws t).2.2 ![1, 0] i = _
    unfold netStepV netGradV
    rw [hI.2.1 i, tInv_out htT.le hI, tInv_h2 htT.le hI i]
    unfold vF
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.coe_castSucc, Fin.val_last]
    field_simp
    ring
  · have hn := n_ne_zero_of i
    show (∑ j, netStepW act dact dl η (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
      (tState act dact dl η T Ws t).2.2 ![1, 0] i j * x j) * (1 / Real.sqrt n) = _
    unfold netStepW netGradW
    simp_rw [tInv_delta2 htT.le hI i, hI.1]
    have hsplit : (∑ j, ((tState act dact dl η T Ws t).2.1 i j - η * n * (1 / (n : ℝ)
          * d2F act dact dl η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) t
          * act (h1F act dact η T (tRw act dact dl η T Ws j) (tMo act dact dl η T Ws) t) * (1 / Real.sqrt n))) * x j)
        = (∑ j, (tState act dact dl η T Ws t).2.1 i j * x j)
          - (η * n * (1 / (n : ℝ)) * d2F act dact dl η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) t
              * (1 / Real.sqrt n)) * ∑ j, act (h1F act dact η T (tRw act dact dl η T Ws j) (tMo act dact dl η T Ws) t)
                * x j := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [hsplit, sub_mul, hI.2.2.1 x i, Fin.sum_univ_castSucc]
    simp only [Fin.coe_castSucc, Fin.val_last]
    set S := ∑ j, act (h1F act dact η T (tRw act dact dl η T Ws j) (tMo act dact dl η T Ws) t) * x j
    set D := d2F act dact dl η T (tRw act dact dl η T Ws i) (tMo act dact dl η T Ws) t
    have hn1 : (n : ℝ) * (1 / (n : ℝ)) = 1 := by field_simp
    linear_combination (-(η * D * S * (1 / Real.sqrt n * (1 / Real.sqrt n)))) * hn1 + (-(η * D * S)) * hr
  · have hn := n_ne_zero_of j
    show (∑ l, y l * netStepW act dact dl η (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
      (tState act dact dl η T Ws t).2.2 ![1, 0] l j) * (1 / Real.sqrt n) = _
    unfold netStepW netGradW
    simp_rw [tInv_delta2 htT.le hI, hI.1]
    have hsplit : (∑ l, y l * ((tState act dact dl η T Ws t).2.1 l j - η * n * (1 / (n : ℝ)
          * d2F act dact dl η T (tRw act dact dl η T Ws l) (tMo act dact dl η T Ws) t
          * act (h1F act dact η T (tRw act dact dl η T Ws j) (tMo act dact dl η T Ws) t) * (1 / Real.sqrt n))))
        = (∑ l, y l * (tState act dact dl η T Ws t).2.1 l j)
          - (η * n * (1 / (n : ℝ)) * act (h1F act dact η T (tRw act dact dl η T Ws j) (tMo act dact dl η T Ws) t)
              * (1 / Real.sqrt n)) * ∑ l, d2F act dact dl η T (tRw act dact dl η T Ws l) (tMo act dact dl η T Ws) t
                * y l := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun l _ => by ring
    rw [hsplit, sub_mul, hI.2.2.2 y j, Fin.sum_univ_castSucc]
    simp only [Fin.coe_castSucc, Fin.val_last]
    set S := ∑ l, d2F act dact dl η T (tRw act dact dl η T Ws l) (tMo act dact dl η T Ws) t * y l
    set A := act (h1F act dact η T (tRw act dact dl η T Ws j) (tMo act dact dl η T Ws) t)
    have hn1 : (n : ℝ) * (1 / (n : ℝ)) = 1 := by field_simp
    linear_combination (-(η * A * S * (1 / Real.sqrt n * (1 / Real.sqrt n)))) * hn1 + (-(η * A * S)) * hr

theorem tInv_all : ∀ t ≤ T, tInv act dact dl η T Ws t
  | 0, _ => tInv_zero act dact dl η T Ws
  | t + 1, h => tInv_succ (Nat.lt_of_succ_le h) (tInv_all t (Nat.le_of_succ_le h))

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
  have hI := tInv_all (act := act) (dact := dact) (dl := dl) (η := η) (Ws := Ws) t htT
  exact ⟨tInv_out htT hI, hI.1, tInv_h2 htT hI, hI.2.1⟩

end Exec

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
