/- The batch Muon program's G-vars and moments in terms of the row functions (`Rows.lean`): the forward and
   transposed uses of W, the output, ⟨x_r, x_p⟩ and ⟨δ_r, δ_p⟩ moments. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.MuonBatch.Rows
import TensorEngine.Proofs.Programs.General.X.MlpTExec

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

section Prog

variable (C : Cfg) (μ : ℝ) (ks : ℕ) (nz : ℝ → ℝ) (act dact dl : ℝ → ℝ) (η lam : ℝ) {n : ℕ}
  (Ws : Idx (C.lay.tK + 1) n → ℝ)

lemma S_le_nb : C.lay.S ≤ C.lay.nb := by
  show C.T * C.B ≤ C.T * C.B + C.B
  omega

lemma muPhi_fIdx (t : ℕ) (m u : Fin (C.lay.fIdx t) → ℝ) :
    muPhi C μ ks nz act dact dl η lam (C.lay.fIdx t) m u
      = act (h1B C μ ks nz act dact η lam (eg u) (eg m) t) := by
  unfold muPhi
  rw [if_pos ⟨C.lay.e_le_fIdx t, C.lay.posOf_fIdx t⟩, C.lay.stepOf_fIdx]

lemma muPhi_bIdx {t : ℕ} (ht : t < C.lay.S) (m u : Fin (C.lay.bIdx t) → ℝ) :
    muPhi C μ ks nz act dact dl η lam (C.lay.bIdx t) m u
      = d2B C μ ks nz act dact dl η lam (eg u) (eg m) t := by
  unfold muPhi
  rw [if_neg (by rw [C.lay.posOf_bIdx]; omega),
    if_pos ⟨C.lay.e_le_bIdx t, C.lay.posOf_bIdx t, by rw [C.lay.stepOf_bIdx]; exact ht⟩, C.lay.stepOf_bIdx]

/-- The input of instruction k of the program, read from the full array. -/
lemma muG_col {k : ℕ} (hk : k < C.lay.tK) (i : Fin n) :
    muG C μ ks nz act dact dl η lam Ws i ⟨k, hk⟩
      = (if C.lay.tTr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (C.lay.tMat k))
            (fun j => muPhi C μ ks nz act dact dl η lam k (fun b : Fin k => muMo C μ ks nz act dact dl η lam Ws b)
              (fun c => muG C μ ks nz act dact dl η lam Ws j (Fin.castLE hk.le c)))
          else Ops.linear (1 / Real.sqrt n) (blk Ws (C.lay.tMat k))
            (fun j => muPhi C μ ks nz act dact dl η lam k (fun b : Fin k => muMo C μ ks nz act dact dl η lam Ws b)
              (fun c => muG C μ ks nz act dact dl η lam Ws j (Fin.castLE hk.le c)))) i := by
  unfold muG
  rw [gvarsT_col C.lay.tMat C.lay.tTr _ Ws hk i]
  have hx : xin (muX C μ ks nz act dact dl η lam)
      (gvarsT C.lay.tMat C.lay.tTr (muX C μ ks nz act dact dl η lam) n k Ws) k
      = fun j => muPhi C μ ks nz act dact dl η lam k (fun b : Fin k => muMo C μ ks nz act dact dl η lam Ws b)
          (fun c => muG C μ ks nz act dact dl η lam Ws j (Fin.castLE hk.le c)) := by
    funext j
    rw [xin_xM_gvarsT C.lay.tMat C.lay.tTr Ws _ _ _ hk.le j, one_mul]
  rw [hx]

/-- The forward use at column t < nb: g^(fIdx t) = W_0 act(h1_t)/√n. -/
lemma muG_fIdx {t : ℕ} (ht : t < C.lay.nb) (i : Fin n) :
    muRw C μ ks nz act dact dl η lam Ws i (C.lay.fIdx t)
      = (∑ j, blk Ws 0 i j * act (h1B C μ ks nz act dact η lam (muRw C μ ks nz act dact dl η lam Ws j)
          (muMo C μ ks nz act dact dl η lam Ws) t)) * (1 / Real.sqrt n) := by
  have hk := C.lay.fIdx_lt_tK ht
  simp only [eg, dif_pos hk]
  rw [muG_col C μ ks nz act dact dl η lam Ws hk i, C.lay.tTr_fIdx, C.lay.tMat_fIdx]
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [muPhi_fIdx]
  congr 2
  exact h1B_congr2 _ _ _ _ t ht (fun i hi => eg_castLE _ _ (lt_of_lt_of_le hi (C.lay.bS_le_fIdx t)))
    (fun b hb => eg_mom _ (lt_of_lt_of_le hb (C.lay.bS_le_fIdx t)))

/-- The transposed use at column t < S: g^(bIdx t) = W_0ᵀ δh2_t/√n. -/
lemma muG_bIdx {t : ℕ} (ht : t < C.lay.S) (i : Fin n) :
    muRw C μ ks nz act dact dl η lam Ws i (C.lay.bIdx t)
      = (∑ l, d2B C μ ks nz act dact dl η lam (muRw C μ ks nz act dact dl η lam Ws l)
          (muMo C μ ks nz act dact dl η lam Ws) t * blk Ws 0 l i) * (1 / Real.sqrt n) := by
  have htn : t < C.lay.nb := lt_of_lt_of_le ht (S_le_nb C)
  have hk := C.lay.bIdx_lt_tK htn
  simp only [eg, dif_pos hk]
  rw [muG_col C μ ks nz act dact dl η lam Ws hk i, C.lay.tTr_bIdx ht, C.lay.tMat_bIdx ht]
  simp only [if_true, Ops.linearT_apply]
  congr 1
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [muPhi_bIdx C μ ks nz act dact dl η lam ht]
  congr 1
  exact d2B_congr2 _ _ _ _ htn
    (fun i hi => eg_castLE _ _ (lt_of_le_of_lt hi (C.lay.fIdx_lt_bIdx t)))
    (fun b hb => eg_mom _ (lt_of_le_of_lt hb (C.lay.outIdx_lt_bIdx t)))

lemma muMo_eq {b : ℕ} (hb : b < C.lay.tK) :
    muMo C μ ks nz act dact dl η lam Ws b
      = (∑ i, muPsi C μ ks nz act dact dl η lam b (fun c : Fin b => muMo C μ ks nz act dact dl η lam Ws c)
          (fun c => muG C μ ks nz act dact dl η lam Ws i (Fin.castLE hb.le c))) / n := by
  show momF _ _ b = _
  rw [momF_eq, dif_pos hb.le]

/-- The output moment f_t = ⟨v, act(h2_t)⟩_n (t < nb). -/
lemma muMo_out {t : ℕ} (ht : t < C.lay.nb) :
    muMo C μ ks nz act dact dl η lam Ws (C.lay.outIdx t)
      = (∑ i, vB C μ ks nz act dact dl η lam (muRw C μ ks nz act dact dl η lam Ws i)
            (muMo C μ ks nz act dact dl η lam Ws) t
          * act (h2B C μ ks nz act dact dl η lam (muRw C μ ks nz act dact dl η lam Ws i)
            (muMo C μ ks nz act dact dl η lam Ws) t)) / n := by
  have hk : C.lay.outIdx t < C.lay.tK := C.lay.idx_lt_tK (by unfold Lay.bsz; omega) ht
  rw [muMo_eq C μ ks nz act dact dl η lam Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  unfold muPsi
  rw [C.lay.posOf_outIdx, C.lay.stepOf_outIdx, if_neg (by omega),
    if_pos ⟨C.lay.e_le_outIdx t, rfl⟩]
  have h := h2B_congr2 (C := C) (μ := μ) (ks := ks) (nz := nz) (act := act) (dact := dact) (dl := dl) (η := η)
    (lam := lam)
    (eg fun c : Fin (C.lay.outIdx t) => muG C μ ks nz act dact dl η lam Ws i (Fin.castLE hk.le c))
    (muRw C μ ks nz act dact dl η lam Ws i)
    (eg fun c : Fin (C.lay.outIdx t) => muMo C μ ks nz act dact dl η lam Ws c) (muMo C μ ks nz act dact dl η lam Ws)
    t ht
    (fun j hj => eg_castLE _ _ (lt_of_le_of_lt hj (C.lay.fIdx_lt_outIdx t)))
    (fun b hb => eg_mom _ (hb.trans (C.lay.fIdx_lt_outIdx t)))
  rw [h.1, h.2]

/-- The moment ⟨act(h1_r), act(h1_t)⟩_n (r ≤ t < nb, r < S). -/
lemma muMo_p {r t : ℕ} (hrt : r ≤ t) (hrS : r < C.lay.S) (ht : t < C.lay.nb) :
    muMo C μ ks nz act dact dl η lam Ws (C.lay.pIdx r t)
      = (∑ i, act (h1B C μ ks nz act dact η lam (muRw C μ ks nz act dact dl η lam Ws i)
            (muMo C μ ks nz act dact dl η lam Ws) r)
          * act (h1B C μ ks nz act dact η lam (muRw C μ ks nz act dact dl η lam Ws i)
            (muMo C μ ks nz act dact dl η lam Ws) t)) / n := by
  have hk : C.lay.pIdx r t < C.lay.tK := C.lay.idx_lt_tK (pos_lt_bsz hrS) ht
  rw [muMo_eq C μ ks nz act dact dl η lam Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hp : C.lay.posOf (C.lay.pIdx r t) = r := C.lay.posOf_eq (pos_lt_bsz hrS)
  have hs : C.lay.stepOf (C.lay.pIdx r t) = t := C.lay.stepOf_eq (pos_lt_bsz hrS)
  unfold muPsi
  rw [hp, hs, if_pos ⟨C.lay.e_le_pIdx r t, hrS, hrt⟩]
  have hbt : C.lay.bS t ≤ C.lay.pIdx r t := by unfold Lay.bS Lay.pIdx; omega
  have hr := h1B_congr2 (C := C) (μ := μ) (ks := ks) (nz := nz) (act := act) (dact := dact) (η := η) (lam := lam)
    (eg fun c : Fin (C.lay.pIdx r t) => muG C μ ks nz act dact dl η lam Ws i (Fin.castLE hk.le c))
    (muRw C μ ks nz act dact dl η lam Ws i)
    (eg fun c : Fin (C.lay.pIdx r t) => muMo C μ ks nz act dact dl η lam Ws c) (muMo C μ ks nz act dact dl η lam Ws)
    r (lt_of_le_of_lt hrt ht)
    (fun j hj => eg_castLE _ _ (lt_of_lt_of_le hj ((C.lay.bS_le_bS hrt).trans hbt)))
    (fun b hb => eg_mom _ (lt_of_lt_of_le hb ((C.lay.bS_le_bS hrt).trans hbt)))
  have ht' := h1B_congr2 (C := C) (μ := μ) (ks := ks) (nz := nz) (act := act) (dact := dact) (η := η) (lam := lam)
    (eg fun c : Fin (C.lay.pIdx r t) => muG C μ ks nz act dact dl η lam Ws i (Fin.castLE hk.le c))
    (muRw C μ ks nz act dact dl η lam Ws i)
    (eg fun c : Fin (C.lay.pIdx r t) => muMo C μ ks nz act dact dl η lam Ws c) (muMo C μ ks nz act dact dl η lam Ws)
    t ht
    (fun j hj => eg_castLE _ _ (lt_of_lt_of_le hj hbt))
    (fun b hb => eg_mom _ (lt_of_lt_of_le hb hbt))
  rw [hr, ht']

/-- The moment ⟨δh2_r, δh2_t⟩_n (r ≤ t < nb, r < S). -/
lemma muMo_q {r t : ℕ} (hrt : r ≤ t) (hrS : r < C.lay.S) (ht : t < C.lay.nb) :
    muMo C μ ks nz act dact dl η lam Ws (C.lay.qIdx r t)
      = (∑ i, d2B C μ ks nz act dact dl η lam (muRw C μ ks nz act dact dl η lam Ws i)
            (muMo C μ ks nz act dact dl η lam Ws) r
          * d2B C μ ks nz act dact dl η lam (muRw C μ ks nz act dact dl η lam Ws i)
            (muMo C μ ks nz act dact dl η lam Ws) t) / n := by
  have hk : C.lay.qIdx r t < C.lay.tK := C.lay.idx_lt_tK (pos2_lt_bsz hrS) ht
  rw [muMo_eq C μ ks nz act dact dl η lam Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hp : C.lay.posOf (C.lay.qIdx r t) = C.lay.S + 2 + r := C.lay.posOf_eq (pos2_lt_bsz hrS)
  have hs : C.lay.stepOf (C.lay.qIdx r t) = t := C.lay.stepOf_eq (pos2_lt_bsz hrS)
  unfold muPsi
  rw [hp, hs, if_neg (by omega), if_neg (by omega),
    if_pos ⟨C.lay.e_le_qIdx r t, by omega, by omega, by omega⟩,
    show C.lay.S + 2 + r - (C.lay.S + 2) = r by omega]
  have hft : C.lay.fIdx t < C.lay.qIdx r t := by unfold Lay.fIdx Lay.qIdx; omega
  have hot : C.lay.outIdx t < C.lay.qIdx r t := by unfold Lay.outIdx Lay.qIdx; omega
  have hfr : C.lay.fIdx r ≤ C.lay.fIdx t := C.lay.fIdx_le_fIdx hrt
  have hor : C.lay.outIdx r ≤ C.lay.outIdx t := by
    unfold Lay.outIdx; have := Nat.mul_le_mul_left C.lay.bsz hrt; omega
  rw [d2B_congr2 (eg fun c : Fin (C.lay.qIdx r t) => muG C μ ks nz act dact dl η lam Ws i (Fin.castLE hk.le c))
      (muRw C μ ks nz act dact dl η lam Ws i)
      (eg fun c : Fin (C.lay.qIdx r t) => muMo C μ ks nz act dact dl η lam Ws c)
      (muMo C μ ks nz act dact dl η lam Ws) (lt_of_le_of_lt hrt ht)
      (fun j hj => eg_castLE _ _ (lt_of_le_of_lt hj (lt_of_le_of_lt hfr hft)))
      (fun b hb => eg_mom _ (lt_of_le_of_lt hb (lt_of_le_of_lt hor hot))),
    d2B_congr2 (eg fun c : Fin (C.lay.qIdx r t) => muG C μ ks nz act dact dl η lam Ws i (Fin.castLE hk.le c))
      (muRw C μ ks nz act dact dl η lam Ws i)
      (eg fun c : Fin (C.lay.qIdx r t) => muMo C μ ks nz act dact dl η lam Ws c)
      (muMo C μ ks nz act dact dl η lam Ws) ht
      (fun j hj => eg_castLE _ _ (lt_of_le_of_lt hj hft))
      (fun b hb => eg_mom _ (lt_of_le_of_lt hb hot))]

end Prog

end TensorEngine.Programs.GenX.MuonBatch
