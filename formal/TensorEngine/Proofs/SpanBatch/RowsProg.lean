import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.SpanBatch.Rows
import TensorEngine.Proofs.Programs.General.X.MlpTExec

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.SpanBatch

open MuonBatch

section Prog

variable (C : Cfg) (dec : ℕ → ℝ) (K : Core C.B) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam : ℝ) {n : ℕ}
  (Ws : Idx (C.lay.tK + 1) n → ℝ)

lemma phi_fIdx (t : ℕ) (m u : Fin (C.lay.fIdx t) → ℝ) :
    phi C dec K act dact dl η lam (C.lay.fIdx t) m u
      = act (h1 C dec K act dact η lam (eg u) (eg m) t) := by
  unfold phi
  rw [if_pos ⟨C.lay.e_le_fIdx t, C.lay.posOf_fIdx t⟩, C.lay.stepOf_fIdx]

lemma phi_bIdx {t : ℕ} (ht : t < C.lay.S) (m u : Fin (C.lay.bIdx t) → ℝ) :
    phi C dec K act dact dl η lam (C.lay.bIdx t) m u
      = delta C dec K act dact dl η lam (eg u) (eg m) t := by
  unfold phi
  rw [if_neg (by rw [C.lay.posOf_bIdx]; omega),
    if_pos ⟨C.lay.e_le_bIdx t, C.lay.posOf_bIdx t, by rw [C.lay.stepOf_bIdx]; exact ht⟩, C.lay.stepOf_bIdx]

variable (hK : Causal C K)

/-- The input of instruction k of the program, read from the full array. -/
lemma rows_col {k : ℕ} (hk : k < C.lay.tK) (i : Fin n) :
    rows C dec K act dact dl η lam Ws i ⟨k, hk⟩
      = (if C.lay.tTr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (C.lay.tMat k))
            (fun j => phi C dec K act dact dl η lam k (fun b : Fin k => moments C dec K act dact dl η lam Ws b)
              (fun c => rows C dec K act dact dl η lam Ws j (Fin.castLE hk.le c)))
          else Ops.linear (1 / Real.sqrt n) (blk Ws (C.lay.tMat k))
            (fun j => phi C dec K act dact dl η lam k (fun b : Fin k => moments C dec K act dact dl η lam Ws b)
              (fun c => rows C dec K act dact dl η lam Ws j (Fin.castLE hk.le c)))) i := by
  unfold rows
  rw [gvarsT_col C.lay.tMat C.lay.tTr _ Ws hk i]
  have hx : xin (input C dec K act dact dl η lam)
      (gvarsT C.lay.tMat C.lay.tTr (input C dec K act dact dl η lam) n k Ws) k
      = fun j => phi C dec K act dact dl η lam k (fun b : Fin k => moments C dec K act dact dl η lam Ws b)
          (fun c => rows C dec K act dact dl η lam Ws j (Fin.castLE hk.le c)) := by
    funext j
    rw [xin_xM_gvarsT C.lay.tMat C.lay.tTr Ws _ _ _ hk.le j, one_mul]
  rw [hx]

include hK in
/-- The forward use at column t < nb: g^(fIdx t) = W_0 act(h1_t)/√n. -/
lemma rows_fIdx {t : ℕ} (ht : t < C.lay.nb) (i : Fin n) :
    row C dec K act dact dl η lam Ws i (C.lay.fIdx t)
      = (∑ j, blk Ws 0 i j * act (h1 C dec K act dact η lam (row C dec K act dact dl η lam Ws j)
          (moments C dec K act dact dl η lam Ws) t)) * (1 / Real.sqrt n) := by
  have hk := C.lay.fIdx_lt_tK ht
  simp only [eg, dif_pos hk]
  rw [rows_col C dec K act dact dl η lam Ws hk i, C.lay.tTr_fIdx, C.lay.tMat_fIdx]
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [phi_fIdx]
  congr 2
  exact h1_congr hK _ _ _ _ t ht (fun i hi => eg_castLE _ _ (lt_of_lt_of_le hi (C.lay.bS_le_fIdx t)))
    (fun b hb => eg_mom _ (lt_of_lt_of_le hb (C.lay.bS_le_fIdx t)))

include hK in
/-- The transposed use at column t < S: g^(bIdx t) = W_0ᵀ δh2_t/√n. -/
lemma rows_bIdx {t : ℕ} (ht : t < C.lay.S) (i : Fin n) :
    row C dec K act dact dl η lam Ws i (C.lay.bIdx t)
      = (∑ l, delta C dec K act dact dl η lam (row C dec K act dact dl η lam Ws l)
          (moments C dec K act dact dl η lam Ws) t * blk Ws 0 l i) * (1 / Real.sqrt n) := by
  have htn : t < C.lay.nb := lt_of_lt_of_le ht (S_le_nb C)
  have hk := C.lay.bIdx_lt_tK htn
  simp only [eg, dif_pos hk]
  rw [rows_col C dec K act dact dl η lam Ws hk i, C.lay.tTr_bIdx ht, C.lay.tMat_bIdx ht]
  simp only [if_true, Ops.linearT_apply]
  congr 1
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [phi_bIdx C dec K act dact dl η lam ht]
  congr 1
  exact delta_congr hK _ _ _ _ htn
    (fun i hi => eg_castLE _ _ (lt_of_le_of_lt hi (C.lay.fIdx_lt_bIdx t)))
    (fun b hb => eg_mom _ (lt_of_le_of_lt hb (C.lay.outIdx_lt_bIdx t)))

lemma moments_eq {b : ℕ} (hb : b < C.lay.tK) :
    moments C dec K act dact dl η lam Ws b
      = (∑ i, psi C dec K act dact dl η lam b (fun c : Fin b => moments C dec K act dact dl η lam Ws c)
          (fun c => rows C dec K act dact dl η lam Ws i (Fin.castLE hb.le c))) / n := by
  show momF _ _ b = _
  rw [momF_eq, dif_pos hb.le]

include hK in
/-- The output moment f_t = ⟨v, act(h2_t)⟩_n (t < nb). -/
lemma moments_out {t : ℕ} (ht : t < C.lay.nb) :
    moments C dec K act dact dl η lam Ws (C.lay.outIdx t)
      = (∑ i, readout C dec K act dact dl η lam (row C dec K act dact dl η lam Ws i)
            (moments C dec K act dact dl η lam Ws) t
          * act (h2 C dec K act dact dl η lam (row C dec K act dact dl η lam Ws i)
            (moments C dec K act dact dl η lam Ws) t)) / n := by
  have hk : C.lay.outIdx t < C.lay.tK := C.lay.idx_lt_tK (by unfold Lay.bsz; omega) ht
  rw [moments_eq C dec K act dact dl η lam Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  unfold psi
  rw [C.lay.posOf_outIdx, C.lay.stepOf_outIdx, if_neg (by omega),
    if_pos ⟨C.lay.e_le_outIdx t, rfl⟩]
  have h := h2_congr (C := C) (c := dec) (K := K) (act := act) (dact := dact) (dl := dl) (η := η)
    (lam := lam) hK
    (eg fun c : Fin (C.lay.outIdx t) => rows C dec K act dact dl η lam Ws i (Fin.castLE hk.le c))
    (row C dec K act dact dl η lam Ws i)
    (eg fun c : Fin (C.lay.outIdx t) => moments C dec K act dact dl η lam Ws c) (moments C dec K act dact dl η lam Ws)
    t ht
    (fun j hj => eg_castLE _ _ (lt_of_le_of_lt hj (C.lay.fIdx_lt_outIdx t)))
    (fun b hb => eg_mom _ (hb.trans (C.lay.fIdx_lt_outIdx t)))
  rw [h.1, h.2]

include hK in
/-- The moment ⟨act(h1_r), act(h1_t)⟩_n (r ≤ t < nb, r < S). -/
lemma moments_p {r t : ℕ} (hrt : r ≤ t) (hrS : r < C.lay.S) (ht : t < C.lay.nb) :
    moments C dec K act dact dl η lam Ws (C.lay.pIdx r t)
      = (∑ i, act (h1 C dec K act dact η lam (row C dec K act dact dl η lam Ws i)
            (moments C dec K act dact dl η lam Ws) r)
          * act (h1 C dec K act dact η lam (row C dec K act dact dl η lam Ws i)
            (moments C dec K act dact dl η lam Ws) t)) / n := by
  have hk : C.lay.pIdx r t < C.lay.tK := C.lay.idx_lt_tK (pos_lt_bsz hrS) ht
  rw [moments_eq C dec K act dact dl η lam Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hp : C.lay.posOf (C.lay.pIdx r t) = r := C.lay.posOf_eq (pos_lt_bsz hrS)
  have hs : C.lay.stepOf (C.lay.pIdx r t) = t := C.lay.stepOf_eq (pos_lt_bsz hrS)
  unfold psi
  rw [hp, hs, if_pos ⟨C.lay.e_le_pIdx r t, hrS, hrt⟩]
  have hbt : C.lay.bS t ≤ C.lay.pIdx r t := by unfold Lay.bS Lay.pIdx; omega
  have hr := h1_congr (C := C) (c := dec) (K := K) (act := act) (dact := dact) (η := η) (lam := lam) hK
    (eg fun c : Fin (C.lay.pIdx r t) => rows C dec K act dact dl η lam Ws i (Fin.castLE hk.le c))
    (row C dec K act dact dl η lam Ws i)
    (eg fun c : Fin (C.lay.pIdx r t) => moments C dec K act dact dl η lam Ws c) (moments C dec K act dact dl η lam Ws)
    r (lt_of_le_of_lt hrt ht)
    (fun j hj => eg_castLE _ _ (lt_of_lt_of_le hj ((C.lay.bS_le_bS hrt).trans hbt)))
    (fun b hb => eg_mom _ (lt_of_lt_of_le hb ((C.lay.bS_le_bS hrt).trans hbt)))
  have ht' := h1_congr (C := C) (c := dec) (K := K) (act := act) (dact := dact) (η := η) (lam := lam) hK
    (eg fun c : Fin (C.lay.pIdx r t) => rows C dec K act dact dl η lam Ws i (Fin.castLE hk.le c))
    (row C dec K act dact dl η lam Ws i)
    (eg fun c : Fin (C.lay.pIdx r t) => moments C dec K act dact dl η lam Ws c) (moments C dec K act dact dl η lam Ws)
    t ht
    (fun j hj => eg_castLE _ _ (lt_of_lt_of_le hj hbt))
    (fun b hb => eg_mom _ (lt_of_lt_of_le hb hbt))
  rw [hr, ht']

include hK in
/-- The moment ⟨δh2_r, δh2_t⟩_n (r ≤ t < nb, r < S). -/
lemma moments_q {r t : ℕ} (hrt : r ≤ t) (hrS : r < C.lay.S) (ht : t < C.lay.nb) :
    moments C dec K act dact dl η lam Ws (C.lay.qIdx r t)
      = (∑ i, delta C dec K act dact dl η lam (row C dec K act dact dl η lam Ws i)
            (moments C dec K act dact dl η lam Ws) r
          * delta C dec K act dact dl η lam (row C dec K act dact dl η lam Ws i)
            (moments C dec K act dact dl η lam Ws) t) / n := by
  have hk : C.lay.qIdx r t < C.lay.tK := C.lay.idx_lt_tK (pos2_lt_bsz hrS) ht
  rw [moments_eq C dec K act dact dl η lam Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hp : C.lay.posOf (C.lay.qIdx r t) = C.lay.S + 2 + r := C.lay.posOf_eq (pos2_lt_bsz hrS)
  have hs : C.lay.stepOf (C.lay.qIdx r t) = t := C.lay.stepOf_eq (pos2_lt_bsz hrS)
  unfold psi
  rw [hp, hs, if_neg (by omega), if_neg (by omega),
    if_pos ⟨C.lay.e_le_qIdx r t, by omega, by omega, by omega⟩,
    show C.lay.S + 2 + r - (C.lay.S + 2) = r by omega]
  have hft : C.lay.fIdx t < C.lay.qIdx r t := by unfold Lay.fIdx Lay.qIdx; omega
  have hot : C.lay.outIdx t < C.lay.qIdx r t := by unfold Lay.outIdx Lay.qIdx; omega
  have hfr : C.lay.fIdx r ≤ C.lay.fIdx t := C.lay.fIdx_le_fIdx hrt
  have hor : C.lay.outIdx r ≤ C.lay.outIdx t := by
    unfold Lay.outIdx; have := Nat.mul_le_mul_left C.lay.bsz hrt; omega
  rw [delta_congr hK (eg fun c : Fin (C.lay.qIdx r t) => rows C dec K act dact dl η lam Ws i (Fin.castLE hk.le c))
      (row C dec K act dact dl η lam Ws i)
      (eg fun c : Fin (C.lay.qIdx r t) => moments C dec K act dact dl η lam Ws c)
      (moments C dec K act dact dl η lam Ws) (lt_of_le_of_lt hrt ht)
      (fun j hj => eg_castLE _ _ (lt_of_le_of_lt hj (lt_of_le_of_lt hfr hft)))
      (fun b hb => eg_mom _ (lt_of_le_of_lt hb (lt_of_le_of_lt hor hot))),
    delta_congr hK (eg fun c : Fin (C.lay.qIdx r t) => rows C dec K act dact dl η lam Ws i (Fin.castLE hk.le c))
      (row C dec K act dact dl η lam Ws i)
      (eg fun c : Fin (C.lay.qIdx r t) => moments C dec K act dact dl η lam Ws c)
      (moments C dec K act dact dl η lam Ws) ht
      (fun j hj => eg_castLE _ _ (lt_of_le_of_lt hj hft))
      (fun b hb => eg_mom _ (lt_of_le_of_lt hb hot))]

include hK in
/-- The two mixed Gram blocks are averaged after the output moment of the later column. -/
lemma moments_mix (right : Bool) {r t : ℕ} (hrt : r ≤ t) (hrS : r < C.lay.S) (ht : t < C.lay.nb) :
    moments C dec K act dact dl η lam Ws (C.lay.mixIdx right r t)
      = (∑ i, if right then
          act (h1 C dec K act dact η lam (row C dec K act dact dl η lam Ws i) (moments C dec K act dact dl η lam Ws) r)
            * delta C dec K act dact dl η lam (row C dec K act dact dl η lam Ws i) (moments C dec K act dact dl η lam Ws) t
        else
          delta C dec K act dact dl η lam (row C dec K act dact dl η lam Ws i) (moments C dec K act dact dl η lam Ws) r
            * act (h1 C dec K act dact η lam (row C dec K act dact dl η lam Ws i) (moments C dec K act dact dl η lam Ws) t)
        ) / n := by
  let k := C.lay.mixIdx right r t
  have hp := C.lay.mixPos_lt_bsz right hrS
  have hk : k < C.lay.tK := C.lay.idx_lt_tK hp ht
  change moments C dec K act dact dl η lam Ws k = _
  rw [moments_eq C dec K act dact dl η lam Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hpos : C.lay.posOf k = C.lay.mixPos right r := C.lay.posOf_eq hp
  have hstep : C.lay.stepOf k = t := C.lay.stepOf_eq hp
  have he : C.lay.e ≤ k := by unfold k Lay.mixIdx; omega
  have hot : C.lay.outIdx t < k := by
    unfold k Lay.mixIdx Lay.mixPos Lay.outIdx
    cases right <;> simp <;> omega
  let u := eg fun c : Fin k => rows C dec K act dact dl η lam Ws i (Fin.castLE hk.le c)
  let m := eg fun c : Fin k => moments C dec K act dact dl η lam Ws c
  let U := row C dec K act dact dl η lam Ws i
  let M := moments C dec K act dact dl η lam Ws
  have hq (q : ℕ) (hqt : q ≤ t) : h1 C dec K act dact η lam u m q = h1 C dec K act dact η lam U M q := by
    have hlt : C.lay.bS q < k := ((C.lay.bS_le_bS hqt).trans ((C.lay.bS_le_fIdx t).trans
      (C.lay.fIdx_lt_outIdx t).le)).trans_lt hot
    exact h1_congr hK u U m M q (hqt.trans_lt ht)
      (fun j hj => eg_castLE _ _ (hj.trans hlt)) (fun j hj => eg_mom _ (hj.trans hlt))
  have hd (q : ℕ) (hqt : q ≤ t) :
      delta C dec K act dact dl η lam u m q = delta C dec K act dact dl η lam U M q := by
    have hf := (C.lay.fIdx_le_fIdx hqt).trans_lt ((C.lay.fIdx_lt_outIdx t).trans hot)
    have ho : C.lay.outIdx q < k := by
      have h := Nat.mul_le_mul_left C.lay.bsz hqt
      unfold Lay.outIdx at *
      omega
    exact delta_congr hK u U m M (hqt.trans_lt ht)
      (fun j hj => eg_castLE _ _ (hj.trans_lt hf)) (fun j hj => eg_mom _ (hj.trans_lt ho))
  change psi C dec K act dact dl η lam k _ _ = _
  cases right
  · have hh : C.lay.posOf k = 2 * C.lay.S + 3 + r := by simpa [Lay.mixPos] using hpos
    simp only [psi, hh, hstep, if_neg (show ¬ (C.lay.e ≤ k ∧ 2 * C.lay.S + 3 + r < C.lay.S ∧
        2 * C.lay.S + 3 + r ≤ t) by omega)]
    rw [if_neg (by omega), if_neg (by omega), if_pos ⟨he, by omega, by omega, by omega⟩]
    rw [show 2 * C.lay.S + 3 + r - (2 * C.lay.S + 3) = r by omega]
    exact congrArg₂ (· * ·) (hd r hrt) (congrArg act (hq t le_rfl))
  · have hh : C.lay.posOf k = 3 * C.lay.S + 3 + r := by
      simp only [Lay.mixPos, if_true] at hpos
      omega
    simp only [psi, hh, hstep, if_neg (show ¬ (C.lay.e ≤ k ∧ 3 * C.lay.S + 3 + r < C.lay.S ∧
        3 * C.lay.S + 3 + r ≤ t) by omega)]
    rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos ⟨he, by omega, by omega, by omega⟩]
    rw [show 3 * C.lay.S + 3 + r - (3 * C.lay.S + 3) = r by omega]
    exact congrArg₂ (· * ·) (congrArg act (hq r hrt)) (hd t le_rfl)

end Prog

end TensorEngine.Programs.GenX.SpanBatch
