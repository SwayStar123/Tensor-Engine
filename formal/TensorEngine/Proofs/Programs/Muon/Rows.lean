/- The row functions of the Muon program (`Defs.lean`): equations, and that each reads only the G-vars and
   moments of earlier stages (congruence), and the program's G-vars and moments in terms of them. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MlpTExec
import TensorEngine.Proofs.Programs.Muon.Defs

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.Muon

section RowFns

variable {T : ℕ} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact dl : ℝ → ℝ} {η lam : ℝ}

lemma h1M_zero (u m : ℕ → ℝ) : h1M T μ ks nz act dact η lam u m 0 = u 0 := by rw [h1M]

lemma h1M_succ (u m : ℕ → ℝ) (t : ℕ) :
    h1M T μ ks nz act dact η lam u m (t + 1) = h1M T μ ks nz act dact η lam u m t
      - η * (u (bIdx T t) - lam * ∑ w : Fin t, ∑ r : Fin (w + 1),
          (∑ s : Fin (w + 1), core T μ ks nz m w s r * m (qIdx T s t)) * act (h1M T μ ks nz act dact η lam u m r))
        * dact (h1M T μ ks nz act dact η lam u m t) := by
  rw [h1M]

lemma h2M_eq (u m : ℕ → ℝ) (t : ℕ) :
    h2M T μ ks nz act dact dl η lam u m t = u (fIdx T t) - lam * ∑ w : Fin t, ∑ s : Fin (w + 1),
      (∑ r : Fin (w + 1), core T μ ks nz m w s r * m (pIdx T r t)) * d2M T μ ks nz act dact dl η lam u m s := by
  rw [h2M]
  rfl

lemma lt_bS {p q w : ℕ} (hp : p < bsz T) (hq : q ≤ w) : 2 + (p + bsz T * q) < bS T (w + 1) := by
  have := Nat.mul_le_mul_left (bsz T) hq
  unfold bS
  rw [Nat.mul_succ]
  omega

/-- The core of step w ≤ T reads the moments below the start of block w + 1 only. -/
lemma core_congr (m m' : ℕ → ℝ) {w : ℕ} (hw : w ≤ T) (h : ∀ b < bS T (w + 1), m b = m' b) :
    core T μ ks nz m w = core T μ ks nz m' w := by
  have hgx : gx T m w = gx T m' w := by
    ext r s
    simp only [gx, Matrix.of_apply]
    exact h _ (lt_bS (by unfold bsz; omega) (by omega))
  have hgd : gd T m w = gd T m' w := by
    ext r s
    simp only [gd, Matrix.of_apply]
    unfold qIdx
    rw [show T + 2 + min (r : ℕ) s + bsz T * max (r : ℕ) s = (T + 2 + min (r : ℕ) s) + bsz T * max (r : ℕ) s
      from rfl]
    exact h _ (lt_bS (by unfold bsz; omega) (by omega))
  unfold core
  rw [hgx, hgd]

lemma h1M_congr2 (u u' m m' : ℕ → ℝ) :
    ∀ t ≤ T, (∀ i < bS T t, u i = u' i) → (∀ b < bS T t, m b = m' b) →
      h1M T μ ks nz act dact η lam u m t = h1M T μ ks nz act dact η lam u' m' t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro htT hu hm
  cases t with
  | zero => rw [h1M_zero, h1M_zero]; exact hu 0 (by unfold bS; omega)
  | succ t =>
      have hu' : ∀ i < bS T t, u i = u' i := fun i hi => hu i (lt_of_lt_of_le hi (bS_le_bS (Nat.le_succ t)))
      have hm' : ∀ b < bS T t, m b = m' b := fun b hb => hm b (lt_of_lt_of_le hb (bS_le_bS (Nat.le_succ t)))
      have hr : ∀ r : ℕ, r < t → h1M T μ ks nz act dact η lam u m r = h1M T μ ks nz act dact η lam u' m' r :=
        fun r hr => ih r (by omega) (by omega)
          (fun i hi => hu i (lt_of_lt_of_le hi (bS_le_bS (by omega))))
          (fun b hb => hm b (lt_of_lt_of_le hb (bS_le_bS (by omega))))
      have hsum : (∑ w : Fin t, ∑ r : Fin (w + 1),
            (∑ s : Fin (w + 1), core T μ ks nz m w s r * m (qIdx T s t)) * act (h1M T μ ks nz act dact η lam u m r))
          = ∑ w : Fin t, ∑ r : Fin (w + 1),
            (∑ s : Fin (w + 1), core T μ ks nz m' w s r * m' (qIdx T s t))
              * act (h1M T μ ks nz act dact η lam u' m' r) := by
        refine Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun r _ => ?_
        have hw := w.isLt
        have hc : core T μ ks nz m w = core T μ ks nz m' w :=
          core_congr m m' (by omega) fun b hb => hm b (lt_of_lt_of_le hb (bS_le_bS (by omega)))
        rw [hc, hr r (by have := r.isLt; omega)]
        congr 1
        refine Finset.sum_congr rfl fun s _ => ?_
        rw [hm _ ((qIdx_lt_bIdx (by have := s.isLt; omega)).trans (bIdx_lt_bS (Nat.lt_succ_self t)))]
      rw [h1M_succ, h1M_succ, ih t (Nat.lt_succ_self t) (by omega) hu' hm', hsum,
        hu _ (bIdx_lt_bS (Nat.lt_succ_self t))]

lemma h2M_congr2 (u u' m m' : ℕ → ℝ) :
    ∀ t ≤ T, (∀ i ≤ fIdx T t, u i = u' i) → (∀ b < fIdx T t, m b = m' b) →
      h2M T μ ks nz act dact dl η lam u m t = h2M T μ ks nz act dact dl η lam u' m' t ∧
        vM T μ ks nz act dact dl η lam u m t = vM T μ ks nz act dact dl η lam u' m' t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro htT hu hm
  have ih' : ∀ r < t, h2M T μ ks nz act dact dl η lam u m r = h2M T μ ks nz act dact dl η lam u' m' r ∧
      vM T μ ks nz act dact dl η lam u m r = vM T μ ks nz act dact dl η lam u' m' r := fun r hr =>
    ih r hr (by omega) (fun i hi => hu i (hi.trans (fIdx_lt_fIdx T hr).le))
      (fun b hb => hm b (hb.trans (fIdx_lt_fIdx T hr)))
  have h1 : u 1 = u' 1 := hu 1 (one_lt_fIdx T t).le
  have hv : vM T μ ks nz act dact dl η lam u m t = vM T μ ks nz act dact dl η lam u' m' t := by
    unfold vM
    rw [h1]
    congr 2
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [(ih' s s.isLt).1, hm _ (outIdx_lt_fIdx s.isLt)]
  refine ⟨?_, hv⟩
  rw [h2M_eq, h2M_eq, hu _ le_rfl]
  congr 2
  refine Finset.sum_congr rfl fun w _ => Finset.sum_congr rfl fun s _ => ?_
  have hw := w.isLt
  have hs := s.isLt
  have hc : core T μ ks nz m w = core T μ ks nz m' w :=
    core_congr m m' (by omega) fun b hb => hm b (lt_of_lt_of_le hb ((bS_le_bS (by omega)).trans (bS_le_fIdx t)))
  have hd : d2M T μ ks nz act dact dl η lam u m s = d2M T μ ks nz act dact dl η lam u' m' s := by
    unfold d2M
    rw [hm _ (outIdx_lt_fIdx (by omega)), (ih' s (by omega)).1, (ih' s (by omega)).2]
  rw [hc, hd]
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [hm _ (pIdx_lt_fIdx (by have := r.isLt; omega))]

lemma d2M_congr2 (u u' m m' : ℕ → ℝ) {t : ℕ} (htT : t ≤ T) (hu : ∀ i ≤ fIdx T t, u i = u' i)
    (hm : ∀ b ≤ outIdx T t, m b = m' b) :
    d2M T μ ks nz act dact dl η lam u m t = d2M T μ ks nz act dact dl η lam u' m' t := by
  have h := h2M_congr2 (T := T) (μ := μ) (ks := ks) (nz := nz) (act := act) (dact := dact) (dl := dl) (η := η)
    (lam := lam) u u' m m' t htT hu (fun b hb => hm b (hb.trans (fIdx_lt_outIdx T t)).le)
  unfold d2M
  rw [hm _ le_rfl, h.1, h.2]

end RowFns

/-! ### The program's G-vars and moments in terms of the row functions -/

section Prog

variable (T : ℕ) (μ : ℝ) (ks : ℕ) (nz : ℝ → ℝ) (act dact dl : ℝ → ℝ) (η lam : ℝ) {n : ℕ}
  (Ws : Idx (tK T + 1) n → ℝ)

lemma muPhi_fIdx (t : ℕ) (m u : Fin (fIdx T t) → ℝ) :
    muPhi T μ ks nz act dact dl η lam (fIdx T t) m u = act (h1M T μ ks nz act dact η lam (eg u) (eg m) t) := by
  unfold muPhi
  rw [if_pos ⟨two_le_fIdx T t, posOf_fIdx T t⟩, stepOf_fIdx]

lemma muPhi_bIdx {t : ℕ} (ht : t < T) (m u : Fin (bIdx T t) → ℝ) :
    muPhi T μ ks nz act dact dl η lam (bIdx T t) m u = d2M T μ ks nz act dact dl η lam (eg u) (eg m) t := by
  unfold muPhi
  rw [if_neg (by rw [posOf_bIdx]; omega), if_pos ⟨two_le_bIdx T t, posOf_bIdx T t, by rw [stepOf_bIdx]; exact ht⟩,
    stepOf_bIdx]

/-- The input of instruction k of the program, read from the full array. -/
lemma muG_col {k : ℕ} (hk : k < tK T) (i : Fin n) :
    muG T μ ks nz act dact dl η lam Ws i ⟨k, hk⟩
      = (if tTr T k then Ops.linearT (1 / Real.sqrt n) (blk Ws (tMat T k))
            (fun j => muPhi T μ ks nz act dact dl η lam k (fun b : Fin k => muMo T μ ks nz act dact dl η lam Ws b)
              (fun c => muG T μ ks nz act dact dl η lam Ws j (Fin.castLE hk.le c)))
          else Ops.linear (1 / Real.sqrt n) (blk Ws (tMat T k))
            (fun j => muPhi T μ ks nz act dact dl η lam k (fun b : Fin k => muMo T μ ks nz act dact dl η lam Ws b)
              (fun c => muG T μ ks nz act dact dl η lam Ws j (Fin.castLE hk.le c)))) i := by
  unfold muG
  rw [gvarsT_col (tMat T) (tTr T) _ Ws hk i]
  have hx : xin (muX T μ ks nz act dact dl η lam)
      (gvarsT (tMat T) (tTr T) (muX T μ ks nz act dact dl η lam) n k Ws) k
      = fun j => muPhi T μ ks nz act dact dl η lam k (fun b : Fin k => muMo T μ ks nz act dact dl η lam Ws b)
          (fun c => muG T μ ks nz act dact dl η lam Ws j (Fin.castLE hk.le c)) := by
    funext j
    rw [xin_xM_gvarsT (tMat T) (tTr T) Ws _ _ _ hk.le j, one_mul]
  rw [hx]

/-- The forward use at step t ≤ T: g^(fIdx t) = W_0 act(h1_t)/√n. -/
lemma muG_fIdx {t : ℕ} (htT : t ≤ T) (i : Fin n) :
    muRw T μ ks nz act dact dl η lam Ws i (fIdx T t)
      = (∑ j, blk Ws 0 i j * act (h1M T μ ks nz act dact η lam (muRw T μ ks nz act dact dl η lam Ws j)
          (muMo T μ ks nz act dact dl η lam Ws) t)) * (1 / Real.sqrt n) := by
  have hk := fIdx_lt_tK T htT
  simp only [eg, dif_pos hk]
  rw [muG_col T μ ks nz act dact dl η lam Ws hk i, tTr_fIdx, tMat_fIdx]
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [muPhi_fIdx]
  congr 2
  exact h1M_congr2 _ _ _ _ t htT (fun i hi => eg_castLE _ _ (lt_of_lt_of_le hi (bS_le_fIdx t)))
    (fun b hb => eg_mom _ (lt_of_lt_of_le hb (bS_le_fIdx t)))

/-- The transposed use at step t < T: g^(bIdx t) = W_0ᵀ δh2_t/√n. -/
lemma muG_bIdx {t : ℕ} (htT : t < T) (i : Fin n) :
    muRw T μ ks nz act dact dl η lam Ws i (bIdx T t)
      = (∑ l, d2M T μ ks nz act dact dl η lam (muRw T μ ks nz act dact dl η lam Ws l)
          (muMo T μ ks nz act dact dl η lam Ws) t * blk Ws 0 l i) * (1 / Real.sqrt n) := by
  have hk := bIdx_lt_tK T htT.le
  simp only [eg, dif_pos hk]
  rw [muG_col T μ ks nz act dact dl η lam Ws hk i, tTr_bIdx T htT, tMat_bIdx T htT]
  simp only [if_true, Ops.linearT_apply]
  congr 1
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [muPhi_bIdx T μ ks nz act dact dl η lam htT]
  congr 1
  exact d2M_congr2 _ _ _ _ htT.le
    (fun i hi => eg_castLE _ _ (lt_of_le_of_lt hi (fIdx_lt_bIdx T t)))
    (fun b hb => eg_mom _ (lt_of_le_of_lt hb (outIdx_lt_bIdx T t)))

lemma muMo_eq {b : ℕ} (hb : b < tK T) :
    muMo T μ ks nz act dact dl η lam Ws b
      = (∑ i, muPsi T μ ks nz act dact dl η lam b (fun c : Fin b => muMo T μ ks nz act dact dl η lam Ws c)
          (fun c => muG T μ ks nz act dact dl η lam Ws i (Fin.castLE hb.le c))) / n := by
  show momF _ _ b = _
  rw [momF_eq, dif_pos hb.le]

/-- The output moment f_t = ⟨v_t, act(h2_t)⟩_n (t ≤ T). -/
lemma muMo_out {t : ℕ} (htT : t ≤ T) :
    muMo T μ ks nz act dact dl η lam Ws (outIdx T t)
      = (∑ i, vM T μ ks nz act dact dl η lam (muRw T μ ks nz act dact dl η lam Ws i)
            (muMo T μ ks nz act dact dl η lam Ws) t
          * act (h2M T μ ks nz act dact dl η lam (muRw T μ ks nz act dact dl η lam Ws i)
            (muMo T μ ks nz act dact dl η lam Ws) t)) / n := by
  have hk : outIdx T t < tK T := idx_lt_tK T (by unfold bsz; omega) htT
  rw [muMo_eq T μ ks nz act dact dl η lam Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  unfold muPsi
  rw [posOf_outIdx, stepOf_outIdx, if_neg (by omega), if_pos ⟨by unfold outIdx; omega, rfl⟩]
  have h := h2M_congr2 (T := T) (μ := μ) (ks := ks) (nz := nz) (act := act) (dact := dact) (dl := dl) (η := η)
    (lam := lam)
    (eg fun c : Fin (outIdx T t) => muG T μ ks nz act dact dl η lam Ws i (Fin.castLE hk.le c))
    (muRw T μ ks nz act dact dl η lam Ws i)
    (eg fun c : Fin (outIdx T t) => muMo T μ ks nz act dact dl η lam Ws c) (muMo T μ ks nz act dact dl η lam Ws)
    t htT
    (fun j hj => eg_castLE _ _ (lt_of_le_of_lt hj (fIdx_lt_outIdx T t)))
    (fun b hb => eg_mom _ (hb.trans (fIdx_lt_outIdx T t)))
  rw [h.1, h.2]

/-- The moment ⟨act(h1_r), act(h1_t)⟩_n (r ≤ t ≤ T, r < T). -/
lemma muMo_p {r t : ℕ} (hrt : r ≤ t) (hrT : r < T) (htT : t ≤ T) :
    muMo T μ ks nz act dact dl η lam Ws (pIdx T r t)
      = (∑ i, act (h1M T μ ks nz act dact η lam (muRw T μ ks nz act dact dl η lam Ws i)
            (muMo T μ ks nz act dact dl η lam Ws) r)
          * act (h1M T μ ks nz act dact η lam (muRw T μ ks nz act dact dl η lam Ws i)
            (muMo T μ ks nz act dact dl η lam Ws) t)) / n := by
  have hk : pIdx T r t < tK T := idx_lt_tK T (by unfold bsz; omega) htT
  rw [muMo_eq T μ ks nz act dact dl η lam Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hp : posOf T (pIdx T r t) = r := posOf_eq T (by unfold bsz; omega)
  have hs : stepOf T (pIdx T r t) = t := stepOf_eq T (by unfold bsz; omega)
  unfold muPsi
  rw [hp, hs, if_pos ⟨by unfold pIdx; omega, hrT, hrt⟩]
  have hbt : bS T t ≤ pIdx T r t := by unfold bS pIdx; omega
  have hr := h1M_congr2 (T := T) (μ := μ) (ks := ks) (nz := nz) (act := act) (dact := dact) (η := η) (lam := lam)
    (eg fun c : Fin (pIdx T r t) => muG T μ ks nz act dact dl η lam Ws i (Fin.castLE hk.le c))
    (muRw T μ ks nz act dact dl η lam Ws i)
    (eg fun c : Fin (pIdx T r t) => muMo T μ ks nz act dact dl η lam Ws c) (muMo T μ ks nz act dact dl η lam Ws)
    r hrT.le
    (fun j hj => eg_castLE _ _ (lt_of_lt_of_le hj ((bS_le_bS hrt).trans hbt)))
    (fun b hb => eg_mom _ (lt_of_lt_of_le hb ((bS_le_bS hrt).trans hbt)))
  have ht := h1M_congr2 (T := T) (μ := μ) (ks := ks) (nz := nz) (act := act) (dact := dact) (η := η) (lam := lam)
    (eg fun c : Fin (pIdx T r t) => muG T μ ks nz act dact dl η lam Ws i (Fin.castLE hk.le c))
    (muRw T μ ks nz act dact dl η lam Ws i)
    (eg fun c : Fin (pIdx T r t) => muMo T μ ks nz act dact dl η lam Ws c) (muMo T μ ks nz act dact dl η lam Ws)
    t htT
    (fun j hj => eg_castLE _ _ (lt_of_lt_of_le hj hbt))
    (fun b hb => eg_mom _ (lt_of_lt_of_le hb hbt))
  rw [hr, ht]

/-- The moment ⟨δh2_r, δh2_t⟩_n (r ≤ t ≤ T, r < T). -/
lemma muMo_q {r t : ℕ} (hrt : r ≤ t) (hrT : r < T) (htT : t ≤ T) :
    muMo T μ ks nz act dact dl η lam Ws (qIdx T r t)
      = (∑ i, d2M T μ ks nz act dact dl η lam (muRw T μ ks nz act dact dl η lam Ws i)
            (muMo T μ ks nz act dact dl η lam Ws) r
          * d2M T μ ks nz act dact dl η lam (muRw T μ ks nz act dact dl η lam Ws i)
            (muMo T μ ks nz act dact dl η lam Ws) t) / n := by
  have hk : qIdx T r t < tK T := idx_lt_tK T (by unfold bsz; omega) htT
  rw [muMo_eq T μ ks nz act dact dl η lam Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hp : posOf T (qIdx T r t) = T + 2 + r := posOf_eq T (by unfold bsz; omega)
  have hs : stepOf T (qIdx T r t) = t := stepOf_eq T (by unfold bsz; omega)
  unfold muPsi
  rw [hp, hs, if_neg (by omega), if_neg (by omega),
    if_pos ⟨by unfold qIdx; omega, by omega, by omega, by omega⟩, show T + 2 + r - (T + 2) = r by omega]
  have hft : fIdx T t < qIdx T r t := by unfold fIdx qIdx; omega
  have hot : outIdx T t < qIdx T r t := by unfold outIdx qIdx; omega
  have hfr : fIdx T r ≤ fIdx T t := by
    rcases hrt.lt_or_eq with h | h
    · exact (fIdx_lt_fIdx T h).le
    · rw [h]
  have hor : outIdx T r ≤ outIdx T t := by
    rcases hrt.lt_or_eq with h | h
    · exact (lt_trans (outIdx_lt_fIdx h) (fIdx_lt_outIdx T t)).le
    · rw [h]
  rw [d2M_congr2 (eg fun c : Fin (qIdx T r t) => muG T μ ks nz act dact dl η lam Ws i (Fin.castLE hk.le c))
      (muRw T μ ks nz act dact dl η lam Ws i)
      (eg fun c : Fin (qIdx T r t) => muMo T μ ks nz act dact dl η lam Ws c)
      (muMo T μ ks nz act dact dl η lam Ws) hrT.le
      (fun j hj => eg_castLE _ _ (lt_of_le_of_lt hj (lt_of_le_of_lt hfr hft)))
      (fun b hb => eg_mom _ (lt_of_le_of_lt hb (lt_of_le_of_lt hor hot))),
    d2M_congr2 (eg fun c : Fin (qIdx T r t) => muG T μ ks nz act dact dl η lam Ws i (Fin.castLE hk.le c))
      (muRw T μ ks nz act dact dl η lam Ws i)
      (eg fun c : Fin (qIdx T r t) => muMo T μ ks nz act dact dl η lam Ws c)
      (muMo T μ ks nz act dact dl η lam Ws) htT
      (fun j hj => eg_castLE _ _ (lt_of_le_of_lt hj hft))
      (fun b hb => eg_mom _ (lt_of_le_of_lt hb hot))]

end Prog

end TensorEngine.Programs.GenX.Muon
