/- The program's G-vars and moments, read off the executed ops: at the forward / transposed use of block l at step t the
   G-var is the executed `Ops.linear` / `Ops.linearT` of the initial matrix W_l on the input's row values (the rows
   are the full rows, not the truncated ones the program sees: `val_congr`), and the moments are the Gram averages. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MlpNet
import TensorEngine.Proofs.ResidualLimit.Prog
import TensorEngine.Proofs.ResidualLimit.RowsCongr

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.ResNet

open TensorEngine.Programs.GenX

section Dec

variable {L T : ℕ}

lemma rMat_iF {l : ℕ} (t : ℕ) (hl : l < L) : rMat L T (iF L T l t) = ⟨l, by omega⟩ := by
  apply Fin.ext
  simp [rMat, useBlk, dec_iF t hl, Nat.min_eq_left hl.le]

lemma rMat_iB {l : ℕ} (t : ℕ) (hl : l < L) : rMat L T (iB L T l t) = ⟨l, by omega⟩ := by
  apply Fin.ext
  simp [rMat, useBlk, dec_iB t hl, Nat.min_eq_left hl.le]

lemma rTr_iF {l : ℕ} (t : ℕ) (hl : l < L) : rTr L T (iF L T l t) = false := by
  simp [rTr, dec_iF t hl]

lemma rTr_iB {l : ℕ} (t : ℕ) (hl : l < L) : rTr L T (iB L T l t) = true := by
  simp [rTr, dec_iB t hl]

lemma rSig_ge {k : ℕ} (s0 σv : ℝ) (h : 2 ≤ k) : rSig s0 σv k = 1 := by
  unfold rSig; rw [if_neg (by omega), if_neg (by omega)]

lemma two_le_iF (l t : ℕ) : 2 ≤ iF L T l t := by unfold iF; omega
lemma two_le_iB (l t : ℕ) : 2 ≤ iB L T l t := by unfold iB; omega
lemma two_le_iO (t : ℕ) : 2 ≤ iO L T t := by unfold iO; omega
lemma two_le_iP (l r t : ℕ) : 2 ≤ iP L T l r t := by unfold iP; omega
lemma two_le_iQ (l r t : ℕ) : 2 ≤ iQ L T l r t := by unfold iQ; omega

lemma step_le_iP (l r t : ℕ) : 2 + bz L T * t ≤ iP L T l r t := by unfold iP; omega
lemma step_le_iQ (l r t : ℕ) : 2 + bz L T * t ≤ iQ L T l r t := by unfold iQ; omega

lemma iF_lt_tK {l : ℕ} (hl : l < L) {t : ℕ} (ht : t ≤ T) : iF L T l t < tK L T := by
  have := iF_lt_step (L := L) (T := T) hl t
  have h2 := mulB_mono (L := L) (T := T) (Nat.add_le_add_right ht 1)
  unfold tK; omega

lemma iB_lt_tK {l : ℕ} (hl : l < L) {t : ℕ} (ht : t ≤ T) : iB L T l t < tK L T := by
  have := iB_lt_step (L := L) (T := T) hl t
  have h2 := mulB_mono (L := L) (T := T) (Nat.add_le_add_right ht 1)
  unfold tK; omega

lemma iO_lt_tK {t : ℕ} (ht : t ≤ T) : iO L T t < tK L T := by
  have := iO_lt_step (L := L) (T := T) t
  have h2 := mulB_mono (L := L) (T := T) (Nat.add_le_add_right ht 1)
  unfold tK; omega

lemma iP_lt_tK {l r : ℕ} (hl : l < L) (hr : r < T) {t : ℕ} (ht : t ≤ T) : iP L T l r t < tK L T := by
  have := iP_lt_step (L := L) (T := T) hl hr t
  have h2 := mulB_mono (L := L) (T := T) (Nat.add_le_add_right ht 1)
  unfold tK; omega

lemma iQ_lt_tK {l r : ℕ} (hl : l < L) (hr : r < T) {t : ℕ} (ht : t ≤ T) : iQ L T l r t < tK L T := by
  have := iQ_lt_step (L := L) (T := T) hl (show r < T + 1 by omega) t
  have h2 := mulB_mono (L := L) (T := T) (Nat.add_le_add_right ht 1)
  unfold tK; omega

end Dec

lemma eg_castLE' {k K : ℕ} (h : k ≤ K) (w : Fin K → ℝ) {i : ℕ} (hi : i < k) :
    eg (fun c : Fin k => w (Fin.castLE h c)) i = eg w i := by
  simp only [eg, dif_pos hi, dif_pos (lt_of_lt_of_le hi h)]
  rfl

lemma eg_mom' {k : ℕ} (f : ℕ → ℝ) {b : ℕ} (hb : b < k) : eg (fun c : Fin k => f c) b = f b := by
  simp only [eg, dif_pos hb]

section Prog

variable (act dact dl : ℝ → ℝ) (c ηu ηW ηv s0 σv : ℝ) (L T : ℕ) {n : ℕ} (Ws : Idx (L + 3) n → ℝ)

/-- The G-vars of the training program at width n. -/
abbrev rG : Fin n → Fin (tK L T) → ℝ :=
  GenX.gvarsT (rMat L T) (rTr L T) (GenX.xM (rSig s0 σv) (rPhi act dact dl c ηu ηW ηv L T) (rPsi act dact dl c ηu ηW ηv L T))
    n (tK L T) Ws

/-- Its empirical moments, by index. -/
abbrev rMo : ℕ → ℝ := fun b => GenX.momF (rPsi act dact dl c ηu ηW ηv L T) (rG act dact dl c ηu ηW ηv s0 σv L T Ws) b

/-- A row of the full array, by index. -/
abbrev rRw (j : Fin n) : ℕ → ℝ := eg (rG act dact dl c ηu ηW ηv s0 σv L T Ws j)

local notation "VAL" => val act dact dl c ηu ηW ηv L T
local notation "RW" => rRw act dact dl c ηu ηW ηv s0 σv L T Ws
local notation "MO" => rMo act dact dl c ηu ηW ηv s0 σv L T Ws

/-- The input of instruction k < K read from the full array, as in `tG_col`. -/
lemma rG_col {k : ℕ} (hk : k < tK L T) (i : Fin n) :
    rG act dact dl c ηu ηW ηv s0 σv L T Ws i ⟨k, hk⟩
      = (if rTr L T k then Ops.linearT (1 / Real.sqrt n) (blk Ws (rMat L T k))
            (fun j => rSig s0 σv k * rPhi act dact dl c ηu ηW ηv L T k
              (fun b : Fin k => MO b) (fun q => rG act dact dl c ηu ηW ηv s0 σv L T Ws j (Fin.castLE hk.le q)))
          else Ops.linear (1 / Real.sqrt n) (blk Ws (rMat L T k))
            (fun j => rSig s0 σv k * rPhi act dact dl c ηu ηW ηv L T k
              (fun b : Fin k => MO b) (fun q => rG act dact dl c ηu ηW ηv s0 σv L T Ws j (Fin.castLE hk.le q)))) i := by
  unfold rG
  rw [GenX.gvarsT_col (rMat L T) (rTr L T) _ Ws hk i]
  have hx : GenX.xin (GenX.xM (rSig s0 σv) (rPhi act dact dl c ηu ηW ηv L T) (rPsi act dact dl c ηu ηW ηv L T))
      (GenX.gvarsT (rMat L T) (rTr L T) (GenX.xM (rSig s0 σv) (rPhi act dact dl c ηu ηW ηv L T)
        (rPsi act dact dl c ηu ηW ηv L T)) n k Ws) k
      = fun j => rSig s0 σv k * rPhi act dact dl c ηu ηW ηv L T k
          (fun b : Fin k => MO b)
          (fun q => rG act dact dl c ηu ηW ηv s0 σv L T Ws j (Fin.castLE hk.le q)) := by
    funext j
    exact GenX.xin_xM_gvarsT (rMat L T) (rTr L T) Ws _ _ _ hk.le j
  rw [hx]

lemma rMo_eq {b : ℕ} (hb : b < tK L T) :
    MO b = (∑ i, rPsi act dact dl c ηu ηW ηv L T b (fun q : Fin b => MO q)
      (fun q => rG act dact dl c ηu ηW ηv s0 σv L T Ws i (Fin.castLE hb.le q))) / n := by
  show GenX.momF _ _ b = _
  rw [GenX.momF_eq, dif_pos hb.le]

/-- The initial hidden matrices as the network's weights: W_l = the program's matrix l (l < L). -/
def rW0 : ℕ → Fin n → Fin n → ℝ := fun l => blk Ws ⟨min l L, by omega⟩

lemma rW0_eq {l : ℕ} (hl : l < L) : rW0 L Ws l = blk Ws ⟨l, by omega⟩ := by
  have : (⟨min l L, by omega⟩ : Fin (L + 3)) = ⟨l, by omega⟩ := Fin.ext (Nat.min_eq_left hl.le)
  unfold rW0
  rw [this]

/-- (P1) The forward use of block l at step t: g = W_l act(x_l^t)/√n. -/
lemma rG_iF {l : ℕ} (hl : l < L) {t : ℕ} (ht : t ≤ T) (i : Fin n) :
    RW i (iF L T l t) = (∑ j, rW0 L Ws l i j * act (VAL (RW j) MO t l)) * (1 / Real.sqrt n) := by
  have hk := iF_lt_tK hl ht
  simp only [eg, dif_pos hk]
  rw [rG_col act dact dl c ηu ηW ηv s0 σv L T Ws hk i, rTr_iF t hl, rMat_iF t hl]
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply]
  congr 1
  rw [rW0_eq L Ws hl]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [rSig_ge s0 σv (two_le_iF l t), one_mul]
  have hphi : rPhi act dact dl c ηu ηW ηv L T (iF L T l t) (fun b : Fin (iF L T l t) => MO b)
      (fun q => rG act dact dl c ηu ηW ηv s0 σv L T Ws j (Fin.castLE hk.le q))
      = act (VAL (eg fun q : Fin (iF L T l t) => rG act dact dl c ηu ηW ηv s0 σv L T Ws j (Fin.castLE hk.le q))
        (eg fun b : Fin (iF L T l t) => MO b) t l) := by
    simp only [rPhi, dec_iF t hl]
  rw [hphi, val_congr (act := act) (dact := dact) (dl := dl) (c := c) (ηu := ηu) (ηW := ηW) (ηv := ηv)
    (eg fun q : Fin (iF L T l t) => rG act dact dl c ηu ηW ηv s0 σv L T Ws j (Fin.castLE hk.le q)) (RW j)
    (eg fun b : Fin (iF L T l t) => MO b) MO t ht l (by omega) (iF L T l t)
    (by rw [need_X hl.le]; exact iS_le_iF t)
    (fun q hq => eg_castLE' hk.le _ hq) (fun b hb => eg_mom' _ hb)]

/-- (P2) The transposed use of block l at step t: b = W_lᵀ δ_(l+1)^t/√n. -/
lemma rG_iB {l : ℕ} (hl : l < L) {t : ℕ} (ht : t ≤ T) (j : Fin n) :
    RW j (iB L T l t) = (∑ i, VAL (RW i) MO t (2 * L + 2 - (l + 1)) * rW0 L Ws l i j) * (1 / Real.sqrt n) := by
  have hk := iB_lt_tK hl ht
  simp only [eg, dif_pos hk]
  rw [rG_col act dact dl c ηu ηW ηv s0 σv L T Ws hk j, rTr_iB t hl, rMat_iB t hl]
  simp only [if_true, Ops.linearT_apply]
  congr 1
  rw [rW0_eq L Ws hl]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [rSig_ge s0 σv (two_le_iB l t), one_mul]
  have hphi : rPhi act dact dl c ηu ηW ηv L T (iB L T l t) (fun b : Fin (iB L T l t) => MO b)
      (fun q => rG act dact dl c ηu ηW ηv s0 σv L T Ws i (Fin.castLE hk.le q))
      = VAL (eg fun q : Fin (iB L T l t) => rG act dact dl c ηu ηW ηv s0 σv L T Ws i (Fin.castLE hk.le q))
        (eg fun b : Fin (iB L T l t) => MO b) t (2 * L + 2 - (l + 1)) := by
    simp only [rPhi, dec_iB t hl]
  rw [hphi, val_congr (act := act) (dact := dact) (dl := dl) (c := c) (ηu := ηu) (ηW := ηW) (ηv := ηv)
    (eg fun q : Fin (iB L T l t) => rG act dact dl c ηu ηW ηv s0 σv L T Ws i (Fin.castLE hk.le q)) (RW i)
    (eg fun b : Fin (iB L T l t) => MO b) MO t ht (2 * L + 2 - (l + 1)) (by omega) (iB L T l t)
    (by
      rw [need_D (by omega), show 2 * L + 2 - (2 * L + 2 - (l + 1)) = l + 1 by omega]
      have h1 := iQ_ge (L := L) (T := T) (l := l) (r := 0) hl t
      have h2 := iQ_le_iB (L := L) (T := T) (l := l) (r := 0) (Nat.zero_le T) t
      omega)
    (fun q hq => eg_castLE' hk.le _ hq) (fun b hb => eg_mom' _ hb)]

/-- (P3) The output moment f_t = ⟨v_t, x_L^t⟩_n. -/
lemma rMo_O {t : ℕ} (ht : t ≤ T) :
    MO (iO L T t) = (∑ i, VAL (RW i) MO t (L + 1) * VAL (RW i) MO t L) / n := by
  have hk := iO_lt_tK (L := L) ht
  rw [rMo_eq act dact dl c ηu ηW ηv s0 σv L T Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hpsi : rPsi act dact dl c ηu ηW ηv L T (iO L T t) (fun q : Fin (iO L T t) => MO q)
      (fun q => rG act dact dl c ηu ηW ηv s0 σv L T Ws i (Fin.castLE hk.le q))
      = VAL (eg fun q : Fin (iO L T t) => rG act dact dl c ηu ηW ηv s0 σv L T Ws i (Fin.castLE hk.le q))
          (eg fun b : Fin (iO L T t) => MO b) t (L + 1)
        * VAL (eg fun q : Fin (iO L T t) => rG act dact dl c ηu ηW ηv s0 σv L T Ws i (Fin.castLE hk.le q))
          (eg fun b : Fin (iO L T t) => MO b) t L := by
    simp only [rPsi, dec_iO t]
  rw [hpsi]
  have hc : ∀ s, s ≤ 2 * L + 2 → need L T t s ≤ iO L T t →
      VAL (eg fun q : Fin (iO L T t) => rG act dact dl c ηu ηW ηv s0 σv L T Ws i (Fin.castLE hk.le q))
        (eg fun b : Fin (iO L T t) => MO b) t s = VAL (RW i) MO t s := fun s hs hn =>
    val_congr _ (RW i) _ MO t ht s hs (iO L T t) hn (fun q hq => eg_castLE' hk.le _ hq) (fun b hb => eg_mom' _ hb)
  rw [hc (L + 1) (by omega) (by rw [need_V, iS_L]), hc L (by omega) (by rw [need_X le_rfl, iS_L])]

/-- (P4) The moment P(l, r, t) = ⟨act x_l^r, act x_l^t⟩_n (r < t). -/
lemma rMo_P {l : ℕ} (hl : l < L) {r t : ℕ} (hrt : r < t) (ht : t ≤ T) :
    MO (iP L T l r t) = (∑ i, act (VAL (RW i) MO r l) * act (VAL (RW i) MO t l)) / n := by
  have hrT : r < T := lt_of_lt_of_le hrt ht
  have hk := iP_lt_tK hl hrT ht
  rw [rMo_eq act dact dl c ηu ηW ηv s0 σv L T Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hpsi : rPsi act dact dl c ηu ηW ηv L T (iP L T l r t) (fun q : Fin (iP L T l r t) => MO q)
      (fun q => rG act dact dl c ηu ηW ηv s0 σv L T Ws i (Fin.castLE hk.le q))
      = act (VAL (eg fun q : Fin (iP L T l r t) => rG act dact dl c ηu ηW ηv s0 σv L T Ws i (Fin.castLE hk.le q))
          (eg fun b : Fin (iP L T l r t) => MO b) r l)
        * act (VAL (eg fun q : Fin (iP L T l r t) => rG act dact dl c ηu ηW ηv s0 σv L T Ws i (Fin.castLE hk.le q))
          (eg fun b : Fin (iP L T l r t) => MO b) t l) := by
    simp only [rPsi, dec_iP t hl hrT, if_pos hrt]
  rw [hpsi]
  have hc : ∀ t', t' ≤ T → need L T t' l ≤ iP L T l r t →
      VAL (eg fun q : Fin (iP L T l r t) => rG act dact dl c ηu ηW ηv s0 σv L T Ws i (Fin.castLE hk.le q))
        (eg fun b : Fin (iP L T l r t) => MO b) t' l = VAL (RW i) MO t' l := fun t' ht' hn =>
    val_congr _ (RW i) _ MO t' ht' l (by omega) (iP L T l r t) hn (fun q hq => eg_castLE' hk.le _ hq)
      (fun b hb => eg_mom' _ hb)
  have h1 := iS_mono (L := L) (T := T) hl.le r
  rw [iS_L] at h1
  have h2 := iO_lt_step (L := L) (T := T) r
  have h3 := step_lt (L := L) (T := T) hrt
  have h4 := iS_zero_ge (L := L) (T := T) t
  have h5 := iS_mono (L := L) (T := T) (Nat.zero_le l) t
  have h6 := iS_P (L := L) (T := T) (l := l) r t hl
  rw [hc r hrT.le (by rw [need_X hl.le]; omega), hc t ht (by rw [need_X hl.le]; omega)]

/-- (P5) The moment Q(l, r, t) = ⟨δ_(l+1)^r, δ_(l+1)^t⟩_n (r < t). -/
lemma rMo_Q {l : ℕ} (hl : l < L) {r t : ℕ} (hrt : r < t) (ht : t ≤ T) :
    MO (iQ L T l r t) = (∑ i, VAL (RW i) MO r (2 * L + 2 - (l + 1)) * VAL (RW i) MO t (2 * L + 2 - (l + 1))) / n := by
  have hrT : r < T := lt_of_lt_of_le hrt ht
  have hk := iQ_lt_tK hl hrT ht
  rw [rMo_eq act dact dl c ηu ηW ηv s0 σv L T Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hpsi : rPsi act dact dl c ηu ηW ηv L T (iQ L T l r t) (fun q : Fin (iQ L T l r t) => MO q)
      (fun q => rG act dact dl c ηu ηW ηv s0 σv L T Ws i (Fin.castLE hk.le q))
      = VAL (eg fun q : Fin (iQ L T l r t) => rG act dact dl c ηu ηW ηv s0 σv L T Ws i (Fin.castLE hk.le q))
          (eg fun b : Fin (iQ L T l r t) => MO b) r (2 * L + 2 - (l + 1))
        * VAL (eg fun q : Fin (iQ L T l r t) => rG act dact dl c ηu ηW ηv s0 σv L T Ws i (Fin.castLE hk.le q))
          (eg fun b : Fin (iQ L T l r t) => MO b) t (2 * L + 2 - (l + 1)) := by
    simp only [rPsi, dec_iQ t hl hrT, if_pos hrt]
  rw [hpsi]
  have hc : ∀ t', t' ≤ T → need L T t' (2 * L + 2 - (l + 1)) ≤ iQ L T l r t →
      VAL (eg fun q : Fin (iQ L T l r t) => rG act dact dl c ηu ηW ηv s0 σv L T Ws i (Fin.castLE hk.le q))
        (eg fun b : Fin (iQ L T l r t) => MO b) t' (2 * L + 2 - (l + 1)) = VAL (RW i) MO t' (2 * L + 2 - (l + 1)) :=
    fun t' ht' hn => val_congr _ (RW i) _ MO t' ht' _ (by omega) (iQ L T l r t) hn
      (fun q hq => eg_castLE' hk.le _ hq) (fun b hb => eg_mom' _ hb)
  have h1 := jS_le_step (L := L) (T := T) (l := l + 1) (by omega) r
  have h3 := step_lt (L := L) (T := T) hrt
  have h4 := step_le_iQ (L := L) (T := T) l r t
  have h5 := iQ_ge (L := L) (T := T) (l := l) (r := r) hl t
  rw [hc r hrT.le (by rw [need_D (by omega), show 2 * L + 2 - (2 * L + 2 - (l + 1)) = l + 1 by omega]; omega),
    hc t ht (by rw [need_D (by omega), show 2 * L + 2 - (2 * L + 2 - (l + 1)) = l + 1 by omega]; omega)]

end Prog

end TensorEngine.Programs.ResNet
