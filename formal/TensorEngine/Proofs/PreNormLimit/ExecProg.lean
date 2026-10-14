/- The program's G-vars and moments, read off the executed ops: at the forward / transposed use of block l at step t the
   G-var is the executed `Ops.linear` / `Ops.linearT` of the initial matrix W_l on the input's row values (the rows
   are the full rows, not the truncated ones the program sees: `val_congr`), and the moments are the Gram averages. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.PreNormLimit.Prog
import TensorEngine.Proofs.PreNormLimit.RowsCongr
import TensorEngine.Proofs.Programs.General.X.MlpNet

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.PreNorm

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
  have := iQ_lt_step (L := L) (T := T) hl (show r < T + 2 by omega) t
  have h2 := mulB_mono (L := L) (T := T) (Nat.add_le_add_right ht 1)
  unfold tK; omega

lemma iM_lt_tK {l : ℕ} (hl : l < L) {t : ℕ} (ht : t ≤ T) : iM L T l t < tK L T := by
  have := iM_lt_step (L := L) (T := T) hl t
  have h2 := mulB_mono (L := L) (T := T) (Nat.add_le_add_right ht 1)
  unfold tK; omega

lemma iA_lt_tK {l : ℕ} (hl : l < L) {t : ℕ} (ht : t ≤ T) : iA L T l t < tK L T := by
  have := iA_lt_step (L := L) (T := T) hl t
  have h2 := mulB_mono (L := L) (T := T) (Nat.add_le_add_right ht 1)
  unfold tK; omega

lemma iM_lt_iB {l : ℕ} (hl : l < L) (t : ℕ) : iM L T l t < iB L T l t := by
  have h := mul_T2_le (T := T) hl
  unfold iM iB posM posB
  omega

end Dec

lemma eg_castLE' {k K : ℕ} (h : k ≤ K) (w : Fin K → ℝ) {i : ℕ} (hi : i < k) :
    eg (fun c : Fin k => w (Fin.castLE h c)) i = eg w i := by
  simp only [eg, dif_pos hi, dif_pos (lt_of_lt_of_le hi h)]
  rfl

lemma eg_mom' {k : ℕ} (f : ℕ → ℝ) {b : ℕ} (hb : b < k) : eg (fun c : Fin k => f c) b = f b := by
  simp only [eg, dif_pos hb]


section Prog

variable (act dact dl sc : ℝ → ℝ) (c ηu ηW ηv γ s0 σv : ℝ) (L T : ℕ) {n : ℕ} (Ws : Idx (L + 3) n → ℝ)

/-- The G-vars of the training program at width n. -/
abbrev rG : Fin n → Fin (tK L T) → ℝ :=
  GenX.gvarsT (rMat L T) (rTr L T)
    (GenX.xM (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T) (rPsi act dact dl sc c ηu ηW ηv γ L T))
    n (tK L T) Ws

/-- Its empirical moments, by index. -/
abbrev rMo : ℕ → ℝ := fun b =>
  GenX.momF (rPsi act dact dl sc c ηu ηW ηv γ L T) (rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws) b

/-- A row of the full array, by index. -/
abbrev rRw (j : Fin n) : ℕ → ℝ := eg (rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws j)

local notation "VAL" => val act dact dl sc c ηu ηW ηv γ L T
local notation "RW" => rRw act dact dl sc c ηu ηW ηv γ s0 σv L T Ws
local notation "MO" => rMo act dact dl sc c ηu ηW ηv γ s0 σv L T Ws

/-- The input of instruction k < K read from the full array, as in `tG_col`. -/
lemma rG_col {k : ℕ} (hk : k < tK L T) (i : Fin n) :
    rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i ⟨k, hk⟩
      = (if rTr L T k then Ops.linearT (1 / Real.sqrt n) (blk Ws (rMat L T k))
            (fun j => rSig s0 σv k * rPhi act dact dl sc c ηu ηW ηv γ L T k
              (fun b : Fin k => MO b)
              (fun q => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws j (Fin.castLE hk.le q)))
          else Ops.linear (1 / Real.sqrt n) (blk Ws (rMat L T k))
            (fun j => rSig s0 σv k * rPhi act dact dl sc c ηu ηW ηv γ L T k
              (fun b : Fin k => MO b)
              (fun q => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws j (Fin.castLE hk.le q)))) i := by
  unfold rG
  rw [GenX.gvarsT_col (rMat L T) (rTr L T) _ Ws hk i]
  have hx : GenX.xin (GenX.xM (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T)
        (rPsi act dact dl sc c ηu ηW ηv γ L T))
      (GenX.gvarsT (rMat L T) (rTr L T) (GenX.xM (rSig s0 σv) (rPhi act dact dl sc c ηu ηW ηv γ L T)
        (rPsi act dact dl sc c ηu ηW ηv γ L T)) n k Ws) k
      = fun j => rSig s0 σv k * rPhi act dact dl sc c ηu ηW ηv γ L T k
          (fun b : Fin k => MO b)
          (fun q => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws j (Fin.castLE hk.le q)) := by
    funext j
    exact GenX.xin_xM_gvarsT (rMat L T) (rTr L T) Ws _ _ _ hk.le j
  rw [hx]

lemma rMo_eq {b : ℕ} (hb : b < tK L T) :
    MO b = (∑ i, rPsi act dact dl sc c ηu ηW ηv γ L T b (fun q : Fin b => MO q)
      (fun q => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hb.le q))) / n := by
  show GenX.momF _ _ b = _
  rw [GenX.momF_eq, dif_pos hb.le]

/-- The initial hidden matrices as the network's weights: W_l = the program's matrix l (l < L). -/
def rW0 : ℕ → Fin n → Fin n → ℝ := fun l => blk Ws ⟨min l L, by omega⟩

lemma rW0_eq {l : ℕ} (hl : l < L) : rW0 L Ws l = blk Ws ⟨l, by omega⟩ := by
  have : (⟨min l L, by omega⟩ : Fin (L + 3)) = ⟨l, by omega⟩ := Fin.ext (Nat.min_eq_left hl.le)
  unfold rW0
  rw [this]

/-- The branch input at (t, l) reads the rows below `iM l t` only (its norm moment and the stream). -/
lemma zRow_congr (u u' m m' : ℕ → ℝ) {t l : ℕ} (ht : t ≤ T) (hl : l ≤ L) {N : ℕ} (hN : iM L T l t < N)
    (hu : ∀ i, i < N → u i = u' i) (hm : ∀ b, b < N → m b = m' b) :
    zRow act dact dl sc c ηu ηW ηv γ L T u m t l = zRow act dact dl sc c ηu ηW ηv γ L T u' m' t l := by
  unfold zRow
  rw [hm _ hN, val_congr u u' m m' t ht l (by omega) N (by rw [need_X hl, ← iM_eq_iS]; omega) hu hm]

/-- The gradient at the norm's output of block l at step t reads the rows below `iB l t + 1` only. -/
lemma wRow_congr (u u' m m' : ℕ → ℝ) {t l : ℕ} (ht : t ≤ T) (hl : l < L) {N : ℕ} (hN : iB L T l t < N)
    (hu : ∀ i, i < N → u i = u' i) (hm : ∀ b, b < N → m b = m' b) :
    wRow act dact dl sc c ηu ηW ηv γ L T u m t l = wRow act dact dl sc c ηu ηW ηv γ L T u' m' t l := by
  have hM : iM L T l t < N := (iM_lt_iB hl t).trans hN
  have hV := val_congr (act := act) (dact := dact) (dl := dl) (sc := sc) (c := c) (ηu := ηu) (ηW := ηW) (ηv := ηv)
    (γ := γ) (L := L) (T := T) u u' m m' t ht l (by omega) N (by rw [need_X hl.le, ← iM_eq_iS]; omega) hu hm
  have hsum : ∑ r : Fin t, m (iQ L T l r t) * zRow act dact dl sc c ηu ηW ηv γ L T u m r l
      = ∑ r : Fin t, m' (iQ L T l r t) * zRow act dact dl sc c ηu ηW ηv γ L T u' m' r l := by
    refine Finset.sum_congr rfl fun r _ => ?_
    have hrT : (r : ℕ) < T := lt_of_lt_of_le r.isLt ht
    have hQ : iQ L T l r t < N := by
      have := iQ_le_iB (L := L) (T := T) (l := l) (r := r) hrT.le t
      omega
    have hMr : iM L T l r < N := by
      have h1 := iM_lt_step (L := L) (T := T) hl r
      have h2 := step_lt (L := L) (T := T) r.isLt
      have h3 : iS L T 0 t ≤ iS L T l t := iS_mono (Nat.zero_le l) t
      have h4 := iS_zero_ge (L := L) (T := T) t
      have h5 := iM_eq_iS (L := L) (T := T) l t
      omega
    rw [hm _ hQ, zRow_congr (act := act) (dact := dact) (dl := dl) (sc := sc) (c := c) (ηu := ηu) (ηW := ηW)
      (ηv := ηv) (γ := γ) (L := L) (T := T) u u' m m' hrT.le hl.le
      hMr hu hm]
  unfold wRow
  show c * dact (γ * sc (m (iM L T l t)) * VAL u m t l)
      * (u (iB L T l t) - ηW * c * ∑ r : Fin t, m (iQ L T l r t) * zRow act dact dl sc c ηu ηW ηv γ L T u m r l)
    = c * dact (γ * sc (m' (iM L T l t)) * VAL u' m' t l)
      * (u' (iB L T l t) - ηW * c * ∑ r : Fin t, m' (iQ L T l r t) * zRow act dact dl sc c ηu ηW ηv γ L T u' m' r l)
  rw [hsum, hm _ hM, hV, hu _ hN]

end Prog

end TensorEngine.Programs.PreNorm
