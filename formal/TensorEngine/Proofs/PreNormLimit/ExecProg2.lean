/- The program's G-vars and moments, read off the executed ops (continued): at the forward / transposed use of block l at
   step t the G-var is the executed `Ops.linear` / `Ops.linearT` of the initial matrix W_l on the input's row values, and
   the moments are the Gram averages (the norm moment M(l,t) = ms(x_l^t), the Gram moments P, Q, the output f_t and the
   radial moment τ(l,t) = ⟨w_l^t, x_l^t⟩_n). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.PreNormLimit.ExecProg

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.PreNorm

open TensorEngine.Programs.GenX

section Prog2

variable (act dact dl sc : ℝ → ℝ) (c ηu ηW ηv γ s0 σv : ℝ) (L T : ℕ) {n : ℕ} (Ws : Idx (L + 3) n → ℝ)

local notation "VAL" => val act dact dl sc c ηu ηW ηv γ L T
local notation "RW" => rRw act dact dl sc c ηu ηW ηv γ s0 σv L T Ws
local notation "MO" => rMo act dact dl sc c ηu ηW ηv γ s0 σv L T Ws

/-- (P1) The forward use of block l at step t: g = W_l z_l^t/√n, z_l^t = act(γ sc(M(l,t)) x_l^t). -/
lemma rG_iF {l : ℕ} (hl : l < L) {t : ℕ} (ht : t ≤ T) (i : Fin n) :
    RW i (iF L T l t)
      = (∑ j, rW0 L Ws l i j * zRow act dact dl sc c ηu ηW ηv γ L T (RW j) MO t l) * (1 / Real.sqrt n) := by
  have hk := iF_lt_tK hl ht
  simp only [eg, dif_pos hk]
  rw [rG_col act dact dl sc c ηu ηW ηv γ s0 σv L T Ws hk i, rTr_iF t hl, rMat_iF t hl]
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply]
  congr 1
  rw [rW0_eq L Ws hl]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [rSig_ge s0 σv (two_le_iF l t), one_mul]
  have hphi : rPhi act dact dl sc c ηu ηW ηv γ L T (iF L T l t) (fun b : Fin (iF L T l t) => MO b)
      (fun q => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws j (Fin.castLE hk.le q))
      = zRow act dact dl sc c ηu ηW ηv γ L T
        (eg fun q : Fin (iF L T l t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws j (Fin.castLE hk.le q))
        (eg fun b : Fin (iF L T l t) => MO b) t l := by
    simp only [rPhi, dec_iF t hl]
  rw [hphi, zRow_congr act dact dl sc c ηu ηW ηv γ L T
    (eg fun q : Fin (iF L T l t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws j (Fin.castLE hk.le q)) (RW j)
    (eg fun b : Fin (iF L T l t) => MO b) MO ht hl.le (N := iF L T l t) (iM_lt_iF t)
    (fun q hq => eg_castLE' hk.le _ hq) (fun b hb => eg_mom' _ hb)]

/-- (P2) The transposed use of block l at step t: b = W_lᵀ δ_(l+1)^t/√n. -/
lemma rG_iB {l : ℕ} (hl : l < L) {t : ℕ} (ht : t ≤ T) (j : Fin n) :
    RW j (iB L T l t) = (∑ i, VAL (RW i) MO t (2 * L + 2 - (l + 1)) * rW0 L Ws l i j) * (1 / Real.sqrt n) := by
  have hk := iB_lt_tK hl ht
  simp only [eg, dif_pos hk]
  rw [rG_col act dact dl sc c ηu ηW ηv γ s0 σv L T Ws hk j, rTr_iB t hl, rMat_iB t hl]
  simp only [if_true, Ops.linearT_apply]
  congr 1
  rw [rW0_eq L Ws hl]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [rSig_ge s0 σv (two_le_iB l t), one_mul]
  have hphi : rPhi act dact dl sc c ηu ηW ηv γ L T (iB L T l t) (fun b : Fin (iB L T l t) => MO b)
      (fun q => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
      = VAL (eg fun q : Fin (iB L T l t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
        (eg fun b : Fin (iB L T l t) => MO b) t (2 * L + 2 - (l + 1)) := by
    simp only [rPhi, dec_iB t hl]
  rw [hphi, val_congr (act := act) (dact := dact) (dl := dl) (sc := sc) (c := c) (ηu := ηu) (ηW := ηW) (ηv := ηv)
    (γ := γ)
    (eg fun q : Fin (iB L T l t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q)) (RW i)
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
  rw [rMo_eq act dact dl sc c ηu ηW ηv γ s0 σv L T Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hpsi : rPsi act dact dl sc c ηu ηW ηv γ L T (iO L T t) (fun q : Fin (iO L T t) => MO q)
      (fun q => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
      = VAL (eg fun q : Fin (iO L T t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
          (eg fun b : Fin (iO L T t) => MO b) t (L + 1)
        * VAL (eg fun q : Fin (iO L T t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
          (eg fun b : Fin (iO L T t) => MO b) t L := by
    simp only [rPsi, dec_iO t]
  rw [hpsi]
  have hc : ∀ s, s ≤ 2 * L + 2 → need L T t s ≤ iO L T t →
      VAL (eg fun q : Fin (iO L T t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
        (eg fun b : Fin (iO L T t) => MO b) t s = VAL (RW i) MO t s := fun s hs hn =>
    val_congr _ (RW i) _ MO t ht s hs (iO L T t) hn (fun q hq => eg_castLE' hk.le _ hq) (fun b hb => eg_mom' _ hb)
  rw [hc (L + 1) (by omega) (by rw [need_V, iS_L]), hc L (by omega) (by rw [need_X le_rfl, iS_L])]

/-- (P4) The norm moment M(l, t) = ms(x_l^t), the mean square of the norm's input. -/
lemma rMo_M {l : ℕ} (hl : l < L) {t : ℕ} (ht : t ≤ T) :
    MO (iM L T l t) = (∑ i, VAL (RW i) MO t l * VAL (RW i) MO t l) / n := by
  have hk := iM_lt_tK hl ht
  rw [rMo_eq act dact dl sc c ηu ηW ηv γ s0 σv L T Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hpsi : rPsi act dact dl sc c ηu ηW ηv γ L T (iM L T l t) (fun q : Fin (iM L T l t) => MO q)
      (fun q => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
      = VAL (eg fun q : Fin (iM L T l t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
          (eg fun b : Fin (iM L T l t) => MO b) t l
        * VAL (eg fun q : Fin (iM L T l t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
          (eg fun b : Fin (iM L T l t) => MO b) t l := by
    simp only [rPsi, dec_iM t hl]
  rw [hpsi]
  have hc : VAL (eg fun q : Fin (iM L T l t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
        (eg fun b : Fin (iM L T l t) => MO b) t l = VAL (RW i) MO t l :=
    val_congr _ (RW i) _ MO t ht l (by omega) (iM L T l t) (by rw [need_X hl.le, ← iM_eq_iS])
      (fun q hq => eg_castLE' hk.le _ hq) (fun b hb => eg_mom' _ hb)
  rw [hc]

/-- (P5) The Gram moment P(l, r, t) = ⟨z_l^r, z_l^t⟩_n (r < t). -/
lemma rMo_P {l : ℕ} (hl : l < L) {r t : ℕ} (hrt : r < t) (ht : t ≤ T) :
    MO (iP L T l r t) = (∑ i, zRow act dact dl sc c ηu ηW ηv γ L T (RW i) MO r l
      * zRow act dact dl sc c ηu ηW ηv γ L T (RW i) MO t l) / n := by
  have hrT : r < T := lt_of_lt_of_le hrt ht
  have hk := iP_lt_tK hl hrT ht
  rw [rMo_eq act dact dl sc c ηu ηW ηv γ s0 σv L T Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hpsi : rPsi act dact dl sc c ηu ηW ηv γ L T (iP L T l r t) (fun q : Fin (iP L T l r t) => MO q)
      (fun q => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
      = zRow act dact dl sc c ηu ηW ηv γ L T
          (eg fun q : Fin (iP L T l r t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
          (eg fun b : Fin (iP L T l r t) => MO b) r l
        * zRow act dact dl sc c ηu ηW ηv γ L T
          (eg fun q : Fin (iP L T l r t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
          (eg fun b : Fin (iP L T l r t) => MO b) t l := by
    simp only [rPsi, dec_iP t hl hrT, if_pos hrt]
  rw [hpsi]
  have h1 := step_lt (L := L) (T := T) hrt
  have h2 := iM_lt_step (L := L) (T := T) hl r
  have h3 := iM_lt_iP (L := L) (T := T) (l := l) (r := r) t hrT
  have h4 := iM_eq_iS (L := L) (T := T) l t
  have h5 := iS_mono (L := L) (T := T) (Nat.zero_le l) t
  have h6 := iS_zero_ge (L := L) (T := T) t
  rw [zRow_congr act dact dl sc c ηu ηW ηv γ L T
      (eg fun q : Fin (iP L T l r t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q)) (RW i)
      (eg fun b : Fin (iP L T l r t) => MO b) MO hrT.le hl.le (N := iP L T l r t) (by omega)
      (fun q hq => eg_castLE' hk.le _ hq) (fun b hb => eg_mom' _ hb),
    zRow_congr act dact dl sc c ηu ηW ηv γ L T
      (eg fun q : Fin (iP L T l r t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q)) (RW i)
      (eg fun b : Fin (iP L T l r t) => MO b) MO ht hl.le (N := iP L T l r t) h3
      (fun q hq => eg_castLE' hk.le _ hq) (fun b hb => eg_mom' _ hb)]

/-- (P6) The Gram moment Q(l, r, t) = ⟨δ_(l+1)^r, δ_(l+1)^t⟩_n (r < t). -/
lemma rMo_Q {l : ℕ} (hl : l < L) {r t : ℕ} (hrt : r < t) (ht : t ≤ T) :
    MO (iQ L T l r t) = (∑ i, VAL (RW i) MO r (2 * L + 2 - (l + 1)) * VAL (RW i) MO t (2 * L + 2 - (l + 1))) / n := by
  have hrT : r < T := lt_of_lt_of_le hrt ht
  have hk := iQ_lt_tK hl hrT ht
  rw [rMo_eq act dact dl sc c ηu ηW ηv γ s0 σv L T Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hpsi : rPsi act dact dl sc c ηu ηW ηv γ L T (iQ L T l r t) (fun q : Fin (iQ L T l r t) => MO q)
      (fun q => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
      = VAL (eg fun q : Fin (iQ L T l r t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
          (eg fun b : Fin (iQ L T l r t) => MO b) r (2 * L + 2 - (l + 1))
        * VAL (eg fun q : Fin (iQ L T l r t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
          (eg fun b : Fin (iQ L T l r t) => MO b) t (2 * L + 2 - (l + 1)) := by
    simp only [rPsi, dec_iQ t hl hrT, if_pos hrt]
  rw [hpsi]
  have hc : ∀ t', t' ≤ T → need L T t' (2 * L + 2 - (l + 1)) ≤ iQ L T l r t →
      VAL (eg fun q : Fin (iQ L T l r t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
        (eg fun b : Fin (iQ L T l r t) => MO b) t' (2 * L + 2 - (l + 1))
        = VAL (RW i) MO t' (2 * L + 2 - (l + 1)) :=
    fun t' ht' hn => val_congr _ (RW i) _ MO t' ht' _ (by omega) (iQ L T l r t) hn
      (fun q hq => eg_castLE' hk.le _ hq) (fun b hb => eg_mom' _ hb)
  have h1 := jS_le_step (L := L) (T := T) (l := l + 1) (by omega) r
  have h3 := step_lt (L := L) (T := T) hrt
  have h4 := step_le_iQ (L := L) (T := T) l r t
  have h5 := iQ_ge (L := L) (T := T) (l := l) (r := r) hl t
  rw [hc r hrT.le (by rw [need_D (by omega), show 2 * L + 2 - (2 * L + 2 - (l + 1)) = l + 1 by omega]; omega),
    hc t ht (by rw [need_D (by omega), show 2 * L + 2 - (2 * L + 2 - (l + 1)) = l + 1 by omega]; omega)]

/-- (P7) The radial moment τ(l, t) = ⟨w_l^t, x_l^t⟩_n. -/
lemma rMo_A {l : ℕ} (hl : l < L) {t : ℕ} (ht : t ≤ T) :
    MO (iA L T l t) = (∑ i, wRow act dact dl sc c ηu ηW ηv γ L T (RW i) MO t l * VAL (RW i) MO t l) / n := by
  have hk := iA_lt_tK hl ht
  rw [rMo_eq act dact dl sc c ηu ηW ηv γ s0 σv L T Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hpsi : rPsi act dact dl sc c ηu ηW ηv γ L T (iA L T l t) (fun q : Fin (iA L T l t) => MO q)
      (fun q => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
      = wRow act dact dl sc c ηu ηW ηv γ L T
          (eg fun q : Fin (iA L T l t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
          (eg fun b : Fin (iA L T l t) => MO b) t l
        * VAL (eg fun q : Fin (iA L T l t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q))
          (eg fun b : Fin (iA L T l t) => MO b) t l := by
    simp only [rPsi, dec_iA t hl]
  rw [hpsi]
  have hB := iB_lt_iA (L := L) (T := T) (l := l) t
  have hM := iM_lt_iB (L := L) (T := T) hl t
  rw [wRow_congr act dact dl sc c ηu ηW ηv γ L T
      (eg fun q : Fin (iA L T l t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q)) (RW i)
      (eg fun b : Fin (iA L T l t) => MO b) MO ht hl (N := iA L T l t) hB
      (fun q hq => eg_castLE' hk.le _ hq) (fun b hb => eg_mom' _ hb),
    val_congr (act := act) (dact := dact) (dl := dl) (sc := sc) (c := c) (ηu := ηu) (ηW := ηW) (ηv := ηv)
      (γ := γ)
      (eg fun q : Fin (iA L T l t) => rG act dact dl sc c ηu ηW ηv γ s0 σv L T Ws i (Fin.castLE hk.le q)) (RW i)
      (eg fun b : Fin (iA L T l t) => MO b) MO t ht l (by omega) (iA L T l t)
      (by rw [need_X hl.le, ← iM_eq_iS]; omega)
      (fun q hq => eg_castLE' hk.le _ hq) (fun b hb => eg_mom' _ hb)]

end Prog2

end TensorEngine.Programs.PreNorm
