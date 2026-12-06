/- The batch program's G-vars and moments in terms of the row functions: the forward use of W on act(h1_s), the
   transposed use on δh2_s, and the moments f_s, ⟨act h1_r, act h1_s⟩, ⟨δh2_r, δh2_s⟩ (exact finite-width identities). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.BatchLimit.Congr
import TensorEngine.Proofs.BatchLimit.Net
import TensorEngine.Proofs.Programs.General.X.MlpTExec

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX (xM momF gvarsT eg_castLE eg_mom gvarsT_col xin_xM_gvarsT momF_eq)

namespace Cfg

variable (c : Cfg)

lemma tTr_fIdx (s : ℕ) : c.tTr (c.fIdx s) = false := by
  unfold tTr
  rw [posOf_fIdx]
  simp only [decide_eq_false_iff_not, not_and]
  intro _ h
  omega

lemma tTr_bIdx {s : ℕ} (hs : s < c.N) (hex : c.ex s < c.B) : c.tTr (c.bIdx s) = true := by
  unfold tTr
  rw [posOf_bIdx, stepOf_bIdx]
  simp [c.o_le_bIdx s, hs, hex]

lemma tMat_fIdx (s : ℕ) : c.tMat (c.fIdx s) = 0 := by
  unfold tMat
  rw [if_pos ⟨c.o_le_fIdx s, Or.inl (c.posOf_fIdx s)⟩]

lemma tMat_bIdx {s : ℕ} (hs : s < c.N) (hex : c.ex s < c.B) : c.tMat (c.bIdx s) = 0 := by
  unfold tMat
  rw [if_pos ⟨c.o_le_bIdx s, Or.inr ⟨c.posOf_bIdx s, by rw [stepOf_bIdx]; exact hs, by rw [stepOf_bIdx]; exact hex⟩⟩]

lemma tPhi_fIdx (s : ℕ) (m u : Fin (c.fIdx s) → ℝ) :
    c.tPhi (c.fIdx s) m u = c.act (c.h1F (eg u) (eg m) s) := by
  unfold tPhi
  rw [if_pos ⟨c.o_le_fIdx s, c.posOf_fIdx s⟩, stepOf_fIdx]

lemma tPhi_bIdx {s : ℕ} (hs : s < c.N) (hex : c.ex s < c.B) (m u : Fin (c.bIdx s) → ℝ) :
    c.tPhi (c.bIdx s) m u = c.d2F (eg u) (eg m) s := by
  have h1 : ¬ (c.o ≤ c.bIdx s ∧ c.posOf (c.bIdx s) = c.N) := by
    rw [posOf_bIdx]
    omega
  unfold tPhi
  rw [if_neg h1, if_pos ⟨c.o_le_bIdx s, c.posOf_bIdx s, by rw [stepOf_bIdx]; exact hs,
    by rw [stepOf_bIdx]; exact hex⟩, stepOf_bIdx]

variable {n : ℕ} (Ws : Idx (c.K + 1) n → ℝ)

/-- The input of instruction k of the program, read from the full array. -/
lemma tG_col {k : ℕ} (hk : k < c.K) (i : Fin n) :
    c.tG Ws i ⟨k, hk⟩
      = (if c.tTr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (c.tMat k))
            (fun j => c.tPhi k (fun b : Fin k => c.tMo Ws b) (fun a => c.tG Ws j (Fin.castLE hk.le a)))
          else Ops.linear (1 / Real.sqrt n) (blk Ws (c.tMat k))
            (fun j => c.tPhi k (fun b : Fin k => c.tMo Ws b) (fun a => c.tG Ws j (Fin.castLE hk.le a)))) i := by
  unfold tG
  rw [gvarsT_col c.tMat c.tTr _ Ws hk i]
  have hx : Programs.GenX.xin (xM (fun _ => 1) c.tPhi c.tPsi)
      (gvarsT c.tMat c.tTr (xM (fun _ => 1) c.tPhi c.tPsi) n k Ws) k
      = fun j => c.tPhi k (fun b : Fin k => c.tMo Ws b) (fun a => c.tG Ws j (Fin.castLE hk.le a)) := by
    funext j
    rw [xin_xM_gvarsT c.tMat c.tTr Ws _ _ _ hk.le j, one_mul]
  rw [hx]

/-- The forward use at sub-step s: g^(fIdx s) = W_0 act(h1_s)/√n. -/
lemma tG_fIdx {s : ℕ} (hs : s < c.nb) (i : Fin n) :
    c.tRw Ws i (c.fIdx s)
      = (∑ j, blk Ws 0 i j * c.act (c.h1F (c.tRw Ws j) (c.tMo Ws) s)) * (1 / Real.sqrt n) := by
  have hk := c.fIdx_lt_K hs
  simp only [eg, dif_pos hk]
  rw [c.tG_col Ws hk i, c.tTr_fIdx, c.tMat_fIdx]
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [c.tPhi_fIdx]
  congr 2
  exact c.h1F_congr2 _ _ _ _ s hs (fun i hi => eg_castLE _ _ (lt_of_lt_of_le hi (c.bS_le_fIdx s)))
    (fun b hb => eg_mom _ (lt_of_lt_of_le hb (c.bS_le_fIdx s)))

/-- The transposed use at a batch sub-step (s < N, ex s < B): g^(bIdx s) = W_0ᵀ δh2_s/√n. -/
lemma tG_bIdx {s : ℕ} (hs : s < c.N) (hex : c.ex s < c.B) (i : Fin n) :
    c.tRw Ws i (c.bIdx s)
      = (∑ l, c.d2F (c.tRw Ws l) (c.tMo Ws) s * blk Ws 0 l i) * (1 / Real.sqrt n) := by
  have hsnb : s < c.nb := by unfold nb; omega
  have hk := c.bIdx_lt_K hsnb
  simp only [eg, dif_pos hk]
  rw [c.tG_col Ws hk i, c.tTr_bIdx hs hex, c.tMat_bIdx hs hex]
  simp only [if_true, Ops.linearT_apply]
  congr 1
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [c.tPhi_bIdx hs hex]
  congr 1
  exact c.d2F_congr2 _ _ _ _ hsnb
    (fun i hi => eg_castLE _ _ (lt_of_le_of_lt hi (c.fIdx_lt_bIdx s)))
    (fun b hb => eg_mom _ (lt_of_le_of_lt hb (c.outIdx_lt_bIdx s)))

lemma tMo_eq {b : ℕ} (hb : b < c.K) :
    c.tMo Ws b = (∑ i, c.tPsi b (fun a : Fin b => c.tMo Ws a)
      (fun a => c.tG Ws i (Fin.castLE hb.le a))) / n := by
  show momF _ _ b = _
  rw [momF_eq, dif_pos hb.le]

/-- The output moment f_s = ⟨v, act(h2_s)⟩_n (s < nb). -/
lemma tMo_out {s : ℕ} (hs : s < c.nb) :
    c.tMo Ws (c.outIdx s)
      = (∑ i, c.vF (c.tRw Ws i) (c.tMo Ws) s * c.act (c.h2F (c.tRw Ws i) (c.tMo Ws) s)) / n := by
  have hk : c.outIdx s < c.K := c.outIdx_lt_K hs
  rw [c.tMo_eq Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have h1 : ¬ (c.o ≤ c.outIdx s ∧ c.posOf (c.outIdx s) < c.N ∧
      c.posOf (c.outIdx s) < c.cut (c.stepOf (c.outIdx s))) := by
    rw [posOf_outIdx]
    omega
  unfold tPsi
  rw [posOf_outIdx, stepOf_outIdx, if_neg (by rw [posOf_outIdx] at h1; rw [stepOf_outIdx] at h1; exact h1),
    if_pos ⟨c.o_le_outIdx s, rfl⟩]
  have h := c.h2F_congr2
    (eg fun a : Fin (c.outIdx s) => c.tG Ws i (Fin.castLE hk.le a)) (c.tRw Ws i)
    (eg fun a : Fin (c.outIdx s) => c.tMo Ws a) (c.tMo Ws) s hs
    (fun j hj => eg_castLE _ _ (lt_of_le_of_lt hj (c.fIdx_lt_outIdx s)))
    (fun b hb => eg_mom _ (hb.trans (c.fIdx_lt_outIdx s)))
  rw [h.1, h.2]

/-- The moment ⟨act h1_r, act h1_s⟩_n (r < cut s, s < nb). -/
lemma tMo_p {r s : ℕ} (hr : r < c.cut s) (hs : s < c.nb) :
    c.tMo Ws (c.pIdx r s)
      = (∑ i, c.act (c.h1F (c.tRw Ws i) (c.tMo Ws) r) * c.act (c.h1F (c.tRw Ws i) (c.tMo Ws) s)) / n := by
  have hrN : r < c.N := c.rlt_N hr hs
  have hrs : r < s := c.lt_of_cut hr
  have hk : c.pIdx r s < c.K := c.pIdx_lt_K hrN hs
  rw [c.tMo_eq Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hp : c.posOf (c.pIdx r s) = r := c.posOf_pIdx hrN s
  have hst : c.stepOf (c.pIdx r s) = s := c.stepOf_pIdx hrN s
  unfold tPsi
  rw [hp, hst, if_pos ⟨by unfold pIdx; omega, hrN, hr⟩]
  have hbs : c.bS s ≤ c.pIdx r s := by unfold bS pIdx; omega
  have h1 := c.h1F_congr2
    (eg fun a : Fin (c.pIdx r s) => c.tG Ws i (Fin.castLE hk.le a)) (c.tRw Ws i)
    (eg fun a : Fin (c.pIdx r s) => c.tMo Ws a) (c.tMo Ws) r (hrs.trans hs)
    (fun j hj => eg_castLE _ _ (lt_of_lt_of_le hj ((c.bS_le_bS hrs.le).trans hbs)))
    (fun b hb => eg_mom _ (lt_of_lt_of_le hb ((c.bS_le_bS hrs.le).trans hbs)))
  have h2 := c.h1F_congr2
    (eg fun a : Fin (c.pIdx r s) => c.tG Ws i (Fin.castLE hk.le a)) (c.tRw Ws i)
    (eg fun a : Fin (c.pIdx r s) => c.tMo Ws a) (c.tMo Ws) s hs
    (fun j hj => eg_castLE _ _ (lt_of_lt_of_le hj hbs))
    (fun b hb => eg_mom _ (lt_of_lt_of_le hb hbs))
  rw [h1, h2]

/-- The moment ⟨δh2_r, δh2_s⟩_n (r < cut s, s < nb). -/
lemma tMo_q {r s : ℕ} (hr : r < c.cut s) (hs : s < c.nb) :
    c.tMo Ws (c.qIdx r s)
      = (∑ i, c.d2F (c.tRw Ws i) (c.tMo Ws) r * c.d2F (c.tRw Ws i) (c.tMo Ws) s) / n := by
  have hrN : r < c.N := c.rlt_N hr hs
  have hrs : r < s := c.lt_of_cut hr
  have hk : c.qIdx r s < c.K := c.qIdx_lt_K hrN hs
  rw [c.tMo_eq Ws hk]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hp : c.posOf (c.qIdx r s) = c.N + 2 + r := c.posOf_qIdx hrN s
  have hst : c.stepOf (c.qIdx r s) = s := c.stepOf_qIdx hrN s
  unfold tPsi
  rw [hp, hst, if_neg (by omega), if_neg (by omega),
    if_pos ⟨by unfold qIdx; omega, by omega, by omega, by omega⟩, show c.N + 2 + r - (c.N + 2) = r by omega]
  have hft : c.fIdx s < c.qIdx r s := c.fIdx_lt_qIdx hrN s
  have hot : c.outIdx s < c.qIdx r s := c.outIdx_lt_qIdx hrN s
  have hfr : c.fIdx r < c.fIdx s := c.fIdx_lt_fIdx hrs
  have hor : c.outIdx r < c.fIdx s := c.outIdx_lt_fIdx hrs
  rw [c.d2F_congr2 (eg fun a : Fin (c.qIdx r s) => c.tG Ws i (Fin.castLE hk.le a))
      (c.tRw Ws i) (eg fun a : Fin (c.qIdx r s) => c.tMo Ws a) (c.tMo Ws) (hrs.trans hs)
      (fun j hj => eg_castLE _ _ (lt_of_le_of_lt hj (hfr.trans hft)))
      (fun b hb => eg_mom _ (lt_of_le_of_lt hb (hor.trans hft))),
    c.d2F_congr2 (eg fun a : Fin (c.qIdx r s) => c.tG Ws i (Fin.castLE hk.le a))
      (c.tRw Ws i) (eg fun a : Fin (c.qIdx r s) => c.tMo Ws a) (c.tMo Ws) hs
      (fun j hj => eg_castLE _ _ (lt_of_le_of_lt hj hft))
      (fun b hb => eg_mom _ (lt_of_le_of_lt hb hot))]

/-- The first d + 1 columns of the program are the row sums of the matrices 1, ..., d + 1: U and v at init. -/
lemma tRw_init (Ws : Idx (c.K + 1) n → ℝ) {k : ℕ} (hk : k ≤ c.d) (i : Fin n) :
    c.tRw Ws i k = (∑ j, Ws (⟨k + 1, by unfold K o; omega⟩, i, j)) * (1 / Real.sqrt n) := by
  have hk' : k < c.K := by unfold K o; omega
  simp only [Programs.eg, dif_pos hk']
  rw [c.tG_col Ws hk' i]
  have hW : ¬ c.isW k := by unfold isW o; omega
  have htr : c.tTr k = false := by unfold tTr o; simp; omega
  have hmat : c.tMat k = ⟨k + 1, by unfold K o; omega⟩ := by
    unfold tMat; rw [if_neg hW]; exact Fin.ext (by simp; unfold K o; omega)
  have hphi : ∀ m u : Fin k → ℝ, c.tPhi k m u = 1 := fun m u => by
    unfold tPhi o; rw [if_neg (by omega), if_neg (by omega)]
  simp only [htr, Bool.false_eq_true, if_false, Ops.linear_apply, hphi, hmat, mul_one, blk]


end Cfg

end TensorEngine.BatchLimit
