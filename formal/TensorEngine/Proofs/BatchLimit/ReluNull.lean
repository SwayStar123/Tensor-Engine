/- The relu batch program has no atom at its kinks under nonzero inputs and freshness (`ReluFresh.lean`): the
   preactivations h2_s (`null_h2`, Fubini along a fresh forward direction) and h1_s (`null_h1`, Fubini along a fresh
   backward coordinate on each sign pattern of the last step) of the limit row map have Gaussian-null zero sets. -/
import TensorEngine.Proofs.BatchLimit.ReluKinks
import TensorEngine.Proofs.BatchLimit.ReluRow

open MeasureTheory

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX
open TensorEngine.Programs.GenX.NonSmooth

namespace Cfg

variable {c : Cfg}

local notation "ZE" => zG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE)
local notation "SE" => stG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE)
local notation "θE" => thetaStarG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (pwFun c.tPsiE) c.K

/-! ### Cholesky entries -/

lemma cholL_eq_zero_of_lt {i j : ℕ} (h : i < j) : c.cholL i j = 0 := by
  unfold cholL GenX.cholK
  rw [cholRec]
  simp [h.not_gt, h.ne']

lemma cholL_eq_zero_of_cls {i j : ℕ} (hj : j < i) (h : cls c.tMat c.tTr j ≠ cls c.tMat c.tTr i) :
    c.cholL i j = 0 := by
  unfold cholL GenX.cholK
  rw [cholRec]
  simp [hj, h]

/-! ### The limit parameters -/

section Params

variable (hl : ∀ b, Lip (c.dl b))
include hl

/-- The inverse pivot of a use j that is used again by k < K. -/
lemma pg_star_inv_later {a j k : ℕ} (hja : j < a) (hjk : j < k) (hkK : k < c.K) (hm : c.tMat k = c.tMat j) :
    pg (θE a) 3 j j = (cholRec (cls c.tMat c.tTr) (GenX.gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a (θE a)) j j)⁻¹ := by
  rw [pg_thetaStarGM_stage c.tMat c.tTr (fun _ => 1) _ _ (Nat.succ_le_of_lt hja) 3 (Nat.lt_succ_self j)
    (Nat.lt_succ_self j)]
  show pg (growP (θE j) _) 3 j j = _
  rw [GenX.pg_growP_new _ _ 3 (Nat.lt_succ_self j)]
  show (if j = j ∧ usedLater c.tMat c.K j then
    (cholRec (cls c.tMat c.tTr) (GenX.gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) j (θE j)) j j)⁻¹ else 0) = _
  rw [if_pos ⟨rfl, ⟨k, Finset.mem_Ioo.2 ⟨hjk, hkK⟩, hm⟩⟩]
  congr 1
  exact cholRec_congr (cls c.tMat c.tTr) j
    (fun p q hp hq => (gramPW_stage c.tMat c.tTr (fun _ => 1) (tPhiE_wf hl) hja.le hp hq).symm) j

/-- Either the inverse pivot of an earlier use j of the class of k inverts its pivot, or k has no component on j. -/
lemma inv_or_zero {a j k : ℕ} (hka : k < a) (hjk : j < k) (hkK : k < c.K) (hm : c.tMat k = c.tMat j) :
    pg (θE a) 3 j j * pg (θE a) 0 j j = 1 ∨ pg (θE a) 0 k j = 0 := by
  have hja : j < a := hjk.trans hka
  have hjj : pg (θE a) 0 j j = cholRec (cls c.tMat c.tTr) (GenX.gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a (θE a)) j j :=
    pg_star_chol_pw c.tMat c.tTr (fun _ => 1) (tPhiE_wf hl) hja le_rfl
  by_cases hz : cholRec (cls c.tMat c.tTr) (GenX.gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a (θE a)) j j = 0
  · right
    rw [pg_star_chol_pw c.tMat c.tTr (fun _ => 1) (tPhiE_wf hl) hka hjk.le]
    exact cholRec_eq_zero_of_diag _ _ hjk hz
  · left
    rw [pg_star_inv_later hl hja hjk hkK hm, hjj]
    exact inv_mul_cancel₀ hz

end Params

/-! ### Forward directions -/

lemma cls_fIdx (q r : ℕ) : cls c.tMat c.tTr (c.fIdx q) = cls c.tMat c.tTr (c.fIdx r) :=
  (GenX.cls_eq_iff _ _).2 ⟨by rw [c.tMat_fIdx, c.tMat_fIdx], by rw [c.tTr_fIdx, c.tTr_fIdx]⟩

lemma cls_bIdx {q r : ℕ} (hq : q < c.N) (hqB : c.ex q < c.B) (hr : r < c.N) (hrB : c.ex r < c.B) :
    cls c.tMat c.tTr (c.bIdx q) = cls c.tMat c.tTr (c.bIdx r) :=
  (GenX.cls_eq_iff _ _).2 ⟨by rw [c.tMat_bIdx hq hqB, c.tMat_bIdx hr hrB], by rw [c.tTr_bIdx hq hqB, c.tTr_bIdx hr hrB]⟩

/-- The columns of U and the readout weights have classes of their own. -/
lemma cls_ne_of_lt_o {j : ℕ} (hj : j < c.o) {t : ℕ} (ht : c.o ≤ t) :
    cls c.tMat c.tTr j ≠ cls c.tMat c.tTr t := fun h => by
  have h1 := congrArg Fin.val ((GenX.cls_eq_iff _ _).1 h).1
  rw [c.tMat_val_of_lt hj] at h1
  have hK : c.o < c.K := by
    have := Nat.mul_pos c.bsz_pos (show 0 < c.nb from by unfold nb; have := c.P_pos; omega)
    unfold K
    omega
  unfold tMat at h1
  split_ifs at h1 with hW
  · simp at h1
  · simp only at h1
    omega

/-- The part of a direction w (in the Cholesky coordinates) on the forward uses of W. -/
def fwdDir (c : Cfg) (w : ℕ → ℝ) (a : ℕ) : Fin a → ℝ :=
  fun j => if cls c.tMat c.tTr j = cls c.tMat c.tTr (c.fIdx 0) then w j else 0

lemma fwdDir_cls {w : ℕ → ℝ} {a : ℕ} {j : Fin a} (h : fwdDir c w a j ≠ 0) (q : ℕ) :
    cls c.tMat c.tTr j = cls c.tMat c.tTr (c.fIdx q) := by
  unfold fwdDir at h
  by_cases hc : cls c.tMat c.tTr j = cls c.tMat c.tTr (c.fIdx 0)
  · exact hc.trans (c.cls_fIdx 0 q)
  · rw [if_neg hc] at h
    exact absurd rfl h

lemma fwdDir_of_lt_o {w : ℕ → ℝ} {a j : ℕ} (hj : j < c.o) (ha : j < a) : fwdDir c w a ⟨j, ha⟩ = 0 := by
  unfold fwdDir
  rw [if_neg (c.cls_ne_of_lt_o hj (c.o_le_fIdx 0))]

/-- The change of a forward G-var along a forward direction is its Cholesky row applied to the direction. -/
lemma fwdDir_sum (hact : c.act = Ops.relu) (hdact : c.dact = heav) {a q : ℕ} (w : ℕ → ℝ) (hq : c.fIdx q < a) :
    (∑ j : Fin a, if (j : ℕ) ≤ c.fIdx q then pg (θE a) 0 (c.fIdx q) j * fwdDir c w a j else 0)
      = ∑ j ∈ Finset.range (c.fIdx q + 1), c.cholL (c.fIdx q) j * w j := by
  simp only [fwdDir]
  rw [Fin.sum_univ_eq_sum_range (fun j => if j ≤ c.fIdx q then pg (θE a) 0 (c.fIdx q) j *
    (if cls c.tMat c.tTr j = cls c.tMat c.tTr (c.fIdx 0) then w j else 0) else 0) a]
  rw [← Finset.sum_subset (Finset.range_subset_range.2 (Nat.succ_le_of_lt hq))]
  · refine Finset.sum_congr rfl fun j hj => ?_
    have hjk : j ≤ c.fIdx q := Nat.lt_succ_iff.1 (Finset.mem_range.1 hj)
    rw [if_pos hjk, pg_star_cholL hact hdact hq hjk]
    by_cases hc : cls c.tMat c.tTr j = cls c.tMat c.tTr (c.fIdx 0)
    · rw [if_pos hc]
    · rw [if_neg hc]
      rcases hjk.lt_or_eq with h | h
      · rw [c.cholL_eq_zero_of_cls h (fun h' => hc (h'.trans (c.cls_fIdx q 0))), zero_mul, zero_mul]
      · exact absurd (h ▸ c.cls_fIdx q 0) hc
  · intro j _ hj
    rw [if_neg (fun h => hj (Finset.mem_range.2 (Nat.lt_succ_of_le h)))]

/-! ### Classes of the uses of W -/

lemma fIdx_le_fIdx {q r : ℕ} (h : q ≤ r) : c.fIdx q ≤ c.fIdx r := by
  rcases h.lt_or_eq with h | rfl
  · exact (c.fIdx_lt_fIdx h).le
  · exact le_rfl

lemma lt_of_fIdx_lt_fIdx {q r : ℕ} (h : c.fIdx q < c.fIdx r) : q < r := by
  by_contra h'
  have := c.fIdx_le_fIdx (not_lt.1 h')
  omega

lemma lt_of_bIdx_lt_fIdx {q' q : ℕ} (h : c.bIdx q' < c.fIdx q) : q' < q := by
  by_contra h'
  have := (c.fIdx_le_fIdx (not_lt.1 h')).trans_lt (c.fIdx_lt_bIdx q')
  omega

lemma lt_of_bIdx_lt_bIdx {q' q : ℕ} (h : c.bIdx q' < c.bIdx q) : q' < q := by
  by_contra h'
  rcases (not_lt.1 h').lt_or_eq with h'' | rfl
  · have := c.bIdx_lt_bIdx h''
    omega
  · exact lt_irrefl _ h

/-- The instructions of the class opposite to a forward use of W are transposed uses of batch sub-steps. -/
lemma bwd_of_opp_fwd {t r : ℕ} (hc : cls c.tMat c.tTr t = oppClass c.tMat c.tTr (c.fIdx r)) :
    ∃ q, t = c.bIdx q ∧ q < c.N ∧ c.ex q < c.B := by
  obtain ⟨hm, htr⟩ := (GenX.cls_eq_opp_iff _ _).1 hc
  rw [c.tMat_fIdx] at hm
  rw [c.tTr_fIdx] at htr
  exact c.bwd_of hm (Bool.eq_true_of_not_eq_false htr)

/-- The instructions of the class of a transposed use of W are transposed uses of batch sub-steps. -/
lemma bwd_of_cls_bwd {t q : ℕ} (hq : q < c.N) (hqB : c.ex q < c.B)
    (hc : cls c.tMat c.tTr t = cls c.tMat c.tTr (c.bIdx q)) : ∃ q', t = c.bIdx q' ∧ q' < c.N ∧ c.ex q' < c.B := by
  obtain ⟨hm, htr⟩ := (GenX.cls_eq_iff _ _).1 hc
  rw [c.tMat_bIdx hq hqB] at hm
  rw [c.tTr_bIdx hq hqB] at htr
  exact c.bwd_of hm htr

/-- The instructions of the class opposite to a transposed use of W are forward uses of W. -/
lemma fwd_of_opp_bwd {t q : ℕ} (hq : q < c.N) (hqB : c.ex q < c.B)
    (hc : cls c.tMat c.tTr t = oppClass c.tMat c.tTr (c.bIdx q)) : ∃ r, t = c.fIdx r := by
  obtain ⟨hm, htr⟩ := (GenX.cls_eq_opp_iff _ _).1 hc
  rw [c.tMat_bIdx hq hqB] at hm
  rw [c.tTr_bIdx hq hqB] at htr
  exact c.fwd_of hm (by simpa using htr)

section Batch

variable (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))

include hact hdact hl in
/-- **The batch quantities of the earlier steps are unchanged along a fresh forward direction.** If w is orthogonal
    (in the Cholesky coordinates) to the forward rows of the batch sub-steps before cut s, then moving the Gaussian
    row along the forward part of w changes neither the forward G-vars nor the backward directions of those
    sub-steps. -/
lemma batch_invariant {s a : ℕ} (hs : s < c.nb) (ha : c.fIdx s < a) (w : ℕ → ℝ)
    (hw : ∀ q < c.cut s, c.ex q < c.B → ∑ j ∈ Finset.range (c.fIdx q + 1), c.cholL (c.fIdx q) j * w j = 0)
    (ξ : Fin a → ℝ) (x : ℝ) : ∀ q < c.cut s, c.ex q < c.B →
      eg (ZE a (θE a) (ξ + x • fwdDir c w a)) (c.fIdx q) = eg (ZE a (θE a) ξ) (c.fIdx q) ∧
      sg (SE a (θE a) (ξ + x • fwdDir c w a)) 1 (c.bIdx q) = sg (SE a (θE a) ξ) 1 (c.bIdx q) := by
  intro q
  induction q using Nat.strong_induction_on with
  | _ q ih =>
  intro hqs hqB
  have hqs' : q < s := c.lt_of_cut hqs
  have hqN : q < c.N := c.rlt_N hqs hs
  have hqa : c.fIdx q < a := (c.fIdx_lt_fIdx hqs').trans ha
  have hba : c.bIdx q < a :=
    ((c.bIdx_lt_bS (Nat.lt_succ_self q)).trans_le (c.bS_le_bS hqs')).trans_le ((c.bS_le_fIdx s).trans ha.le)
  have ih' : ∀ q' < q, c.ex q' < c.B → eg (ZE a (θE a) (ξ + x • fwdDir c w a)) (c.fIdx q')
      = eg (ZE a (θE a) ξ) (c.fIdx q') ∧ sg (SE a (θE a) (ξ + x • fwdDir c w a)) 1 (c.bIdx q')
      = sg (SE a (θE a) ξ) 1 (c.bIdx q') := fun q' h hB => ih q' h (h.trans hqs) hB
  have hsum : (∑ j : Fin a, if j ≤ (⟨c.fIdx q, hqa⟩ : Fin a) then pg (θE a) 0 ((⟨c.fIdx q, hqa⟩ : Fin a) : ℕ) j
      * fwdDir c w a j else 0) = ∑ j ∈ Finset.range (c.fIdx q + 1), c.cholL (c.fIdx q) j * w j :=
    c.fwdDir_sum hact hdact w hqa
  have hZ : eg (ZE a (θE a) (ξ + x • fwdDir c w a)) (c.fIdx q) = eg (ZE a (θE a) ξ) (c.fIdx q) := by
    rw [eg_apply _ hqa, eg_apply _ hqa,
      zG_add_dir c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (θE a) (fun s t => pg_thetaStarG_one c.tMat c.tTr (fun _ => 1) _ _ a s t) ξ
        (fwdDir c w a) x ⟨c.fIdx q, hqa⟩ (fun j hj => c.fwdDir_cls hj q)
        (fun j hjk hjc => inv_or_zero hl hqa hjk (c.fIdx_lt_K (hqs'.trans hs))
          ((GenX.cls_eq_iff _ _).1 hjc).1.symm)
        (fun t htk htc hne => absurd (by
          obtain ⟨q', ht, -, hq'B⟩ := c.bwd_of_opp_fwd htc
          have hq'q : q' < q := c.lt_of_bIdx_lt_fIdx (ht ▸ htk)
          show sg _ 1 t = sg _ 1 t
          rw [ht]
          exact (ih' q' hq'q hq'B).2) hne),
      hsum, hw q hqs hqB, mul_zero, add_zero]
  refine ⟨hZ, ?_⟩
  rw [sg_dir_rec c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) hba (θE a),
    sg_dir_rec c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) hba (θE a)]
  have hinp : inpM (fun _ => 1) (pwFun c.tPhiE) (θE a) a (c.bIdx q) (ZE a (θE a) (ξ + x • fwdDir c w a))
      = inpM (fun _ => 1) (pwFun c.tPhiE) (θE a) a (c.bIdx q) (ZE a (θE a) ξ) := by
    have key : ∀ m u : Fin (c.bIdx q) → ℝ, pwFun c.tPhiE (c.bIdx q) m u = c.d2F (eg u) (eg m) q :=
      fun m u => by rw [pwFun_tPhiE hact hdact, c.tPhi_bIdx hqN hqB]
    unfold inpM
    rw [dif_pos hba.le, dif_pos hba.le, key, key]
    refine congrArg (fun y => 1 * y) ?_
    have hda : c.d < a := (c.d_lt_bIdx q).trans hba
    refine (c.h2F_congr_batch _ _ _ ?_ q hqB fun p hp hpB => ?_).2.2
    · rw [eg_castLE hba.le _ (c.d_lt_bIdx q), eg_castLE hba.le _ (c.d_lt_bIdx q), eg_apply _ hda, eg_apply _ hda,
        zE_col (c := c) le_rfl hda, Pi.add_apply, Pi.smul_apply, c.fwdDir_of_lt_o (Nat.lt_succ_self c.d) hda]
      simp only [zE_col (c := c) le_rfl hda, smul_eq_mul, mul_zero, add_zero]
    · have hpb : c.fIdx p < c.bIdx q := (c.fIdx_le_fIdx hp).trans_lt (c.fIdx_lt_bIdx q)
      rw [eg_castLE hba.le _ hpb, eg_castLE hba.le _ hpb]
      rcases hp.lt_or_eq with h | rfl
      · exact (ih' p h hpB).1
      · exact hZ
  rw [hinp]
  congr 2
  refine Finset.sum_congr rfl fun t _ => ?_
  split_ifs with htc
  · obtain ⟨q', ht, -, hq'B⟩ := c.bwd_of_cls_bwd hqN hqB htc
    have hq'q : q' < q := c.lt_of_bIdx_lt_bIdx (ht ▸ t.isLt)
    rw [ht]
    exact congrArg _ (ih' q' hq'q hq'B).2
  · rfl

end Batch

/-! ### The first step: forward positivity -/

section First

variable (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))

include hact hdact in
lemma cholL_eq_pw (i j : ℕ) : c.cholL i j = cholRec (cls c.tMat c.tTr)
    (GenX.gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) i (θE i)) i j := by
  unfold cholL GenX.cholK
  rw [pwFun_tPhiE hact hdact, pwFun_tPsiE hact hdact]

/-- In the first step h1 is linear in the first layer columns. -/
lemma h1F_first {s : ℕ} (hs : s < c.P) (u m : ℕ → ℝ) : c.h1F u m s = ∑ j : Fin c.d, c.X (c.ex s) j * u j := by
  have h0 : c.cut s = 0 := by
    unfold cut
    rw [Nat.div_eq_of_lt hs, Nat.mul_zero]
  have hr : ∀ r : Fin (c.cut s), False := fun r => by have := r.isLt; omega
  rw [h1F_eq, Finset.sum_eq_zero fun r _ => (hr r).elim, mul_zero, sub_zero]

include hact hdact hl in
/-- **Forward positivity at the first step.** The forward use of W on relu(h1_s) of a first-step sub-step with a
    nonzero input has a nonzero component on some earlier or own forward coordinate. -/
lemma fwd_step0 {s : ℕ} (hs : s < c.P) (hX : ∃ j : Fin c.d, c.X (c.ex s) j ≠ 0) :
    ∃ j ≤ c.fIdx s, c.cholL (c.fIdx s) j ≠ 0 := by
  have key : ∀ m u : Fin (c.fIdx s) → ℝ, pwFun c.tPhiE (c.fIdx s) m u = Ops.relu (c.h1F (eg u) (eg m) s) :=
    fun m u => by rw [pwFun_tPhiE hact hdact, c.tPhi_fIdx, hact]
  have hdk : c.d < c.fIdx s := c.d_lt_fIdx s
  generalize hk : c.fIdx s = k at key hdk ⊢
  set Γ := GenX.gramG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) k (θE k) with hΓdef
  let lin : (Fin k → ℝ) → ℝ := fun ξ => ∑ j : Fin c.d, c.X (c.ex s) j * ξ ⟨j, j.isLt.trans hdk⟩
  have hinp : ∀ ξ : Fin k → ℝ, inpM (fun _ => 1) (pwFun c.tPhiE) (θE k) k k (ZE k (θE k) ξ) = Ops.relu (lin ξ) := by
    intro ξ
    unfold inpM
    rw [dif_pos le_rfl, key, h1F_first hs]
    simp only [one_mul]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    have hjk : (j : ℕ) < k := j.isLt.trans hdk
    rw [eg_castLE le_rfl _ hjk, eg_apply _ hjk, zE_col (c := c) (Nat.le_of_lt j.isLt) hjk]
  have hpos : 0 < Γ k k := by
    have hint := (pb_inp_zG c.tMat c.tTr (fun _ => 1) (tPhiE_wf hl) (θE k) k).integrable_mul
      (pb_inp_zG c.tMat c.tTr (fun _ => 1) (tPhiE_wf hl) (θE k) k)
    have hlinc : Continuous lin := continuous_finset_sum _ fun j _ => continuous_const.mul (continuous_apply _)
    have hcont : Continuous fun ξ : Fin k → ℝ => Ops.relu (lin ξ) * Ops.relu (lin ξ) := by
      simp only [Ops.relu_real]
      exact (hlinc.max continuous_const).mul (hlinc.max continuous_const)
    simp only [hinp] at hint
    obtain ⟨j0, hj0⟩ := hX
    let ξ0 : Fin k → ℝ := fun i => if (i : ℕ) < c.d then c.X (c.ex s) i else 0
    have hlin : 0 < lin ξ0 := by
      have : lin ξ0 = ∑ j : Fin c.d, c.X (c.ex s) j * c.X (c.ex s) j :=
        Finset.sum_congr rfl fun j _ => by simp [ξ0, j.isLt]
      rw [this]
      exact Finset.sum_pos' (fun j _ => mul_self_nonneg _) ⟨j0, Finset.mem_univ _, mul_self_pos.2 hj0⟩
    have := isOpenPosMeasure_stdPi k
    have h := integral_pos_of_integrable_nonneg_nonzero (μ := stdPi k) (x := ξ0) hcont hint
      (fun ξ => mul_self_nonneg _) (by
        rw [Ops.relu_real, max_eq_left hlin.le]
        exact mul_self_ne_zero.2 hlin.ne')
    simp only [hΓdef, GenX.gramG, hinp]
    exact h
  by_cases h : ∃ t < k, cholRec (cls c.tMat c.tTr) Γ k t ≠ 0
  · obtain ⟨t, htk, hne⟩ := h
    exact ⟨t, htk.le, by rwa [cholL_eq_pw hact hdact]⟩
  · have h0 : ∀ t < k, cls c.tMat c.tTr t = cls c.tMat c.tTr k → cholRec (cls c.tMat c.tTr) Γ k t = 0 :=
      fun t ht _ => by_contra fun hne => h ⟨t, ht, hne⟩
    exact ⟨k, le_rfl, by rw [cholL_eq_pw hact hdact]; exact cholRec_diag_ne _ _ h0 hpos⟩

end First

/-! ### No atom of h2 -/

section H2

variable (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))

include hact hdact in
lemma eval_h1E_lpt (a r : ℕ) (ξ : Fin a → ℝ) :
    (c.h1E a r).eval (c.lpt a ξ) = c.h1F (eg (ZE a (θE a) ξ)) (eg (c.mst a)) r := by
  unfold lpt
  rw [limPt_eq, eval_h1E hact hdact]

include hact hdact in
lemma eval_h2E_lpt (a r : ℕ) (ξ : Fin a → ℝ) :
    (c.h2E a r).eval (c.lpt a ξ) = c.h2F (eg (ZE a (θE a) ξ)) (eg (c.mst a)) r := by
  unfold lpt
  rw [limPt_eq, eval_h2E hact hdact]

include hact hdact hl in
lemma measurable_h1_lpt (a r : ℕ) : Measurable fun ξ : Fin a → ℝ => c.h1F (eg (ZE a (θE a) ξ)) (eg (c.mst a)) r := by
  have h := measurable_eval_limPt (mat := c.tMat) (tr := c.tTr) (σ := fun _ => 1) (tPhiE_wf hl) (eψ := c.tPsiE)
    (K := c.K) (c.h1E a r) (wf_h1E a r)
  simpa only [← eval_h1E_lpt hact hdact] using h

include hact hdact hl in
lemma measurable_h2_lpt (a r : ℕ) : Measurable fun ξ : Fin a → ℝ => c.h2F (eg (ZE a (θE a) ξ)) (eg (c.mst a)) r := by
  have h := measurable_eval_limPt (mat := c.tMat) (tr := c.tTr) (σ := fun _ => 1) (tPhiE_wf hl) (eψ := c.tPsiE)
    (K := c.K) (c.h2E a r) (wf_h2E a hl r)
  simpa only [← eval_h2E_lpt hact hdact] using h

include hact hdact hl in
/-- Every sub-step has a direction giving its forward row a nonzero component: freshness for steps t ≥ 1, forward
    positivity at the first step. -/
lemma fwd_dir (hX : ∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0) (hF : c.FwdFresh) {s : ℕ} (hs : s < c.nb) :
    ∃ w : ℕ → ℝ, (c.η ≠ 0 → ∀ q < c.cut s, c.ex q < c.B →
      ∑ j ∈ Finset.range (c.fIdx q + 1), c.cholL (c.fIdx q) j * w j = 0) ∧
      ∑ j ∈ Finset.range (c.fIdx s + 1), c.cholL (c.fIdx s) j * w j ≠ 0 := by
  by_cases hP : c.P ≤ s
  · exact hF s hP hs
  · have hsP : s < c.P := not_le.1 hP
    obtain ⟨j, hj, hne⟩ := fwd_step0 hact hdact hl hsP (hX _ (by rw [ex]; exact (Nat.mod_lt _ c.P_pos)))
    refine ⟨fun i => if i = j then 1 else 0, fun _ q hq => absurd hq (by
      have : c.cut s = 0 := by
        unfold cut
        rw [Nat.div_eq_of_lt hsP, Nat.mul_zero]
      omega), ?_⟩
    simpa [Finset.sum_ite_eq, Finset.mem_range, Nat.lt_succ_of_le hj] using hne

include hact hdact hl in
/-- **h2_s has no atom at 0** (nonzero inputs, forward freshness): Fubini along a fresh forward direction, along which
    h2_s is affine with a nonzero slope while the batch quantities of the earlier steps do not move. -/
lemma null_h2 (hX : ∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0) (hF : c.FwdFresh) {a s : ℕ} (hs : s < c.nb)
    (ha : c.fIdx s < a) :
    stdPi a {ξ | c.h2F (eg (ZE a (θE a) ξ)) (eg (c.mst a)) s = 0} = 0 := by
  obtain ⟨w, hw, hA⟩ := fwd_dir hact hdact hl hX hF hs
  set A := ∑ j ∈ Finset.range (c.fIdx s + 1), c.cholL (c.fIdx s) j * w j with hAdef
  have hw'ne : fwdDir c w a ≠ 0 := fun h0 => hA (by
    rw [hAdef, ← c.fwdDir_sum hact hdact w ha]
    simp [h0])
  have hd : ∀ ξ : Fin a → ℝ, ∀ x : ℝ, eg (ZE a (θE a) (ξ + x • fwdDir c w a)) c.d = eg (ZE a (θE a) ξ) c.d := by
    intro ξ x
    have hda : c.d < a := (c.d_lt_fIdx s).trans ha
    rw [eg_apply _ hda, eg_apply _ hda, zE_col (c := c) le_rfl hda, zE_col (c := c) le_rfl hda, Pi.add_apply,
      Pi.smul_apply, c.fwdDir_of_lt_o (Nat.lt_succ_self c.d) hda, smul_eq_mul, mul_zero, add_zero]
  -- the forward G-var of s moves by x A
  have hZ : ∀ ξ : Fin a → ℝ, ∀ x : ℝ, eg (ZE a (θE a) (ξ + x • fwdDir c w a)) (c.fIdx s)
      = eg (ZE a (θE a) ξ) (c.fIdx s) + x * A := by
    intro ξ x
    have hsum : (∑ j : Fin a, if j ≤ (⟨c.fIdx s, ha⟩ : Fin a) then pg (θE a) 0 ((⟨c.fIdx s, ha⟩ : Fin a) : ℕ) j
        * fwdDir c w a j else 0) = A := c.fwdDir_sum hact hdact w ha
    rw [eg_apply _ ha, eg_apply _ ha,
      zG_add_dir c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (θE a) (fun s t => pg_thetaStarG_one c.tMat c.tTr (fun _ => 1) _ _ a s t) ξ
        (fwdDir c w a) x ⟨c.fIdx s, ha⟩ (fun j hj => c.fwdDir_cls hj s)
        (fun j hjk hjc => inv_or_zero hl ha hjk (c.fIdx_lt_K hs) ((GenX.cls_eq_iff _ _).1 hjc).1.symm)
        (fun t htk htc hne => ?_), hsum]
    obtain ⟨q, ht, hqN, hqB⟩ := c.bwd_of_opp_fwd htc
    have hqs : q < s := c.lt_of_bIdx_lt_fIdx (ht ▸ htk)
    have hcond : c.cut s ≤ q ∨ c.η = 0 := by
      by_cases hη : c.η = 0
      · exact Or.inr hη
      · refine Or.inl (not_lt.1 fun hq => hne ?_)
        show sg _ 1 t = sg _ 1 t
        rw [ht]
        exact (batch_invariant hact hdact hl hs ha w (hw hη) ξ x q hq hqB).2
    have hz : ∀ r, r ≤ s → q < r → pg (θE a) 2 (c.fIdx r) (c.bIdx q) = 0 := fun r hr hqr =>
      zdot_fwd_bwd hact hdact hl (hr.trans_lt hs) hqr
        (hcond.imp (fun h => (c.cut_mono hr).trans h) id) ((c.fIdx_le_fIdx hr).trans_lt ha)
    refine ⟨by rw [ht] at *; exact hz s le_rfl hqs, fun j htj hjk hjc => Or.inr ?_⟩
    obtain ⟨r, hr⟩ := c.cls_fwd hjc
    have hrs : r < s := c.lt_of_fIdx_lt_fIdx (hr ▸ hjk)
    have hqr : q < r := c.lt_of_bIdx_lt_fIdx (by rw [← hr, ← ht]; exact htj)
    show pg (θE a) 2 (j : ℕ) (t : ℕ) = 0
    rw [hr, ht]
    exact hz r hrs.le hqr
  refine stdPi_zero_null_of_dir hw'ne (measurable_h2_lpt hact hdact hl a s) fun ξ => ⟨A, c.h2F (eg (ZE a (θE a) ξ))
    (eg (c.mst a)) s, hA, fun x => ?_⟩
  by_cases hη : c.η = 0
  · rw [h2F_eq, h2F_eq, hη, zero_mul, zero_mul, sub_zero, sub_zero, hZ]
    ring
  · have h := c.h2F_sub_congr (eg (ZE a (θE a) (ξ + x • fwdDir c w a))) (eg (ZE a (θE a) ξ)) (eg (c.mst a)) s
      (hd ξ x) (fun p hp hpB => (batch_invariant hact hdact hl hs ha w (hw hη) ξ x p hp hpB).1)
    rw [hZ] at h
    linarith

end H2

/-! ### No atom of h1 -/

section H1

/-- The backward signal into the first layer, δx1_q = W₀ᵀδh2_q/√n − η Σ_(p<cut q) wt_p ⟨δh2_p, δh2_q⟩ act(h1_p). -/
def dx1 (c : Cfg) (u m : ℕ → ℝ) (q : ℕ) : ℝ :=
  u (c.bIdx q) - c.η * ∑ p ∈ Finset.range (c.cut q), c.wt (c.ex p) * (m (c.qIdx p q) * c.act (c.h1F u m p))

/-- h1_s is h1 one step earlier minus the update of the batch sub-steps of the last step. -/
lemma h1F_step {s : ℕ} (hs : c.P ≤ s) (u m : ℕ → ℝ) :
    c.h1F u m s = c.h1F u m (s - c.P) - c.η * ∑ q ∈ Finset.Ico (c.cut s - c.P) (c.cut s),
      (1 / (c.B : ℝ)) * c.gram (c.ex q) (c.ex s) * dx1 c u m q * (if c.ex q < c.B then c.dact (c.h1F u m q) else 0) := by
  rw [h1F_prev hs]
  congr 2
  refine Finset.sum_congr rfl fun q _ => ?_
  have hw : c.wt (c.ex q) = if c.ex q < c.B then 1 / (c.B : ℝ) else 0 := rfl
  rw [hw]
  unfold dx1
  split_ifs <;> ring

lemma dx1_sub_congr {q : ℕ} (hq : q < c.nb) (u u' m : ℕ → ℝ) (hu : ∀ i < c.bS (c.cut q), u i = u' i) :
    dx1 c u m q - u (c.bIdx q) = dx1 c u' m q - u' (c.bIdx q) := by
  unfold dx1
  rw [sub_sub_cancel_left, sub_sub_cancel_left]
  congr 2
  refine Finset.sum_congr rfl fun p hp => ?_
  have hpq : p < c.cut q := Finset.mem_range.1 hp
  have hpn : p < c.nb := (c.lt_of_cut hpq).trans hq
  rw [c.h1F_congr_cut u u' m m p hpn (fun i hi => hu i (hi.trans_le (c.bS_le_bS (c.cut_mono (c.lt_of_cut hpq).le))))
    fun _ _ => rfl]

/-- h1_p of a sub-step whose cut is before the moved coordinate does not move. -/
lemma h1F_update {a : ℕ} (θ : GenX.ParG a) (m : ℕ → ℝ) (ξ : Fin a → ℝ) (j : Fin a) (x : ℝ) {p : ℕ} (hp : p < c.nb)
    (hj : c.bS (c.cut p) ≤ j) :
    c.h1F (eg (zG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a θ (Function.update ξ j x))) m p
      = c.h1F (eg (zG c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) a θ ξ)) m p :=
  c.h1F_congr_cut _ _ m m p hp (fun _ hi => c.eg_zG_update_lt θ ξ j x (hi.trans_le hj)) fun _ _ => rfl

section Bwd

variable (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hl : ∀ b, Lip (c.dl b))

include hact hdact hl in
/-- **Moving the Gaussian coordinate of a backward use moves the backward G-vars of the later uses of the step by
    their Cholesky entries.** The earlier forward directions do not read it. -/
lemma zE_bwd_update {a q q' : ℕ} (hq : q < c.N) (hqB : c.ex q < c.B) (hq' : q' < c.N) (hq'B : c.ex q' < c.B)
    (hqq : c.cut q ≤ q') (hqa : c.bIdx q < a) (hq'a : c.bIdx q' < a) (ξ : Fin a → ℝ) (x : ℝ) :
    eg (ZE a (θE a) (Function.update ξ ⟨c.bIdx q', hq'a⟩ x)) (c.bIdx q)
      = eg (ZE a (θE a) ξ) (c.bIdx q) + (x - ξ ⟨c.bIdx q', hq'a⟩) * c.cholL (c.bIdx q) (c.bIdx q') := by
  set j : Fin a := ⟨c.bIdx q', hq'a⟩ with hj
  have hupd : ξ + (x - ξ j) • (Pi.single j 1 : Fin a → ℝ) = Function.update ξ j x := by
    funext i
    by_cases hi : i = j
    · subst hi
      simp
    · simp [hi]
  have hqnb : q < c.nb := by
    have : c.N < c.nb := by
      have := c.P_pos
      unfold nb
      omega
    omega
  rw [← hupd, eg_apply _ hqa, eg_apply _ hqa,
    zG_add_dir c.tMat c.tTr (fun _ => 1) (pwFun c.tPhiE) (θE a)
      (fun s t => pg_thetaStarG_one c.tMat c.tTr (fun _ => 1) _ _ a s t) ξ (Pi.single j 1) (x - ξ j) ⟨c.bIdx q, hqa⟩
      (fun i hi => by
        have : i = j := by
          by_contra h
          exact hi (by simp [h])
        subst this
        exact c.cls_bIdx hq' hq'B hq hqB)
      (fun i hik hic => inv_or_zero hl hqa hik (c.bIdx_lt_K hqnb) ((GenX.cls_eq_iff _ _).1 hic).1.symm)
      (fun t htk htc hne => absurd (by
        obtain ⟨r, ht⟩ := c.fwd_of_opp_bwd hq hqB htc
        have hrq : r ≤ q := by
          by_contra h
          have := c.bIdx_lt_fIdx (not_le.1 h)
          have := htk
          simp only [Fin.lt_def, ht] at this
          omega
        have h := c.sg_fwd_update hact hdact r (hrq.trans_lt hqnb) (θE a)
          ((c.fIdx_le_fIdx hrq).trans_lt (c.fIdx_lt_bIdx q) |>.trans hqa) j
          (Or.inl ((c.bS_le_bS ((c.cut_mono hrq).trans hqq)).trans ((c.bS_le_fIdx q').trans (c.fIdx_lt_bIdx q').le))) ξ x
        rw [← hupd] at h
        show sg _ 1 t = sg _ 1 t
        rw [ht]
        exact h) hne)]
  have hsum : (∑ i : Fin a, if i ≤ (⟨c.bIdx q, hqa⟩ : Fin a) then pg (θE a) 0 ((⟨c.bIdx q, hqa⟩ : Fin a) : ℕ) i *
      (Pi.single j 1 : Fin a → ℝ) i else 0) = c.cholL (c.bIdx q) (c.bIdx q') := by
    rw [Fintype.sum_eq_single j (fun i hi => by simp [hi])]
    simp only [Pi.single_eq_same, mul_one]
    split_ifs with h
    · exact pg_star_cholL hact hdact hqa (by simpa [hj] using h)
    · exact (c.cholL_eq_zero_of_lt (by simpa [Fin.le_def, hj] using h)).symm
  rw [hsum, mul_comm]

lemma cut_of_mem {s q : ℕ} (hs : c.P ≤ s) (h1 : c.cut s - c.P ≤ q) (h2 : q < c.cut s) : c.cut q = c.cut s - c.P := by
  obtain ⟨m, hm⟩ : ∃ m, s / c.P = m + 1 := ⟨s / c.P - 1, by
    have := Nat.div_pos hs c.P_pos
    omega⟩
  have hcs : c.cut s = c.P * m + c.P := by
    unfold cut
    rw [hm, Nat.mul_succ]
  have hq : q / c.P = m := by
    refine Nat.div_eq_of_lt_le ?_ ?_
    · rw [Nat.mul_comm]
      omega
    · rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
      omega
  have hcq : c.cut q = c.P * m := by
    unfold cut
    rw [hq]
  omega

include hact hdact hl in
/-- **h1_s along the Gaussian coordinate of a backward use of the last step.** On a sign pattern S of the last
    step's batch sub-steps, h1_s is h1 one step earlier (unmoved) minus the update of the sub-steps in S, whose
    backward signals move along the coordinate by their Cholesky entries. -/
lemma h1F_bwd_update {a s q' : ℕ} (hs : c.P ≤ s) (hsn : s < c.nb) (hsa : c.bS (c.cut s) ≤ a)
    (S : Finset ℕ) (hS : ∀ q ∈ S, c.cut s - c.P ≤ q ∧ q < c.cut s ∧ c.ex q < c.B)
    (hq' : c.cut s - c.P ≤ q' ∧ q' < c.cut s ∧ c.ex q' < c.B) (hq'a : c.bIdx q' < a) (ξ : Fin a → ℝ) (x : ℝ)
    (hpat : ∀ q ∈ Finset.Ico (c.cut s - c.P) (c.cut s), (if c.ex q < c.B then
      heav (c.h1F (eg (ZE a (θE a) (Function.update ξ ⟨c.bIdx q', hq'a⟩ x))) (eg (c.mst a)) q) else 0)
      = if q ∈ S then 1 else 0) :
    c.h1F (eg (ZE a (θE a) (Function.update ξ ⟨c.bIdx q', hq'a⟩ x))) (eg (c.mst a)) s
      = c.h1F (eg (ZE a (θE a) ξ)) (eg (c.mst a)) (s - c.P) - c.η * ∑ q ∈ S, (1 / (c.B : ℝ)) *
        c.gram (c.ex q) (c.ex s) * (dx1 c (eg (ZE a (θE a) ξ)) (eg (c.mst a)) q
          + (x - ξ ⟨c.bIdx q', hq'a⟩) * c.cholL (c.bIdx q) (c.bIdx q')) := by
  set j : Fin a := ⟨c.bIdx q', hq'a⟩ with hj
  have hjb : c.bS (c.cut s - c.P) ≤ j := (c.bS_le_bS hq'.1).trans ((c.bS_le_fIdx q').trans (c.fIdx_lt_bIdx q').le)
  have hsPn : s - c.P < c.nb := by omega
  have hcsN : c.cut s ≤ c.N := c.cut_le_N hsn
  rw [h1F_step hs, c.h1F_update (θE a) _ ξ j x hsPn (by rw [c.cut_sub hs]; exact hjb)]
  congr 2
  have hSI : S ⊆ Finset.Ico (c.cut s - c.P) (c.cut s) := fun q hq =>
    Finset.mem_Ico.2 ⟨(hS q hq).1, (hS q hq).2.1⟩
  rw [← Finset.sum_subset hSI (fun q hqI hqS => ?_)]
  · refine Finset.sum_congr rfl fun q hq => ?_
    obtain ⟨hq1, hq2, hqB⟩ := hS q hq
    have hqN : q < c.N := hq2.trans_le hcsN
    have hqn : q < c.nb := (hqN.trans (by have := c.P_pos; unfold nb; omega))
    have hcq : c.cut q = c.cut s - c.P := c.cut_of_mem hs hq1 hq2
    have hcq' : c.cut q ≤ q' := hcq ▸ hq'.1
    have hqa : c.bIdx q < a := (c.bIdx_lt_bS (Nat.lt_succ_self q)).trans_le ((c.bS_le_bS hq2).trans hsa)
    have hbs : c.bS (c.cut q) ≤ j := hcq ▸ hjb
    have hz := c.zE_bwd_update hact hdact hl hqN hqB (hq'.2.1.trans_le hcsN) hq'.2.2 hcq' hqa hq'a ξ x
    have hd := c.dx1_sub_congr hqn (eg (ZE a (θE a) (Function.update ξ j x))) (eg (ZE a (θE a) ξ)) (eg (c.mst a))
      (fun i hi => c.eg_zG_update_lt (θE a) ξ j x (hi.trans_le hbs))
    have hpq := hpat q (Finset.mem_Ico.2 ⟨hq1, hq2⟩)
    rw [if_pos hq] at hpq
    rw [hdact, hpq]
    have hd' : dx1 c (eg (ZE a (θE a) (Function.update ξ j x))) (eg (c.mst a)) q
        = dx1 c (eg (ZE a (θE a) ξ)) (eg (c.mst a)) q + (x - ξ j) * c.cholL (c.bIdx q) (c.bIdx q') := by
      rw [hz] at hd
      linarith
    rw [hd']
    ring
  · have := hpat q hqI
    rw [if_neg hqS] at this
    rw [hdact, this, mul_zero]

include hact hdact hl in
/-- **h1_s has no atom at 0** (nonzero inputs, backward freshness): by induction on s, Fubini over the Gaussian
    coordinate of a fresh backward use on each sign pattern of the last step's batch sub-steps. -/
lemma null_h1 (hX : ∀ b < c.P, ∃ j : Fin c.d, c.X b j ≠ 0) (hB : c.BwdFresh) {a : ℕ} :
    ∀ s < c.nb, c.bS (c.cut s) ≤ a →
      stdPi a {ξ | c.h1F (eg (ZE a (θE a) ξ)) (eg (c.mst a)) s = 0} = 0 := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro hs hsa
  have hmeas : ∀ r, Measurable fun ξ : Fin a → ℝ => c.h1F (eg (ZE a (θE a) ξ)) (eg (c.mst a)) r :=
    fun r => measurable_h1_lpt hact hdact hl a r
  by_cases hA : c.η = 0 ∨ s < c.P
  · -- linear in the first layer columns
    have hda : c.d < a := (Nat.lt_succ_self c.d).trans_le ((c.o_le_bS (c.cut s)).trans hsa)
    have hform : ∀ ξ : Fin a → ℝ, c.h1F (eg (ZE a (θE a) ξ)) (eg (c.mst a)) s
        = ∑ j : Fin c.d, c.X (c.ex s) j * ξ ⟨j, j.isLt.trans hda⟩ := fun ξ => by
      rw [show c.h1F (eg (ZE a (θE a) ξ)) (eg (c.mst a)) s = ∑ j : Fin c.d, c.X (c.ex s) j *
        eg (ZE a (θE a) ξ) j from hA.elim (fun h => c.h1F_eta0 h _ _ s) (fun h => h1F_first h _ _)]
      refine Finset.sum_congr rfl fun j _ => ?_
      have hjk : (j : ℕ) < a := j.isLt.trans hda
      rw [eg_apply _ hjk, zE_col (c := c) (Nat.le_of_lt j.isLt) hjk]
    obtain ⟨j0, hj0⟩ := hX (c.ex s) (Nat.mod_lt _ c.P_pos)
    set j0' : Fin a := ⟨j0, j0.isLt.trans hda⟩ with hj0'
    refine stdPi_zero_null_of_affine j0' (hmeas s) fun ξ => ⟨c.X (c.ex s) j0, c.h1F (eg (ZE a (θE a) ξ))
      (eg (c.mst a)) s - c.X (c.ex s) j0 * ξ j0', hj0, fun x => ?_⟩
    rw [hform, hform]
    have hterm : ∀ j : Fin c.d, c.X (c.ex s) j * Function.update ξ j0' x ⟨j, j.isLt.trans hda⟩
        = c.X (c.ex s) j * ξ ⟨j, j.isLt.trans hda⟩ + if j = j0 then c.X (c.ex s) j * (x - ξ j0') else 0 := by
      intro j
      by_cases hj : j = j0
      · subst hj
        simp [hj0']
        ring
      · have : (⟨j, j.isLt.trans hda⟩ : Fin a) ≠ j0' := fun h => hj (Fin.ext (by simpa [hj0'] using congrArg Fin.val h))
        simp [Function.update_of_ne this, hj]
    rw [Finset.sum_congr rfl fun j _ => hterm j, Finset.sum_add_distrib, Finset.sum_ite_eq' Finset.univ j0]
    simp only [Finset.mem_univ, if_true]
    ring
  · obtain ⟨hη, hP⟩ := not_or.1 hA
    replace hP := not_lt.1 hP
    classical
    set I := Finset.Ico (c.cut s - c.P) (c.cut s) with hI
    set F : ℕ → (Fin a → ℝ) → ℝ := fun r ξ => c.h1F (eg (ZE a (θE a) ξ)) (eg (c.mst a)) r with hF
    set g : ℕ → (Fin a → ℝ) → ℝ := fun q ξ => if c.ex q < c.B then heav (F q ξ) else 0 with hgdef
    have hg : ∀ q, Measurable (g q) := fun q => by
      by_cases h : c.ex q < c.B
      · simp only [hgdef, if_pos h]
        exact measurable_heav.comp (hmeas q)
      · simp only [hgdef, if_neg h]
        exact measurable_const
    have hg01 : ∀ q ξ, g q ξ = 0 ∨ g q ξ = 1 := fun q ξ => by
      simp only [hgdef, heav]
      split_ifs <;> simp
    have hsP : s - c.P < s := by
      have := c.P_pos
      omega
    have hZ0 : stdPi a {ξ | F (s - c.P) ξ = 0} = 0 := ih (s - c.P) hsP (by omega)
      (by rw [c.cut_sub hP]; exact (c.bS_le_bS (Nat.sub_le _ _)).trans hsa)
    set Cond : Finset ℕ → Prop := fun S => (∀ q ∈ S, c.ex q < c.B) ∧ ∃ q ∈ S, c.gram (c.ex q) (c.ex s) ≠ 0
      with hCond
    set Piece : Finset ℕ → Set (Fin a → ℝ) :=
      fun S => {ξ | (∀ q ∈ I, g q ξ = if q ∈ S then 1 else 0) ∧ F s ξ = 0} with hPiece
    have hsub : {ξ | F s ξ = 0} ⊆ {ξ | F (s - c.P) ξ = 0} ∪ ⋃ S ∈ I.powerset.filter Cond, Piece S := by
      intro ξ hξ
      set S0 := I.filter (fun q => g q ξ = 1) with hS0def
      have hS0 : ∀ q ∈ I, g q ξ = if q ∈ S0 then 1 else 0 := fun q hq => by
        rcases hg01 q ξ with h | h
        · have : q ∉ S0 := fun hm => by
            have := (Finset.mem_filter.1 hm).2
            rw [h] at this
            exact zero_ne_one this
          rw [if_neg this, h]
        · rw [if_pos (Finset.mem_filter.2 ⟨hq, h⟩), h]
      by_cases hex : ∃ q ∈ S0, c.gram (c.ex q) (c.ex s) ≠ 0
      · right
        simp only [Set.mem_iUnion]
        refine ⟨S0, Finset.mem_filter.2 ⟨Finset.mem_powerset.2 (Finset.filter_subset _ _), fun q hq => ?_, hex⟩,
          hS0, hξ⟩
        by_contra hB'
        have := (Finset.mem_filter.1 hq).2
        simp only [hgdef, if_neg hB'] at this
        exact zero_ne_one this
      · left
        have h := c.h1F_step hP (eg (ZE a (θE a) ξ)) (eg (c.mst a))
        have hsum : ∑ q ∈ I, (1 / (c.B : ℝ)) * c.gram (c.ex q) (c.ex s) * dx1 c (eg (ZE a (θE a) ξ)) (eg (c.mst a)) q
            * (if c.ex q < c.B then c.dact (c.h1F (eg (ZE a (θE a) ξ)) (eg (c.mst a)) q) else 0) = 0 := by
          refine Finset.sum_eq_zero fun q hq => ?_
          have hfac : (if c.ex q < c.B then c.dact (c.h1F (eg (ZE a (θE a) ξ)) (eg (c.mst a)) q) else 0) = g q ξ := by
            simp only [hgdef, hF, hdact]
          rw [hfac, hS0 q hq]
          by_cases hqS : q ∈ S0
          · have : c.gram (c.ex q) (c.ex s) = 0 := by
              by_contra hne
              exact hex ⟨q, hqS, hne⟩
            rw [if_pos hqS, this]
            ring
          · rw [if_neg hqS, mul_zero]
        rw [hsum, mul_zero, sub_zero] at h
        show F (s - c.P) ξ = 0
        have hξ' : c.h1F (eg (ZE a (θE a) ξ)) (eg (c.mst a)) s = 0 := hξ
        rw [hξ'] at h
        exact h.symm
    have hpiece : ∀ S ∈ I.powerset.filter Cond, stdPi a (Piece S) = 0 := by
      intro S hSm
      obtain ⟨hSI', hc⟩ := Finset.mem_filter.1 hSm
      obtain ⟨hSB, hSg⟩ : (∀ q ∈ S, c.ex q < c.B) ∧ ∃ q ∈ S, c.gram (c.ex q) (c.ex s) ≠ 0 := hc
      have hSI : S ⊆ I := Finset.mem_powerset.1 hSI'
      have hSbat : ∀ q ∈ S, c.cut s - c.P ≤ q ∧ q < c.cut s ∧ c.ex q < c.B := fun q hq =>
        ⟨(Finset.mem_Ico.1 (hSI hq)).1, (Finset.mem_Ico.1 (hSI hq)).2, hSB q hq⟩
      obtain ⟨q', hq'1, hq'2, hq'B, hR⟩ := hB hη s hP hs S hSbat hSg
      have hq'a : c.bIdx q' < a :=
        (c.bIdx_lt_bS (Nat.lt_succ_self q')).trans_le ((c.bS_le_bS hq'2).trans hsa)
      set j : Fin a := ⟨c.bIdx q', hq'a⟩ with hj
      set R := ∑ q ∈ S, c.gram (c.ex q) (c.ex s) * c.cholL (c.bIdx q) (c.bIdx q') with hRdef
      have hPm : MeasurableSet (Piece S) := by
        have : Piece S = (⋂ q ∈ I, {ξ | g q ξ = if q ∈ S then 1 else 0}) ∩ {ξ | F s ξ = 0} := by
          ext ξ
          simp [hPiece, Set.mem_iInter]
        rw [this]
        exact (Finset.measurableSet_biInter I fun q _ => measurableSet_eq_fun (hg q) measurable_const).inter
          (hmeas s (measurableSet_singleton 0))
      have hB0 : (c.B : ℝ) ≠ 0 := Nat.cast_ne_zero.2 c.hB.ne'
      refine stdPi_null_of_affine j hPm fun ξ => ⟨-(c.η / c.B * R), F (s - c.P) ξ - c.η * ∑ q ∈ S,
        (1 / (c.B : ℝ)) * c.gram (c.ex q) (c.ex s) * dx1 c (eg (ZE a (θE a) ξ)) (eg (c.mst a)) q
        + c.η / c.B * R * ξ j, neg_ne_zero.2 (mul_ne_zero (div_ne_zero hη hB0) hR), fun x hx => ?_⟩
      have key := c.h1F_bwd_update hact hdact hl hP hs hsa S hSbat ⟨hq'1, hq'2, hq'B⟩ hq'a ξ x
        (fun q hq => hx.1 q hq)
      have h0 : c.h1F (eg (ZE a (θE a) (Function.update ξ j x))) (eg (c.mst a)) s = 0 := hx.2
      rw [key] at h0
      have hexp : ∑ q ∈ S, (1 / (c.B : ℝ)) * c.gram (c.ex q) (c.ex s) * (dx1 c (eg (ZE a (θE a) ξ)) (eg (c.mst a)) q
          + (x - ξ j) * c.cholL (c.bIdx q) (c.bIdx q'))
          = ∑ q ∈ S, (1 / (c.B : ℝ)) * c.gram (c.ex q) (c.ex s) * dx1 c (eg (ZE a (θE a) ξ)) (eg (c.mst a)) q
            + (x - ξ j) / c.B * R := by
        rw [hRdef, Finset.mul_sum, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun q _ => by ring
      rw [hexp] at h0
      linear_combination h0
    have hU : stdPi a (⋃ S ∈ I.powerset.filter Cond, Piece S) = 0 :=
      le_antisymm ((measure_biUnion_finset_le _ _).trans (Finset.sum_eq_zero hpiece).le) zero_le
    exact measure_mono_null hsub (measure_union_null hZ0 hU)

end Bwd


end H1

end Cfg

end TensorEngine.BatchLimit
