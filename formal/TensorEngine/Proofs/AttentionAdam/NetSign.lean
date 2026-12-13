/- The step-1 limit output at position 0 has the sign of −η⟨x_0, k_0⟩ (`out10_sign`), on the net's limit rows.

   The step-0 limit rows are Cholesky rows of the limit Gram matrix (`pRow_chol`): the W_V and step-0 W_O rows are
   linear in the Gaussian row, the transposed row v̂_0 = L ξ_(bO 0), and the step-1 W_O row at position 0 adds one
   Onsager term through the step-0 transposed use. Pivots: the W_V and step-0 W_O uses from the independence of the
   tokens, the transposed use from its input v_0 = ξ_rd. -/
import TensorEngine.Proofs.AttentionAdam.NetPivot
import TensorEngine.Proofs.Programs.General.X.YLogistic

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.AsNet

open AdamNet GenX AttnNet Ops

variable {S d : ℕ} {c : Cfg S d} {T : ℕ}

lemma jpl (hc : Reg c) : JointPL ((net c).idealPhi ((net c).Ostar T)) :=
  Net.jointPL_idealPhi (net_reg hc) (Net.outerPL_star T (net_reg hc).pw)

/-! ### Instructions, slots and classes -/

lemma rk_lt {a b : Tg S} (h : Tg.rk a < Tg.rk b) : (net c).N.rk a < (net c).N.rk b := by
  simpa [net, AttnNet.Numbering.ofKey] using h

lemma ins_v (q : Fin S) : (net c).ins (.v q) = .fwd 2 (Hs c q) := rfl

lemma ins_Y (q : Fin S) : (net c).ins (.Y q) = .fwd 3 (.row (.A q)) := rfl

lemma ins_bO : (net c).ins .bO = .bwd 3 (.vpar rdV) := rfl

lemma bwd_tag {a : Tg S} {k : Mt} {e : RE (Tg S) (Vc d)} (h : (net c).ins a = .bwd k e) : a = .bO ∧ k = 3 := by
  cases a <;> simp [net, ins] at h
  exact ⟨rfl, h.1.symm⟩

lemma fwd2_tag {a : Tg S} {e : RE (Tg S) (Vc d)} (h : (net c).ins a = .fwd 2 e) : ∃ q, a = .v q := by
  cases a <;> simp [net, ins] at h
  exact ⟨_, rfl⟩

lemma fwd3_tag {a : Tg S} {e : RE (Tg S) (Vc d)} (h : (net c).ins a = .fwd 3 e) : ∃ q, a = .Y q := by
  cases a <;> simp [net, ins] at h
  exact ⟨_, rfl⟩

lemma slot_le_slot (a : Tg S) {r t : ℕ} (h : r ≤ t) : (net c).slot a r ≤ (net c).slot a t := by
  unfold Net.slot
  have := Nat.mul_le_mul_right (Fintype.card (Tg S)) h
  omega

lemma slot_Y0_lt_bO (p : Fin S) : (net c).slot (.Y p) 0 < (net c).slot .bO 0 :=
  Net.slot_lt_slot_rk (rk_lt (by simp [Tg.rk])) 0

lemma slot_v0_lt_bO (q : Fin S) : (net c).slot (.v q) 0 < (net c).slot .bO 0 :=
  Net.slot_lt_slot_rk (rk_lt (by simp [Tg.rk])) 0

lemma slot_Y1_lt_bO (p : Fin S) (t : ℕ) : (net c).slot (.Y p) t < (net c).slot .bO t :=
  Net.slot_lt_slot_rk (rk_lt (by simp [Tg.rk])) t

lemma slot_bO_lt_Y1 (p : Fin S) : (net c).slot .bO 0 < (net c).slot (.Y p) 1 :=
  Net.slot_lt_slot_step (net := net c) one_pos (.Y p) .bO

lemma slot_Y0_lt_Y1 (p q : Fin S) : (net c).slot (.Y p) 0 < (net c).slot (.Y q) 1 :=
  Net.slot_lt_slot_step (net := net c) one_pos (.Y q) (.Y p)

/-- The opposite class of a forward use of k consists of transposed uses of k. -/
lemma opp_fwd {a : Tg S} {k : Mt} {e : RE (Tg S) (Vc d)} (ha : (net c).ins a = .fwd k e) {t s : ℕ}
    (h : cls ((net c).pMat T) (net c).pTr s = oppClass ((net c).pMat T) (net c).pTr ((net c).slot a t)) :
    ∃ b r e', s = (net c).slot b r ∧ (net c).ins b = .bwd k e' := by
  obtain ⟨hm, htr⟩ := (cls_eq_opp_iff _ _).1 h
  rw [Net.pMat_fwd T ha] at hm
  rw [Net.pTr_fwd ha] at htr
  obtain ⟨b, r, e', rfl, hb⟩ := Net.use_of_mat hm
  rcases hb with ⟨-, h0⟩ | ⟨hb, -⟩
  · exact absurd h0 htr
  · exact ⟨b, r, e', rfl, hb⟩

/-- The first transposed use of W_O has no earlier use of its class. -/
lemma cls_bO_first : ∀ s < (net c).slot .bO 0,
    cls ((net c).pMat T) (net c).pTr s ≠ cls ((net c).pMat T) (net c).pTr ((net c).slot .bO 0) := by
  intro s hs hcl
  obtain ⟨hm, htr⟩ := (cls_eq_iff _ _).1 hcl
  rw [Net.pMat_bwd T ins_bO] at hm
  rw [Net.pTr_bwd ins_bO] at htr
  obtain ⟨a, t, e, rfl, ha⟩ := Net.use_of_mat hm
  rcases ha with ⟨-, h0⟩ | ⟨ha, -⟩
  · exact absurd htr (by simp [h0])
  · obtain ⟨rfl, -⟩ := bwd_tag ha
    exact absurd hs (not_lt.2 (slot_le_slot .bO (Nat.zero_le t)))

/-- The step-0 forward uses of W_V have no opposite-class use below them. -/
lemma no_opp_v (q : Fin S) : ∀ t < (net c).slot (.v q) 0,
    cls ((net c).pMat T) (net c).pTr t ≠ oppClass ((net c).pMat T) (net c).pTr ((net c).slot (.v q) 0) := by
  intro t _ h
  obtain ⟨b, r, e', -, hb⟩ := opp_fwd (ins_v q) h
  exact absurd (bwd_tag hb).2 (by decide)

lemma no_opp_Y0 (p : Fin S) : ∀ t < (net c).slot (.Y p) 0,
    cls ((net c).pMat T) (net c).pTr t ≠ oppClass ((net c).pMat T) (net c).pTr ((net c).slot (.Y p) 0) := by
  intro t ht h
  obtain ⟨r, rfl⟩ := opp_Y T p 0 h
  exact absurd ht (not_lt.2 ((slot_Y0_lt_bO p).le.trans (slot_le_slot .bO (Nat.zero_le r))))

/-- The only opposite-class use below the step-1 forward use of W_O at p is the first transposed use. -/
lemma opp_Y1 (p : Fin S) : ∀ t < (net c).slot (.Y p) 1,
    cls ((net c).pMat T) (net c).pTr t = oppClass ((net c).pMat T) (net c).pTr ((net c).slot (.Y p) 1) →
      t = (net c).slot .bO 0 := by
  intro t ht h
  obtain ⟨r, rfl⟩ := opp_Y T p 1 h
  rcases Nat.eq_zero_or_pos r with rfl | hr
  · rfl
  · exact absurd ht (not_lt.2 (((slot_Y1_lt_bO p 1).le).trans (slot_le_slot .bO hr)))

lemma cls_bO_opp_Y1 (p : Fin S) : cls ((net c).pMat T) (net c).pTr ((net c).slot .bO 0) =
    oppClass ((net c).pMat T) (net c).pTr ((net c).slot (.Y p) 1) := by
  rw [cls_eq_opp_iff, Net.pMat_bwd T ins_bO, Net.pMat_fwd T (ins_Y p), Net.pTr_bwd ins_bO, Net.pTr_fwd (ins_Y p)]
  simp

/-- The Cholesky row of a use is zero on the free vector inits. -/
lemma pL_vslot {a : Tg S} {t : ℕ} {k : Mt} {e : RE (Tg S) (Vc d)}
    (h : (net c).ins a = .fwd k e ∨ (net c).ins a = .bwd k e) (v : Vc d) :
    (net c).pL T ((net c).slot a t) ((net c).vslot v) = 0 :=
  cholRec_lt_ne _ _ (Net.vslot_lt_slot v a t) fun hcl => by
    obtain ⟨hm, -⟩ := (cls_eq_iff _ _).1 hcl
    rw [Net.pMat_not_use (Net.not_useAt_vslot v), Net.pMat_slot_use h] at hm
    exact Net.matIdx_ne_freshIdx _ _ hm.symm

end TensorEngine.Programs.AttentionAdam.AsNet
