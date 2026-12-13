/- The step-1 limit output at position 0 has the sign of −η⟨x_0, k_0⟩ (`out10_sign`), on the net's limit rows.

   The step-0 limit rows are Cholesky rows of the limit Gram matrix (`pRow_chol`): the W_V and step-0 W_O rows are
   linear in the Gaussian row, the transposed row v̂_0 = L ξ_(bO 0), and the step-1 W_O row at position 0 adds one
   Onsager term through the step-0 transposed use. Pivots: the W_V and step-0 W_O uses from the independence of the
   tokens, the transposed use from its input v_0 = ξ_rd. -/
import TensorEngine.Proofs.AdamNet.SupportTr
import TensorEngine.Proofs.AttentionAdam.NetLimit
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

/-! ### The step-0 rows -/

lemma plx_pRow (hc : Reg c) (u b : ℕ) : Plx fun ξ : Fin u → ℝ => (net c).pRow T u ξ b := by
  dsimp only [Net.pRow, eg]
  by_cases hb : b < u
  · simp only [hb, ↓reduceDIte]
    obtain ⟨L, p, hpl⟩ := LocPL.pl_at (locPL_comp_zGM ((net c).pMat T) (net c).pTr (fun _ => 1)
      ((net c).idealPhi ((net c).Ostar T)) (jpl hc) ((net c).pTh T u) (Programs.pseudoLipschitz_coord ⟨b, hb⟩))
    exact LocPL.of_pl hpl
  · simp only [hb, ↓reduceDIte]
    exact plx_const 0

variable (c T) in
/-- The readout coordinate of the limit row. -/
abbrev rdK : Fin ((net c).K T) := ⟨(net c).vslot rdV, Net.vslot_lt_K T rdV⟩

/-- A free init's limit row is its Gaussian coordinate. -/
lemma pRow_vslot (v : Vc d) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).pRow T ((net c).K T) ξ ((net c).vslot v) = ξ ⟨(net c).vslot v, Net.vslot_lt_K T v⟩ :=
  Net.uStar_vslot (Of := (net c).Ostar T) v ξ

lemma reR_Hs_lim {Of : (net c).OuterFns} (t : ℕ) (p : Fin S) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).reR ((net c).uStar T Of ξ) ((net c).zStar T Of ξ) t (Hs c p) = tokLim c T p ξ :=
  (reR_Hs _ _ t p).trans (sum_congr rfl fun a _ => by rw [Net.uStar_vslot])

/-- The limit input of the step-0 transposed use is the readout coordinate: v_0 = ξ_rd. -/
lemma inp_bO0 (ξ : Fin ((net c).K T) → ℝ) :
    (net c).pInp T ((net c).K T) ((net c).slot .bO 0) ξ = ξ (rdK c T) := by
  rw [Net.pInp, Net.inpM_stage net_wf (Net.slot_lt_K (Nat.zero_le T) _).le, Net.phiR_bwd ins_bO, Net.reR_vpar,
    Net.vparR_zero]
  exact pRow_vslot rdV ξ

/-- The limit input of the step-0 W_V use at q is the token H_q. -/
lemma inp_V (q : Fin S) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).pInp T ((net c).K T) ((net c).slot (.v q) 0) ξ = tokLim c T q ξ := by
  rw [Net.pInp, Net.inpM_stage net_wf (Net.slot_lt_K (Nat.zero_le T) _).le, Net.phiR_fwd (ins_v q), reR_Hs]
  exact sum_congr rfl fun a _ => by rw [pRow_vslot]

lemma row_V (hc : Reg c) (q : Fin S) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).pRow T ((net c).K T) ξ ((net c).slot (.v q) 0) =
      ∑ j : Fin ((net c).K T), (net c).pL T ((net c).slot (.v q) 0) j * ξ j :=
  Net.pRow_chol_none (jpl hc) (Net.slot_lt_K (Nat.zero_le T) _) (no_opp_v q) ξ

lemma row_Y0 (hc : Reg c) (p : Fin S) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).pRow T ((net c).K T) ξ ((net c).slot (.Y p) 0) =
      ∑ j : Fin ((net c).K T), (net c).pL T ((net c).slot (.Y p) 0) j * ξ j :=
  Net.pRow_chol_none (jpl hc) (Net.slot_lt_K (Nat.zero_le T) _) (no_opp_Y0 p) ξ

/-- The step-1 W_O row at p: the linear part and one Onsager term through the step-0 transposed use. -/
lemma row_Y1 (hc : Reg c) (hT : 1 ≤ T) (p : Fin S) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).pRow T ((net c).K T) ξ ((net c).slot (.Y p) 1) =
      ∑ j : Fin ((net c).K T), (net c).pL T ((net c).slot (.Y p) 1) j * ξ j +
        (net c).pCov T ((net c).slot (.Y p) 1) ((net c).slot .bO 0) * (net c).pDir T ξ ((net c).slot .bO 0) :=
  Net.pRow_chol_one (jpl hc) (Net.slot_lt_K hT _) (slot_bO_lt_Y1 p) (cls_bO_opp_Y1 p) (opp_Y1 p) ξ

lemma slot_lt_K0 (a : Tg S) : (net c).slot a 0 < (net c).K T := Net.slot_lt_K (Nat.zero_le T) a

/-- E[ξ_t v_0] = 0 off the readout coordinate: the covariance of the transposed use with any other coordinate. -/
lemma pCov_bO0 {t : ℕ} (ht : t < (net c).K T) (hne : t ≠ (net c).vslot rdV) :
    (net c).pCov T ((net c).slot .bO 0) t = 0 := by
  change ∫ ξ, eg ξ t * (net c).pInp T ((net c).K T) ((net c).slot .bO 0) ξ ∂(stdPi ((net c).K T)) = 0
  simp_rw [inp_bO0, GenX.eg_fin _ ht]
  rw [integral_coord_mul, ite_eq_right fun h => hne (congrArg Fin.val h)]

/-- **The step-0 transposed row is its own coordinate**: v̂_0 = L ξ_(bO 0). -/
lemma row_bO0 (hc : Reg c) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).pRow T ((net c).K T) ξ ((net c).slot .bO 0) =
      (net c).pL T ((net c).slot .bO 0) ((net c).slot .bO 0) * ξ ⟨_, slot_lt_K0 .bO⟩ := by
  rw [Net.pRow_chol (jpl hc) (slot_lt_K0 .bO)]
  have h2 : (∑ t : Fin ((net c).K T), if cls ((net c).pMat T) (net c).pTr t =
      oppClass ((net c).pMat T) (net c).pTr ((net c).slot .bO 0) then
        (net c).pCov T ((net c).slot .bO 0) t * (net c).pDir T ξ t else 0) = 0 := sum_eq_zero fun t _ => by
    split_ifs with h
    · obtain ⟨hm, -⟩ := (cls_eq_opp_iff _ _).1 h
      rw [pCov_bO0 t.isLt (fun e => ?_), zero_mul]
      rw [e, Net.pMat_not_use (Net.not_useAt_vslot _), Net.pMat_bwd T ins_bO] at hm
      exact Net.matIdx_ne_freshIdx _ _ hm.symm
    · rfl
  rw [h2, add_zero, sum_eq_single (⟨_, slot_lt_K0 .bO⟩ : Fin ((net c).K T)) (fun j _ hj => ?_) (by simp)]
  have hj' : (j : ℕ) ≠ (net c).slot .bO 0 := fun e => hj (Fin.ext e)
  rcases lt_or_gt_of_ne hj' with h | h
  · rw [Net.pL, cholRec_lt_ne _ _ h (cls_bO_first _ h), zero_mul]
  · rw [Net.pL, cholRec_gt _ _ h, zero_mul]

/-- dir_(bO 0) = λ v_0. -/
lemma dir_bO0 (hc : Reg c) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).pDir T ξ ((net c).slot .bO 0) =
      GenX.pg ((net c).thStar T ((net c).Ostar T)) 3 ((net c).slot .bO 0) ((net c).slot .bO 0) * ξ (rdK c T) := by
  unfold Net.pDir
  rw [GenX.sg_eq_lam_resU _ _ _ _ _ (jpl hc) (slot_lt_K0 .bO)]
  unfold resU
  change _ * ((net c).pInp T ((net c).K T) ((net c).slot .bO 0) ξ - _) = _
  rw [inp_bO0]
  congr 1
  rw [sub_eq_self]
  exact sum_eq_zero fun v _ => ite_eq_right fun h => cls_bO_first _ v.isLt h

/-- λ_(bO 0) = 1/L_(bO 0). -/
lemma lam_bO0 (hc : Reg c) (hT : 1 ≤ T) (p : Fin S) :
    GenX.pg ((net c).thStar T ((net c).Ostar T)) 3 ((net c).slot .bO 0) ((net c).slot .bO 0) =
      ((net c).pL T ((net c).slot .bO 0) ((net c).slot .bO 0))⁻¹ := by
  rw [Net.pg_lam (jpl hc) (slot_lt_K0 .bO),
    ite_eq_left ⟨(net c).slot (.Y p) 1, mem_Ioo.2 ⟨slot_bO_lt_Y1 p, Net.slot_lt_K hT _⟩,
      by rw [Net.pMat_fwd T (ins_Y p), Net.pMat_bwd T ins_bO]⟩]

/-! ### The token Gram of the W_V rows -/

lemma kTok_ne (hx : LinearIndependent ℝ c.x) (w : Fin S → ℝ) {i : Fin S} (hi : w i ≠ 0) : ∃ b, kTok c w b ≠ 0 := by
  by_contra h
  push Not at h
  have h0 : ∑ p, w p • c.x p = 0 := funext fun b => by simpa [kTok, Finset.sum_apply] using h b
  exact hi (Fintype.linearIndependent_iff.1 hx w h0 i)

/-- E[(Σ_p κ_p H_p)²] = ‖Σ_p κ_p x_p‖². -/
lemma integral_cLim_sq (κ : Fin S → ℝ) :
    ∫ ζ, cLim c T κ ζ * cLim c T κ ζ ∂(stdPi ((net c).K T)) = ∑ b, kTok c κ b * kTok c κ b :=
  integral_lin_mul_lin (emb_inj (c := c) (T := T)) _ _

lemma sum_Hs_lim {Of : (net c).OuterFns} (w : Fin S → ℝ) (ξ : Fin ((net c).K T) → ℝ) :
    ∑ j, w j * (net c).reR ((net c).uStar T Of ξ) ((net c).zStar T Of ξ) 0 (Hs c j) = cLim c T w ξ := by
  have := sum_tokLim (c := c) (T := T) w 1 ξ
  simpa [reR_Hs_lim] using this

/-- The combination Σ_q α_q V_0q of the step-0 W_V rows, as a coefficient vector on the Gaussian row. -/
def cV (c : Cfg S d) (T : ℕ) (α : Fin S → ℝ) (j : ℕ) : ℝ := ∑ q, α q * (net c).pL T ((net c).slot (.v q) 0) j

lemma row_V_comb (hc : Reg c) (α : Fin S → ℝ) (ξ : Fin ((net c).K T) → ℝ) :
    ∑ q, α q * (net c).pRow T ((net c).K T) ξ ((net c).slot (.v q) 0) =
      ∑ j : Fin ((net c).K T), cV c T α j * ξ j := by
  simp only [row_V hc, cV, mul_sum, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

lemma pL_V_ne (hc : Reg c) (hx : LinearIndependent ℝ c.x) (q : Fin S) :
    (net c).pL T ((net c).slot (.v q) 0) ((net c).slot (.v q) 0) ≠ 0 := by
  rw [Net.pL_diag (jpl hc) (slot_lt_K0 _)]
  refine Net.pivot_use0_ne (T := T) (net_reg hc) (Net.outerPL_star T (net_reg hc).pw) net_wf (k := 2) (F := Tg.v)
    (G := Hs c) (fun i => ins_v i) (fun b e hb => fwd2_tag hb) (fun i w hw => ?_) q
  simp_rw [sum_Hs_lim, sq]
  rw [integral_cLim_sq]
  obtain ⟨b, hb⟩ := kTok_ne hx w (i := i) (by rw [hw]; exact one_ne_zero)
  exact sum_pos' (fun b _ => mul_self_nonneg _) ⟨b, mem_univ _, mul_self_pos.2 hb⟩

/-- **The W_V rows have the token Gram matrix**: Σ_j L_(V_a) j L_(V_b) j = ⟨x_a, x_b⟩. -/
lemma inner_V (hc : Reg c) (hx : LinearIndependent ℝ c.x) (a b : Fin S) :
    ∑ j : Fin ((net c).K T), (net c).pL T ((net c).slot (.v a) 0) j * (net c).pL T ((net c).slot (.v b) 0) j =
      ∑ e, c.x a e * c.x b e := by
  rw [Net.pL_inner (slot_lt_K0 _) (slot_lt_K0 _)
    ((cls_eq_iff _ _).2 ⟨by rw [Net.pMat_fwd T (ins_v a), Net.pMat_fwd T (ins_v b)],
      by rw [Net.pTr_fwd (ins_v a), Net.pTr_fwd (ins_v b)]⟩)
    (by rcases min_choice ((net c).slot (.v a) 0) ((net c).slot (.v b) 0) with h | h <;> rw [h] <;>
      exact pL_V_ne hc hx _)]
  change ∫ ξ, (net c).pInp T ((net c).K T) ((net c).slot (.v a) 0) ξ *
    (net c).pInp T ((net c).K T) ((net c).slot (.v b) 0) ξ ∂(stdPi ((net c).K T)) = _
  simp_rw [inp_V]
  exact integral_lin_mul_lin (emb_inj (c := c) (T := T)) _ _

lemma inner_cV (hc : Reg c) (hx : LinearIndependent ℝ c.x) (α β : Fin S → ℝ) :
    ∑ j : Fin ((net c).K T), cV c T α j * cV c T β j = ∑ e, kTok c α e * kTok c β e := by
  have e1 : ∑ j : Fin ((net c).K T), cV c T α j * cV c T β j = ∑ q, ∑ q', α q * β q' *
      ∑ j : Fin ((net c).K T), (net c).pL T ((net c).slot (.v q) 0) j * (net c).pL T ((net c).slot (.v q') 0) j := by
    simp only [cV, sum_mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun q _ => ?_
    rw [sum_comm]
    refine sum_congr rfl fun q' _ => ?_
    rw [mul_sum]
    exact sum_congr rfl fun j _ => by ring
  have e2 : ∑ e, kTok c α e * kTok c β e = ∑ q, ∑ q', α q * β q' * ∑ e, c.x q e * c.x q' e := by
    simp_rw [kTok, sum_mul_sum, mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun _ _ => ?_
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  rw [e1, e2]
  simp_rw [inner_V hc hx]

lemma inner_cV_V (hc : Reg c) (hx : LinearIndependent ℝ c.x) (α : Fin S → ℝ) (b : Fin S) :
    ∑ j : Fin ((net c).K T), cV c T α j * (net c).pL T ((net c).slot (.v b) 0) j = ∑ e, kTok c α e * c.x b e := by
  have h1 : ∀ j : ℕ, (net c).pL T ((net c).slot (.v b) 0) j = cV c T (Pi.single b 1) j := fun j => by
    simp [cV, Pi.single_apply]
  have h2 : ∀ e, c.x b e = kTok c (Pi.single b 1) e := fun e => by simp [kTok, Pi.single_apply]
  simp_rw [h1, h2]
  exact inner_cV hc hx α _

/-- **The second moment of a combination of the W_V rows**: E[(Σ_q α_q V_0q)²] = ‖Σ_q α_q x_q‖². -/
lemma integral_V_comb (hc : Reg c) (hx : LinearIndependent ℝ c.x) (α : Fin S → ℝ) :
    ∫ ξ, (∑ q, α q * (net c).pRow T ((net c).K T) ξ ((net c).slot (.v q) 0)) ^ 2 ∂(stdPi ((net c).K T)) =
      ∑ e, kTok c α e * kTok c α e := by
  simp_rw [row_V_comb hc, sq]
  refine (integral_lin_mul_lin (e := id) Function.injective_id _ _).trans ?_
  exact inner_cV hc hx α α

/-! ### The pivots of the step-0 W_O uses and of the transposed use -/

lemma exists_comb_ne (P : Fin S → Fin S → ℝ) (hlow : ∀ q r, ¬ r ≤ q → P q r = 0) (hdiag : ∀ q, P q q ≠ 0)
    (w : Fin S → ℝ) {i : Fin S} (hi : w i ≠ 0) : ∃ r, ∑ j, w j * P j r ≠ 0 := by
  obtain ⟨m, hm, hmax⟩ := Finset.exists_max_image (univ.filter fun j => w j ≠ 0) id ⟨i, by simp [hi]⟩
  refine ⟨m, ?_⟩
  rw [sum_eq_single m (fun j _ hj => ?_) (by simp)]
  · exact mul_ne_zero (mem_filter.1 hm).2 (hdiag m)
  · by_cases hw : w j = 0
    · rw [hw, zero_mul]
    · have : j ≤ m := hmax j (mem_filter.2 ⟨mem_univ _, hw⟩)
      rw [hlow j m (not_le.2 (lt_of_le_of_ne this hj)), mul_zero]

variable (c T) in
/-- The step-0 attention weights P_jr at the net's limit scores. -/
abbrev P0 (j r : Fin S) : ℝ := causalSoftmaxRow j (fun k => momLim c T 0 (.s j k)) r

lemma zStar_use0 {b : Tg S} {k : Mt} {e : RE (Tg S) (Vc d)}
    (h : (net c).ins b = .fwd k e ∨ (net c).ins b = .bwd k e) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).zStar T ((net c).Ostar T) ξ ((net c).slot b 0) = 0 :=
  Net.idealZ_use_zero net_wf _ _ h

lemma reR_row_V0 (q : Fin S) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).reR ((net c).uStar T ((net c).Ostar T) ξ) ((net c).zStar T ((net c).Ostar T) ξ) 0 (.row (.v q)) =
      (net c).pRow T ((net c).K T) ξ ((net c).slot (.v q) 0) := by
  rw [Net.reR_row_fwd _ _ 0 (ins_v q), zStar_use0 (Or.inl (ins_v q)), mul_zero, sub_zero]
  rfl

lemma reR_row_Y0 (p : Fin S) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).reR ((net c).uStar T ((net c).Ostar T) ξ) ((net c).zStar T ((net c).Ostar T) ξ) 0 (.row (.Y p)) =
      (net c).pRow T ((net c).K T) ξ ((net c).slot (.Y p) 0) := by
  rw [Net.reR_row_fwd _ _ 0 (ins_Y p), zStar_use0 (Or.inl (ins_Y p)), mul_zero, sub_zero]
  rfl

/-- The step-0 attention output A_0j = Σ_r P_0,jr V_0r on the limit row. -/
lemma reR_A0 (j : Fin S) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).reR ((net c).uStar T ((net c).Ostar T) ξ) ((net c).zStar T ((net c).Ostar T) ξ) 0 (.row (.A j)) =
      ∑ r, P0 c T j r * (net c).pRow T ((net c).K T) ξ ((net c).slot (.v r) 0) := by
  rw [reR_A]
  refine sum_congr rfl fun r _ => ?_
  rw [reR_row_V0]
  unfold Net.zStar
  simp only [Net.momR_idealZ]
  rfl

lemma pL_Y0_ne (hc : Reg c) (hx : LinearIndependent ℝ c.x) (p : Fin S) :
    (net c).pL T ((net c).slot (.Y p) 0) ((net c).slot (.Y p) 0) ≠ 0 := by
  rw [Net.pL_diag (jpl hc) (slot_lt_K0 _)]
  refine Net.pivot_use0_ne (T := T) (net_reg hc) (Net.outerPL_star T (net_reg hc).pw) net_wf (k := 3) (F := Tg.Y)
    (G := fun p => .row (.A p)) (fun i => ins_Y i) (fun b e hb => fwd3_tag hb) (fun i w hw => ?_) p
  have hcomb : ∀ ξ : Fin ((net c).K T) → ℝ, ∑ j, w j * (net c).reR ((net c).uStar T ((net c).Ostar T) ξ)
      ((net c).zStar T ((net c).Ostar T) ξ) 0 (.row (.A j)) =
        ∑ r, (∑ j, w j * P0 c T j r) * (net c).pRow T ((net c).K T) ξ ((net c).slot (.v r) 0) := fun ξ => by
    simp only [reR_A0, mul_sum, sum_mul]
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  simp_rw [hcomb]
  rw [integral_V_comb hc hx]
  obtain ⟨r, hr⟩ := exists_comb_ne (P0 c T) (fun q r h => causalSoftmaxRow_masked q _ r h)
    (fun q => (softmax_diag_pos q _).ne') w (i := i) (by rw [hw]; exact one_ne_zero)
  obtain ⟨b, hb⟩ := kTok_ne hx (fun r => ∑ j, w j * P0 c T j r) hr
  exact sum_pos' (fun b _ => mul_self_nonneg _) ⟨b, mem_univ _, mul_self_pos.2 hb⟩

lemma pL_bO0_ne (hc : Reg c) : (net c).pL T ((net c).slot .bO 0) ((net c).slot .bO 0) ≠ 0 := by
  rw [Net.pL_diag (jpl hc) (slot_lt_K0 _)]
  have hpos : 0 < ∫ ζ, ((net c).reR ((net c).uStar T ((net c).Ostar T) ζ) ((net c).zStar T ((net c).Ostar T) ζ) 0
      (.vpar rdV)) ^ 2 ∂(stdPi ((net c).K T)) := by
    simp_rw [Net.reR_vpar, Net.vparR_zero, sq]
    change 0 < ∫ ζ, ((net c).pRow T ((net c).K T) ζ ((net c).vslot rdV)) *
      ((net c).pRow T ((net c).K T) ζ ((net c).vslot rdV)) ∂(stdPi ((net c).K T))
    simp_rw [pRow_vslot, integral_coord_mul]
    simp
  obtain ⟨a, e', ha, -, hne⟩ := Net.exists_pg_ne_bwd (T := T) (net_reg hc) (Net.outerPL_star T (net_reg hc).pw) net_wf
    ins_bO hpos
  obtain ⟨rfl, -⟩ := bwd_tag ha
  exact hne

end TensorEngine.Programs.AttentionAdam.AsNet
