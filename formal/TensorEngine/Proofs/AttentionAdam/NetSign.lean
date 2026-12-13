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

/-! ### The step-1 input A_10 and its Gram entries -/

variable (c T) in
/-- The step-0 limit loss derivatives ℓ_p'(f_0p). -/
abbrev dl0 (p : Fin S) : ℝ := c.dl p (momLim c T 0 (.f p))

variable (c T) in
/-- κ_q = Σ_p P_0,pq ℓ_p'(f_0p) at the net's step-0 limit moments. -/
def kap0 : Fin S → ℝ := kap c ((net c).mStar T ((net c).Ostar T))

variable (c T) in
/-- The Gaussian coordinate of the first transposed use of W_O. -/
abbrev boK : Fin ((net c).K T) := ⟨(net c).slot .bO 0, slot_lt_K0 .bO⟩

lemma momLim_eq (t : ℕ) (a : Tg S) : momLim c T t a = (net c).momR ((net c).pMom T ((net c).K T)) t a := by
  rw [momLim, Net.mStar_eq_pMom]

/-- A causal row at position 0 reads position 0 only. -/
lemma sum_softmax_zero {p₀ : Fin S} (h₀ : (p₀ : ℕ) = 0) (s : Fin S → ℝ) (F : Fin S → ℝ) :
    ∑ q, causalSoftmaxRow p₀ s q * F q = F p₀ := by
  have key : ∀ F : Fin S → ℝ, ∑ q, causalSoftmaxRow p₀ s q * F q = causalSoftmaxRow p₀ s p₀ * F p₀ := fun F =>
    Fintype.sum_eq_single p₀ fun q hq => by
      rw [causalSoftmaxRow_masked _ _ _ fun h => hq (Fin.ext (by have := Fin.le_def.1 h; omega)), zero_mul]
  have h1 : causalSoftmaxRow p₀ s p₀ = 1 := by
    simpa [causalSoftmaxRow_sum] using (key fun _ => 1).symm
  rw [key, h1, one_mul]

lemma inp_Y0_P0 (q : Fin S) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).pInp T ((net c).K T) ((net c).slot (.Y q) 0) ξ =
      ∑ r, P0 c T q r * (net c).pRow T ((net c).K T) ξ ((net c).slot (.v r) 0) := by
  rw [inp_Y0 ξ q (slot_lt_K0 _).le]
  simp only [P0, momLim_eq]
  rfl

/-- **The limit input A_10 = V_00 − η λ_0 g(v̂_0).** -/
lemma inp_Y10 [NeZero S] (hc : Reg c) (hT : 1 ≤ T) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).pInp T ((net c).K T) ((net c).slot (.Y 0) 1) ξ = (net c).pRow T ((net c).K T) ξ ((net c).slot (.v 0) 0)
      - c.adam.η * (lam c (kap0 c T) 0 * gStep c T (kap0 c T)
        ((net c).pRow T ((net c).K T) ξ ((net c).slot .bO 0))) := by
  rw [inp_Y1 ξ hc (jpl hc) 0 (Net.slot_lt_K hT _).le le_rfl, sum_softmax_zero (Fin.val_zero S)]
  rw [kap0, Net.mStar_eq_pMom]

lemma gStep_neg (κ : Fin S → ℝ) (y : ℝ) : gStep c T κ (-y) = -gStep c T κ y := by
  unfold gStep
  rw [← integral_neg]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  simp only [neg_mul]
  rw [AdamMlp.adS_neg c.adam (fun _ : Fin 1 => y * cLim c T κ ξ), neg_mul]

lemma plx_pInp (hc : Reg c) (a : ℕ) : Plx fun ξ : Fin ((net c).K T) → ℝ => (net c).pInp T ((net c).K T) a ξ := by
  obtain ⟨L, p, hpl⟩ := LocPL.pl_at (GenX.locPL_inp_zGM ((net c).pMat T) (net c).pTr (fun _ => 1)
    ((net c).idealPhi ((net c).Ostar T)) (jpl hc) ((net c).pTh T ((net c).K T)) a)
  exact LocPL.of_pl hpl

lemma row_V_flip (hc : Reg c) (q : Fin S) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).pRow T ((net c).K T) (flipA {boK c T} ξ) ((net c).slot (.v q) 0) =
      (net c).pRow T ((net c).K T) ξ ((net c).slot (.v q) 0) := by
  rw [row_V hc, row_V hc]
  exact lin_flipA _ (cholRec_gt _ _ (slot_v0_lt_bO q)) ξ

lemma row_bO0_flip (hc : Reg c) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).pRow T ((net c).K T) (flipA {boK c T} ξ) ((net c).slot .bO 0) =
      -(net c).pRow T ((net c).K T) ξ ((net c).slot .bO 0) := by
  rw [row_bO0 hc, row_bO0 hc]
  simp [flipA]

/-- **The W_V correction of A_10 is odd in the transposed coordinate**: E[F (V_00 − A_10)] = 0 for F even in it. -/
lemma int_corr_zero [NeZero S] (hc : Reg c) (hT : 1 ≤ T) {F : (Fin ((net c).K T) → ℝ) → ℝ} (hF : Continuous F)
    (hev : ∀ ξ, F (flipA {boK c T} ξ) = F ξ) :
    ∫ ξ, F ξ * ((net c).pRow T ((net c).K T) ξ ((net c).slot (.v 0) 0) -
      (net c).pInp T ((net c).K T) ((net c).slot (.Y 0) 1) ξ) ∂(stdPi ((net c).K T)) = 0 := by
  obtain ⟨_, _, hV⟩ := (plx_pRow hc (T := T) ((net c).K T) ((net c).slot (.v 0) 0)).pl
  obtain ⟨_, _, hA⟩ := (plx_pInp hc (T := T) ((net c).slot (.Y 0) 1)).pl
  refine integral_odd_zero {boK c T} (hF.mul (hV.continuous.sub hA.continuous)) fun ξ => ?_
  rw [hev, inp_Y10 hc hT, inp_Y10 hc hT, row_V_flip hc, row_bO0_flip hc]
  simp only [gStep_neg]
  ring

/-- E[V_0a V_0b] = ⟨x_a, x_b⟩. -/
lemma int_V_V (hc : Reg c) (hx : LinearIndependent ℝ c.x) (a b : Fin S) :
    ∫ ξ, (net c).pRow T ((net c).K T) ξ ((net c).slot (.v a) 0) *
      (net c).pRow T ((net c).K T) ξ ((net c).slot (.v b) 0) ∂(stdPi ((net c).K T)) = ∑ e, c.x a e * c.x b e := by
  simp_rw [row_V hc]
  exact (integral_lin_mul_lin (e := id) Function.injective_id _ _).trans (inner_V hc hx a b)

/-- **The Gram entry of A_10 with A_0p**: E[A_10 A_0p] = Σ_q P_0,pq ⟨x_0, x_q⟩. -/
lemma gram_Y10_Y0 [NeZero S] (hc : Reg c) (hx : LinearIndependent ℝ c.x) (hT : 1 ≤ T) (p : Fin S) :
    GenX.gramG ((net c).pMat T) (net c).pTr (fun _ => 1) ((net c).idealPhi ((net c).Ostar T)) ((net c).K T)
      ((net c).pTh T ((net c).K T)) ((net c).slot (.Y 0) 1) ((net c).slot (.Y p) 0) =
      ∑ q, P0 c T p q * ∑ e, c.x 0 e * c.x q e := by
  set A : (Fin ((net c).K T) → ℝ) → ℝ := fun ξ => (net c).pInp T ((net c).K T) ((net c).slot (.Y 0) 1) ξ
  set V : Fin S → (Fin ((net c).K T) → ℝ) → ℝ := fun q ξ => (net c).pRow T ((net c).K T) ξ ((net c).slot (.v q) 0)
  have hA : Plx A := plx_pInp hc _
  have hV : ∀ q, Plx (V q) := fun q => plx_pRow hc _ _
  have hAV : ∀ q, ∫ ξ, A ξ * V q ξ ∂(stdPi ((net c).K T)) = ∑ e, c.x 0 e * c.x q e := fun q => by
    have h0 := int_corr_zero hc hT (F := V q) ((hV q).pl.choose_spec.choose_spec.continuous)
      fun ξ => row_V_flip hc q ξ
    have hs : ∀ ξ, A ξ * V q ξ = V 0 ξ * V q ξ - V q ξ * (V 0 ξ - A ξ) := fun ξ => by ring
    simp_rw [hs]
    rw [integral_sub (integrable_mul_plx (hV 0) (hV q)) (integrable_mul_plx (hV q) ((hV 0).sub hA)), h0, sub_zero,
      int_V_V hc hx]
  unfold GenX.gramG
  change ∫ ξ, A ξ * (net c).pInp T ((net c).K T) ((net c).slot (.Y p) 0) ξ ∂(stdPi ((net c).K T)) = _
  simp_rw [inp_Y0_P0]
  have hs : ∀ ξ, A ξ * ∑ q, P0 c T p q * V q ξ = ∑ q, P0 c T p q * (A ξ * V q ξ) := fun ξ => by
    rw [mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  rw [integral_congr_ae (Filter.Eventually.of_forall hs),
    integral_finsetSum _ fun q _ => (integrable_mul_plx hA (hV q)).const_mul _]
  exact sum_congr rfl fun q _ => by rw [integral_const_mul, hAV q]

variable (c T) in
/-- The coefficients of the step-0 readout gradient Σ_p ℓ_p'(f_0p) Ŷ_0p. -/
def cG (j : ℕ) : ℝ := ∑ p, dl0 c T p * (net c).pL T ((net c).slot (.Y p) 0) j

/-- **The Gaussian part of Ŷ_10 against the step-0 readout gradient**: ⟨L_(Y_10), cG⟩ = ⟨x_0, k_0⟩. -/
lemma inner_cG [NeZero S] (hc : Reg c) (hx : LinearIndependent ℝ c.x) (hT : 1 ≤ T) :
    ∑ j : Fin ((net c).K T), cG c T j * (net c).pL T ((net c).slot (.Y 0) 1) j =
      ∑ e, c.x 0 e * kTok c (kap0 c T) e := by
  have h1 : ∀ p : Fin S, ∑ j : Fin ((net c).K T), (net c).pL T ((net c).slot (.Y 0) 1) j *
      (net c).pL T ((net c).slot (.Y p) 0) j = ∑ q, P0 c T p q * ∑ e, c.x 0 e * c.x q e := fun p => by
    rw [Net.pL_inner (Net.slot_lt_K hT _) (slot_lt_K0 _)
      ((cls_eq_iff _ _).2 ⟨by rw [Net.pMat_fwd T (ins_Y 0), Net.pMat_fwd T (ins_Y p)],
        by rw [Net.pTr_fwd (ins_Y 0), Net.pTr_fwd (ins_Y p)]⟩)
      (by rw [min_eq_right (slot_Y0_lt_Y1 p 0).le]; exact pL_Y0_ne hc hx p), gram_Y10_Y0 hc hx hT]
  calc ∑ j : Fin ((net c).K T), cG c T j * (net c).pL T ((net c).slot (.Y 0) 1) j
      = ∑ p, dl0 c T p * ∑ j : Fin ((net c).K T), (net c).pL T ((net c).slot (.Y 0) 1) j *
          (net c).pL T ((net c).slot (.Y p) 0) j := by
        simp only [cG, sum_mul, mul_sum]
        rw [Finset.sum_comm]
        exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
    _ = ∑ p, dl0 c T p * ∑ q, P0 c T p q * ∑ e, c.x 0 e * c.x q e := by simp_rw [h1]
    _ = _ := by
        have hk : ∀ q, kap0 c T q = ∑ p, P0 c T p q * dl0 c T p := fun _ => rfl
        have hc3 : ∀ F : Fin d → Fin S → Fin S → ℝ, ∑ e, ∑ q, ∑ p, F e q p = ∑ p, ∑ q, ∑ e, F e q p := fun F =>
          (sum_comm).trans ((sum_congr rfl fun _ _ => sum_comm).trans sum_comm)
        simp only [kTok, hk, mul_sum, sum_mul]
        rw [hc3]
        exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/-! ### The step-1 W_O outer function -/

/-- The limit input of the W_O use at p at step t is the executed row A_tp at the limit rows. -/
lemma reR_Ainp {t : ℕ} (ht : t ≤ T) (p : Fin S) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).reR ((net c).uStar T ((net c).Ostar T) ξ) ((net c).zStar T ((net c).Ostar T) ξ) t (.row (.A p)) =
      (net c).pInp T ((net c).K T) ((net c).slot (.Y p) t) ξ := by
  rw [Net.pInp, Net.inpM_stage net_wf (Net.slot_lt_K ht _).le, Net.phiR_fwd (ins_Y p), Net.zStar_eq]
  rfl

/-- **The step-1 W_O outer functions**: G_q(a) = E[ψ(Σ_p a_p A_0p) A_1q]. -/
lemma Ostar_Y1 (hT : 1 ≤ T) (q : Fin S) (x : Fin (1 * (net c).oP 3) → ℝ) :
    (net c).Ostar T (.Y q) 3 1 x = ∫ ξ, AdamMlp.adS c.adam
      (fun _ : Fin 1 => ∑ p : Fin S, x (finProdFinEquiv (0, p)) * (net c).pInp T ((net c).K T) ((net c).slot (.Y p) 0) ξ) *
        (net c).pInp T ((net c).K T) ((net c).slot (.Y q) 1) ξ ∂(stdPi ((net c).K T)) := by
  rw [Net.consistent_star T net_wf (.Y q) 3 (.row (.A q)) false (Or.inl ⟨rfl, rfl⟩) 1 x]
  unfold Net.Form Outer.outerLim
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  simp only [Net.oQ, accUpd, Fin.sum_univ_one, Net.oRow_iC, Net.oRow_iB, Net.iA, Net.pad_own]
  rw [reR_Ainp hT q]
  refine congrArg (· * (net c).pInp T ((net c).K T) ((net c).slot (.Y q) 1) ξ) (congrArg (AdamMlp.adS c.adam)
    (funext fun r => ?_))
  have hr : (r : ℕ) = 0 := by
    have := r.2
    omega
  simp only [hr, Nat.zero_lt_one, ↓reduceDIte, Bool.false_eq_true, ↓reduceIte]
  exact sum_congr rfl fun (p : Fin S) _ => congrArg _ (reR_Ainp (Nat.zero_le T) p ξ)

variable (c T) in
/-- U = Σ_q κ_q V_0q on the limit row. -/
abbrev uV (ξ : Fin ((net c).K T) → ℝ) : ℝ := ∑ q, kap0 c T q * (net c).pRow T ((net c).K T) ξ ((net c).slot (.v q) 0)

variable (c T) in
/-- g_V(y) = E[ψ(y U) U]. -/
def gV (y : ℝ) : ℝ :=
  ∫ ξ, AdamMlp.adS c.adam (fun _ : Fin 1 => y * uV c T ξ) * uV c T ξ ∂(stdPi ((net c).K T))

lemma plx_uV (hc : Reg c) : Plx (uV c T) :=
  LocPL.finset_sum (F := fun q _ ξ => kap0 c T q * (net c).pRow T ((net c).K T) ξ ((net c).slot (.v q) 0)) _
    fun _ _ => (plx_const _).mul (plx_pRow hc _ _)

lemma plx_adS1 (hc : Reg c) {N : ℕ} {F : (Fin N → ℝ) → ℝ} (hF : Plx F) :
    Plx fun ξ => AdamMlp.adS c.adam (fun _ : Fin 1 => F ξ) := by
  obtain ⟨L, hL⟩ := AdamMlp.adS_plip hc.β₂pos hc.β₂lt hc.εpos 1
  exact LocPL.comp_pl hL (F := fun _ _ ξ => F ξ) fun _ => hF

lemma continuous_adS1 (hc : Reg c) : Continuous fun x : ℝ => AdamMlp.adS c.adam (fun _ : Fin 1 => x) := by
  obtain ⟨L, hL⟩ := AdamMlp.adS_plip hc.β₂pos hc.β₂lt hc.εpos 1
  exact hL.continuous.comp (continuous_pi fun _ => continuous_id)

lemma gV_neg (y : ℝ) : gV c T (-y) = -gV c T y := by
  unfold gV
  rw [← integral_neg]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  simp only [neg_mul]
  rw [AdamMlp.adS_neg c.adam (fun _ : Fin 1 => y * uV c T ξ), neg_mul]

/-- Σ_p ℓ_p'(f_0p) A_0p = Σ_q κ_q V_0q. -/
lemma sum_inp_Y0 (ξ : Fin ((net c).K T) → ℝ) :
    ∑ p, dl0 c T p * (net c).pInp T ((net c).K T) ((net c).slot (.Y p) 0) ξ = uV c T ξ := by
  simp_rw [inp_Y0_P0, mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun q _ => ?_
  rw [show kap0 c T q = ∑ p, P0 c T p q * dl0 c T p from rfl, sum_mul]
  exact sum_congr rfl fun _ _ => by ring

variable (c T) in
/-- The step-1 W_O event at position 0 as a function of the readout coordinate. -/
abbrev evO [NeZero S] (y : ℝ) : ℝ := (net c).Ostar T (.Y 0) 3 1 (fun cc => dl0 c T (finProdFinEquiv.symm cc).2 * y)

/-- **The step-1 W_O event at position 0 reads the readout coordinate through g_V**:
    G_0((ℓ_p'(f_0p) y)_p) = λ_0 g_V(y). -/
lemma evO_eq [NeZero S] (hc : Reg c) (hx : LinearIndependent ℝ c.x) (hT : 1 ≤ T) (y : ℝ) :
    evO c T y = lam c (kap0 c T) 0 * gV c T y := by
  set A : (Fin ((net c).K T) → ℝ) → ℝ := fun ξ => (net c).pInp T ((net c).K T) ((net c).slot (.Y 0) 1) ξ
  set V : (Fin ((net c).K T) → ℝ) → ℝ := fun ξ => (net c).pRow T ((net c).K T) ξ ((net c).slot (.v 0) 0)
  set F : (Fin ((net c).K T) → ℝ) → ℝ := fun ξ => AdamMlp.adS c.adam (fun _ : Fin 1 => y * uV c T ξ)
  have hF : Plx F := plx_adS1 hc ((plx_const y).mul (plx_uV hc))
  have hA : Plx A := plx_pInp hc _
  have hV : Plx V := plx_pRow hc _ _
  have h1 : ∀ ξ, AdamMlp.adS c.adam (fun _ : Fin 1 => ∑ p, dl0 c T p * y *
      (net c).pInp T ((net c).K T) ((net c).slot (.Y p) 0) ξ) * A ξ = F ξ * V ξ - F ξ * (V ξ - A ξ) := fun ξ => by
    have hU : ∑ p, dl0 c T p * y * (net c).pInp T ((net c).K T) ((net c).slot (.Y p) 0) ξ = y * uV c T ξ := by
      rw [← sum_inp_Y0, mul_sum]
      exact sum_congr rfl fun _ _ => by ring
    rw [hU]
    ring
  rw [evO, Ostar_Y1 hT]
  simp only [Equiv.symm_apply_apply]
  refine (integral_congr_ae (Filter.Eventually.of_forall h1)).trans ?_
  rw [integral_sub (integrable_mul_plx hF hV) (integrable_mul_plx hF (hV.sub hA)),
    int_corr_zero hc hT hF.pl.choose_spec.choose_spec.continuous fun ξ => by
      change AdamMlp.adS c.adam (fun _ : Fin 1 => y * uV c T (flipA _ ξ)) = AdamMlp.adS c.adam (fun _ : Fin 1 => y * uV c T ξ)
      simp only [uV, row_V_flip hc], sub_zero]
  have hlin : ∀ ξ, uV c T ξ = ∑ j : Fin ((net c).K T), cV c T (kap0 c T) j * ξ (id j) := row_V_comb hc (kap0 c T)
  have e1 : ∫ ξ, F ξ * V ξ ∂(stdPi ((net c).K T)) = ∫ ξ, AdamMlp.adS c.adam
      (fun _ : Fin 1 => y * ∑ j : Fin ((net c).K T), cV c T (kap0 c T) j * ξ (id j)) *
        ∑ j : Fin ((net c).K T), (net c).pL T ((net c).slot (.v 0) 0) j * ξ (id j) ∂(stdPi ((net c).K T)) :=
    integral_congr_ae (Filter.Eventually.of_forall fun ξ => by
      show AdamMlp.adS c.adam (fun _ : Fin 1 => y * uV c T ξ) * V ξ = _
      rw [hlin ξ, show V ξ = _ from row_V hc 0 ξ]
      rfl)
  rw [e1, gV]
  simp_rw [hlin]
  refine integral_proj_lin Function.injective_id ![fun j => cV c T (kap0 c T) j]
    (fun v => AdamMlp.adS c.adam (fun _ : Fin 1 => y * v 0))
    ((continuous_adS1 hc).comp (continuous_const.mul (continuous_apply 0))).measurable
    (by simpa only [Matrix.cons_val_zero, ← hlin] using hF) _ fun i => ?_
  rw [Subsingleton.elim i 0, Matrix.cons_val_zero, sum_mul_sub_smul, inner_cV_V hc hx, inner_cV hc hx,
    ← sum_mul_sub_smul]
  exact kTok_perp (kap0 c T) 0

/-! ### The Onsager coefficient -/

/-- **The Onsager coefficient**: E[ξ_(bO 0) A_10] = −η λ_0 E[ξ_(bO 0) g(L ξ_(bO 0))]. -/
lemma pCov_Y10 [NeZero S] (hc : Reg c) (hT : 1 ≤ T) :
    (net c).pCov T ((net c).slot (.Y 0) 1) ((net c).slot .bO 0) = -(c.adam.η * lam c (kap0 c T) 0 *
      ∫ ξ, ξ (boK c T) * gStep c T (kap0 c T) ((net c).pL T ((net c).slot .bO 0) ((net c).slot .bO 0) * ξ (boK c T))
        ∂(stdPi ((net c).K T))) := by
  set A : (Fin ((net c).K T) → ℝ) → ℝ := fun ξ => (net c).pInp T ((net c).K T) ((net c).slot (.Y 0) 1) ξ
  set V : (Fin ((net c).K T) → ℝ) → ℝ := fun ξ => (net c).pRow T ((net c).K T) ξ ((net c).slot (.v 0) 0)
  have hA : Plx A := plx_pInp hc _
  have hV : Plx V := plx_pRow hc _ _
  have hb : Plx fun ξ : Fin ((net c).K T) → ℝ => ξ (boK c T) := plx_coord _
  have h0 : ∫ ξ, ξ (boK c T) * V ξ ∂(stdPi ((net c).K T)) = 0 := by
    obtain ⟨_, _, hpl⟩ := hV.pl
    exact integral_coord_mul_eq_zero _ hpl fun ξ x => Net.pRow_update_lt ξ _ x (slot_v0_lt_bO 0)
  have hs : ∀ ξ, ξ (boK c T) * A ξ = ξ (boK c T) * V ξ - ξ (boK c T) * (V ξ - A ξ) := fun ξ => by ring
  have hd : ∀ ξ, ξ (boK c T) * (V ξ - A ξ) = c.adam.η * lam c (kap0 c T) 0 * (ξ (boK c T) *
      gStep c T (kap0 c T) ((net c).pL T ((net c).slot .bO 0) ((net c).slot .bO 0) * ξ (boK c T))) := fun ξ => by
    simp only [A, V, inp_Y10 hc hT, row_bO0 hc]
    ring
  change ∫ ξ, eg ξ ((net c).slot .bO 0) * A ξ ∂(stdPi ((net c).K T)) = _
  simp_rw [GenX.eg_fin _ (slot_lt_K0 .bO), hs]
  rw [integral_sub (integrable_mul_plx hb hV) (integrable_mul_plx hb (hV.sub hA)), h0, zero_sub]
  simp_rw [hd]
  rw [integral_const_mul]

/-! ### The step-1 readout and W_O rows -/

lemma momR_zStar_t (t : ℕ) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).momR ((net c).zStar T ((net c).Ostar T) ξ) t = (net c).momR ((net c).mStar T ((net c).Ostar T)) t := by
  unfold Net.zStar
  exact Net.momR_idealZ _ _ _

/-- **The readout at step 1**: v_1 = v_0 − η ψ(Σ_p ℓ_p'(f_0p) Ŷ_0p), the sum linear in the Gaussian row. -/
lemma reR_rd1 (hc : Reg c) (ξ : Fin ((net c).K T) → ℝ) :
    (net c).reR ((net c).uStar T ((net c).Ostar T) ξ) ((net c).zStar T ((net c).Ostar T) ξ) 1 (.vpar rdV) =
      ξ (rdK c T) - c.adam.η * AdamMlp.adS c.adam (fun _ : Fin 1 => ∑ j : Fin ((net c).K T), cG c T j * ξ j) := by
  set u := (net c).uStar T ((net c).Ostar T) ξ
  set z := (net c).zStar T ((net c).Ostar T) ξ
  have hl : ∀ p : Fin S, (net c).reR u z 0 (((net c).vgrad rdV).l p) = dl0 c T p := fun p => by
    show (net c).reR u z 0 (.scl (fun u : Fin 1 → ℝ => c.dl p (u 0)) (fun _ => .f p) (.cst 1)) = _
    rw [Net.reR_scl, Net.reR_cst, mul_one, momR_zStar_t]
    rfl
  have hr : ∀ p : Fin S, (net c).reR u z 0 (((net c).vgrad rdV).r p) = (net c).pRow T ((net c).K T) ξ ((net c).slot (.Y p) 0) :=
    fun p => reR_row_Y0 p ξ
  have hg : (net c).vOuterR u z rdV 0 = ∑ j : Fin ((net c).K T), cG c T j * ξ j := by
    have h1 : (net c).vOuterR u z rdV 0 = ∑ p : Fin S, dl0 c T p *
        (net c).pRow T ((net c).K T) ξ ((net c).slot (.Y p) 0) :=
      sum_congr rfl fun p _ => congrArg₂ (· * ·) (hl p) (hr p)
    rw [h1]
    simp only [row_Y0 hc, cG, mul_sum, sum_mul]
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  have hacc : accUpd ((net c).acfg ((net c).veps rdV)) 1 ((net c).vOuterR u z rdV) =
      AdamMlp.adS c.adam (fun _ : Fin 1 => ∑ j : Fin ((net c).K T), cG c T j * ξ j) := by
    unfold accUpd
    rw [Fin.sum_univ_one]
    refine congrArg (AdamMlp.adS c.adam) (funext fun r => ?_)
    have hr0 : (r : ℕ) = 0 := by
      have := r.2
      simp at this
      omega
    show (net c).vOuterR u z rdV r = _
    rw [hr0]
    exact hg
  rw [Net.reR_vpar, Net.vparR_eq, hacc]
  exact congrArg (· - c.adam.η * _) (pRow_vslot rdV ξ)

/-- The own factors of the step-1 W_O use are ℓ_p'(f_0p) times the readout coordinate. -/
lemma ownRow_Y1 [NeZero S] (ξ : Fin ((net c).K T) → ℝ) :
    (net c).ownRow 3 false (.row (.A 0)) 1 ((net c).uStar T ((net c).Ostar T) ξ)
      ((net c).idealZ ((net c).Ostar T) ((net c).uStar T ((net c).Ostar T) ξ) ((net c).mStar T ((net c).Ostar T))) =
      fun cc => dl0 c T (finProdFinEquiv.symm cc).2 * ξ (rdK c T) := funext fun cc => by
  have hb : ∀ p : Fin S, (net c).reR ((net c).uStar T ((net c).Ostar T) ξ)
      ((net c).idealZ ((net c).Ostar T) ((net c).uStar T ((net c).Ostar T) ξ) ((net c).mStar T ((net c).Ostar T))) 0
      (.row (.bY p)) = dl0 c T p * ξ (rdK c T) := fun p => by
    rw [Net.reR_row_row _ _ 0 net_wf (b := .bY p) rfl, Net.reR_scl, Net.reR_vpar, Net.vparR_zero, Net.momR_idealZ]
    exact congrArg₂ (· * ·) rfl (pRow_vslot rdV ξ)
  rw [Net.ownRow_apply, Fin.fin_one_eq_zero (finProdFinEquiv.symm cc).1]
  exact hb _

/-- **The step-1 W_O row at position 0**: Ŷ_10 − η G_0 (the Onsager term of the row plus the event). -/
lemma reR_Y10 [NeZero S] (ξ : Fin ((net c).K T) → ℝ) :
    (net c).reR ((net c).uStar T ((net c).Ostar T) ξ) ((net c).zStar T ((net c).Ostar T) ξ) 1 (.row (.Y 0)) =
      (net c).pRow T ((net c).K T) ξ ((net c).slot (.Y 0) 1) - c.adam.η * evO c T (ξ (rdK c T)) := by
  rw [Net.reR_row_fwd _ _ 1 (ins_Y 0), Net.zStar, Net.idealZ_fwd _ _ _ 1 (ins_Y 0), ownRow_Y1]
  rfl

/-- **The integrand of f*_10**: v_1 Y_10 = (v_0 − η ψ(G)) (Ŷ_10 − η G_0(v_0)), with v_0 = ξ_rd, G = Σ_j cG_j ξ_j and
    Ŷ_10 = Σ_j L_j ξ_j + C v_0. -/
lemma momLim_f10 [NeZero S] (hc : Reg c) (hT : 1 ≤ T) :
    momLim c T 1 (.f 0) = ∫ ξ, (ξ (rdK c T) - c.adam.η * AdamMlp.adS c.adam
        (fun _ : Fin 1 => ∑ j : Fin ((net c).K T), cG c T j * ξ j)) *
      (∑ j : Fin ((net c).K T), (net c).pL T ((net c).slot (.Y 0) 1) j * ξ j +
        (net c).pCov T ((net c).slot (.Y 0) 1) ((net c).slot .bO 0) *
          GenX.pg ((net c).thStar T ((net c).Ostar T)) 3 ((net c).slot .bO 0) ((net c).slot .bO 0) * ξ (rdK c T) -
        c.adam.η * evO c T (ξ (rdK c T))) ∂(stdPi ((net c).K T)) := by
  have h := Net.mStar_int net_wf (net_reg hc).pw (Net.outerPL_star T (net_reg hc).pw) (Net.slot_lt_K hT (.f 0))
  unfold momLim
  rw [show (net c).momR ((net c).mStar T ((net c).Ostar T)) 1 (.f 0) = (net c).mStar T ((net c).Ostar T)
    ((net c).slot (.f 0) 1) from rfl, h]
  refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
  dsimp only
  rw [Net.psiR_mom (show (net c).ins (.f 0) = .mom (.vpar rdV) (.row (.Y 0)) from rfl), reR_rd1 hc, reR_Y10, row_Y1 hc hT, dir_bO0 hc]
  ring

/-! ### Signs -/

lemma plx_linK (a : ℕ → ℝ) : Plx fun ξ : Fin ((net c).K T) → ℝ => ∑ j : Fin ((net c).K T), a j * ξ j :=
  LocPL.finset_sum (F := fun (j : Fin ((net c).K T)) _ ξ => a j * ξ j) _ fun _ _ => (plx_const _).mul (plx_coord _)

lemma cG_rd : cG c T ((net c).vslot rdV) = 0 :=
  sum_eq_zero fun p _ => by rw [pL_vslot (Or.inl (ins_Y p)), mul_zero]

lemma stepReg_adam (hc : Reg c) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1) : AdamNet.StepReg c.adam :=
  ⟨hβ0, hβ1, hc.β₂pos.le, hc.β₂lt, hc.εpos⟩

/-- x ψ(x) > 0 for x ≠ 0, ψ Adam's first step. -/
lemma adS1_mul_pos (hc : Reg c) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1) {x : ℝ} (hx : x ≠ 0) :
    0 < x * AdamMlp.adS c.adam (fun _ : Fin 1 => x) :=
  AdamNet.mul_adS₁_pos c.adam (stepReg_adam hc hβ0 hβ1) hx

lemma adS1_mul_nonneg (hc : Reg c) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1) (x : ℝ) :
    0 ≤ x * AdamMlp.adS c.adam (fun _ : Fin 1 => x) :=
  AdamNet.mul_adS₁_nonneg c.adam (stepReg_adam hc hβ0 hβ1) x

/-- E[ψ(y X) y X] ≥ 0. -/
lemma integral_adS1_mul_nonneg (hc : Reg c) (hβ0 : 0 ≤ c.adam.β₁) (hβ1 : c.adam.β₁ < 1) (y : ℝ)
    (X : (Fin ((net c).K T) → ℝ) → ℝ) :
    0 ≤ y * ∫ ξ, AdamMlp.adS c.adam (fun _ : Fin 1 => y * X ξ) * X ξ ∂(stdPi ((net c).K T)) := by
  rw [← integral_const_mul]
  refine integral_nonneg fun ξ => ?_
  rw [Pi.zero_apply, show y * (AdamMlp.adS c.adam (fun _ : Fin 1 => y * X ξ) * X ξ)
    = y * X ξ * AdamMlp.adS c.adam (fun _ : Fin 1 => y * X ξ) by ring]
  exact adS1_mul_nonneg hc hβ0 hβ1 _

/-- **The step-1 limit output at position 0 has the sign of −η⟨x_0, k_0⟩**, for every loss and every S ≥ 1:
    f*_10 = −η λ_0 (E[ξ g(L ξ)]/L + E[v_0 g_V(v_0)]) − η ⟨x_0, k_0⟩ E[ψ(G) G]/‖G‖², G = Σ_p ℓ_p'(f_0p) Ŷ_0p,
    from the Onsager term of Ŷ_10 (through the step-0 transposed use), the step-1 W_O event and the step-0 readout
    update; each term has the sign of −η⟨x_0, k_0⟩. -/
theorem out10_sign [NeZero S] (hc : Reg c) (hx : LinearIndependent ℝ c.x) (hβ0 : 0 ≤ c.adam.β₁)
    (hβ1 : c.adam.β₁ < 1) (hT : 1 ≤ T)
    (h : c.adam.η * ∑ b, c.x 0 b * kTok c (kap0 c T) b ≠ 0) :
    c.adam.η * (∑ b, c.x 0 b * kTok c (kap0 c T) b) * momLim c T 1 (.f 0) < 0 := by
  set X := ∑ b, c.x 0 b * kTok c (kap0 c T) b with hXdef
  set N := ∑ b, kTok c (kap0 c T) b * kTok c (kap0 c T) b
  set η := c.adam.η
  set bo : Fin ((net c).K T) := boK c T
  set rd : Fin ((net c).K T) := rdK c T
  set L := (net c).pL T ((net c).slot .bO 0) ((net c).slot .bO 0)
  set Q := ∑ j : Fin ((net c).K T), cG c T j * cG c T j
  set v : (Fin ((net c).K T) → ℝ) → ℝ := fun ξ => ξ rd
  set G : (Fin ((net c).K T) → ℝ) → ℝ := fun ξ => ∑ j : Fin ((net c).K T), cG c T j * ξ j
  set A : (Fin ((net c).K T) → ℝ) → ℝ := fun ξ => AdamMlp.adS c.adam (fun _ : Fin 1 => G ξ)
  set Lin : (Fin ((net c).K T) → ℝ) → ℝ := fun ξ => ∑ j : Fin ((net c).K T), (net c).pL T ((net c).slot (.Y 0) 1) j * ξ j
  set C := (net c).pCov T ((net c).slot (.Y 0) 1) ((net c).slot .bO 0) *
    GenX.pg ((net c).thStar T ((net c).Ostar T)) 3 ((net c).slot .bO 0) ((net c).slot .bO 0)
  set Φ : (Fin ((net c).K T) → ℝ) → ℝ := fun ξ => evO c T (v ξ)
  have hv : Plx v := plx_coord _
  have hG : Plx G := plx_linK _
  have hA : Plx A := plx_adS1 hc hG
  have hLin : Plx Lin := plx_linK _
  have hΦ : Plx Φ := by
    obtain ⟨LΦ, hLΦ⟩ := (outer_consistent (T := T) hc).1 (.Y 0) 3 1
    exact LocPL.comp_pl hLΦ (F := fun k _ ξ => dl0 c T (finProdFinEquiv.symm k).2 * ξ rd) fun _ =>
      (plx_const _).mul (plx_coord _)
  have hf : momLim c T 1 (.f 0) = ∫ ξ, (v ξ * Lin ξ + C * (v ξ * v ξ) - η * (v ξ * Φ ξ) - η * (A ξ * Lin ξ)
      - η * C * (v ξ * A ξ) + η ^ 2 * (A ξ * Φ ξ)) ∂(stdPi ((net c).K T)) := by
    rw [momLim_f10 hc hT]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_)
    show _ = _
    ring
  have j1 : Integrable (fun ξ => v ξ * Lin ξ) (stdPi ((net c).K T)) := integrable_mul_plx hv hLin
  have j2 : Integrable (fun ξ => v ξ * Lin ξ + C * (v ξ * v ξ)) (stdPi ((net c).K T)) :=
    j1.add ((integrable_mul_plx hv hv).const_mul C)
  have j3 : Integrable (fun ξ => v ξ * Lin ξ + C * (v ξ * v ξ) - η * (v ξ * Φ ξ)) (stdPi ((net c).K T)) :=
    j2.sub ((integrable_mul_plx hv hΦ).const_mul η)
  have j4 : Integrable (fun ξ => v ξ * Lin ξ + C * (v ξ * v ξ) - η * (v ξ * Φ ξ) - η * (A ξ * Lin ξ))
      (stdPi ((net c).K T)) := j3.sub ((integrable_mul_plx hA hLin).const_mul η)
  have j5 : Integrable (fun ξ => v ξ * Lin ξ + C * (v ξ * v ξ) - η * (v ξ * Φ ξ) - η * (A ξ * Lin ξ)
      - η * C * (v ξ * A ξ)) (stdPi ((net c).K T)) := j4.sub ((integrable_mul_plx hv hA).const_mul (η * C))
  rw [hf, integral_add j5 ((integrable_mul_plx hA hΦ).const_mul _),
    integral_sub j4 ((integrable_mul_plx hv hA).const_mul _),
    integral_sub j3 ((integrable_mul_plx hA hLin).const_mul _),
    integral_sub j2 ((integrable_mul_plx hv hΦ).const_mul _), integral_add j1 ((integrable_mul_plx hv hv).const_mul _),
    integral_const_mul, integral_const_mul, integral_const_mul, integral_const_mul, integral_const_mul]
  have i1 : ∫ ξ, v ξ * Lin ξ ∂(stdPi ((net c).K T)) = 0 :=
    integral_coord_lin _ (pL_vslot (Or.inl (ins_Y 0)) rdV) id hLin
  have i5 : ∫ ξ, v ξ * A ξ ∂(stdPi ((net c).K T)) = 0 :=
    integral_coord_lin _ cG_rd (fun x => AdamMlp.adS c.adam (fun _ : Fin 1 => x)) hA
  have i6 : ∫ ξ, A ξ * Φ ξ ∂(stdPi ((net c).K T)) = 0 := by
    obtain ⟨_, _, hpl⟩ := (hA.mul hΦ).pl
    refine integral_odd_zero {rd} hpl.continuous fun ξ => ?_
    have hG' : G (flipA {rd} ξ) = G ξ := lin_flipA _ cG_rd ξ
    simp only [A, Φ, v, hG']
    rw [show flipA {rd} ξ rd = -ξ rd by simp [flipA], evO_eq hc hx hT, evO_eq hc hx hT, gV_neg]
    ring
  have i2 : ∫ ξ, v ξ * v ξ ∂(stdPi ((net c).K T)) = 1 := by
    rw [integral_coord_mul, ite_eq_left rfl]
  set E2 := ∫ ξ, v ξ * gV c T (v ξ) ∂(stdPi ((net c).K T))
  set E3 := ∫ ξ, A ξ * G ξ ∂(stdPi ((net c).K T))
  set E1 := ∫ ξ, ξ bo * gStep c T (kap0 c T) (L * ξ bo) ∂(stdPi ((net c).K T))
  have i3 : ∫ ξ, v ξ * Φ ξ ∂(stdPi ((net c).K T)) = lam c (kap0 c T) 0 * E2 := by
    simp only [Φ, evO_eq hc hx hT, E2]
    rw [← integral_const_mul]
    exact integral_congr_ae (Filter.Eventually.of_forall fun ξ => by ring)
  have hXG : ∑ j : Fin ((net c).K T), cG c T j * (net c).pL T ((net c).slot (.Y 0) 1) j = X := inner_cG hc hx hT
  have hX : X ≠ 0 := right_ne_zero_of_mul h
  have hQ : Q ≠ 0 := fun h0 => hX (by
    have hcG : ∀ j : Fin ((net c).K T), cG c T j = 0 := fun j => mul_self_eq_zero.1
      ((sum_eq_zero_iff_of_nonneg fun (i : Fin ((net c).K T)) _ => mul_self_nonneg (cG c T i)).1 h0 j (mem_univ _))
    rw [← hXG]
    exact sum_eq_zero fun j _ => by rw [hcG j, zero_mul])
  have i4 : ∫ ξ, A ξ * Lin ξ ∂(stdPi ((net c).K T)) = X / Q * E3 :=
    integral_proj_lin Function.injective_id ![fun j => cG c T j] (fun v => AdamMlp.adS c.adam (fun _ : Fin 1 => v 0))
      ((continuous_adS1 hc).comp (continuous_apply 0)).measurable hA _ fun i => by
        rw [Subsingleton.elim i 0, Matrix.cons_val_zero, sum_mul_sub_smul, hXG, div_mul_cancel₀ _ hQ, sub_self]
  have hC : C = -(η * lam c (kap0 c T) 0 * (L⁻¹ * E1)) := by
    simp only [C, pCov_Y10 hc hT, lam_bO0 hc hT 0]
    ring
  rw [i1, i2, i3, i4, i5, i6]
  have hL : L ≠ 0 := pL_bO0_ne hc
  have hE1 : 0 ≤ L⁻¹ * E1 := by
    rw [← integral_const_mul]
    refine integral_nonneg fun ξ => ?_
    rw [Pi.zero_apply, show L⁻¹ * (ξ bo * gStep c T (kap0 c T) (L * ξ bo))
      = L⁻¹ ^ 2 * (L * ξ bo * gStep c T (kap0 c T) (L * ξ bo)) by field_simp]
    exact mul_nonneg (sq_nonneg _) (integral_adS1_mul_nonneg hc hβ0 hβ1 _ _)
  have hE2 : 0 ≤ E2 := integral_nonneg fun ξ => integral_adS1_mul_nonneg hc hβ0 hβ1 _ _
  have hE3 : 0 < E3 := by
    refine GenX.integral_plx_pos (hA.mul hG) (fun ξ => ?_) (ξ₀ := fun j => cG c T j) ?_
    · rw [mul_comm]
      exact adS1_mul_nonneg hc hβ0 hβ1 _
    · rw [mul_comm]
      exact (adS1_mul_pos hc hβ0 hβ1 hQ).ne'
  have hN : 0 ≤ N := sum_nonneg fun b _ => mul_self_nonneg _
  have hQp : 0 < Q := lt_of_le_of_ne (sum_nonneg fun j _ => mul_self_nonneg _) (Ne.symm hQ)
  have hlam : lam c (kap0 c T) 0 = X / N := rfl
  have key : η * X * (0 + C * 1 - η * (lam c (kap0 c T) 0 * E2) - η * (X / Q * E3) - η * C * 0 + η ^ 2 * 0)
      = -((η * X) ^ 2 * ((L⁻¹ * E1 + E2) / N + E3 / Q)) := by
    rw [hC, hlam]
    ring
  rw [key, neg_lt_zero]
  exact mul_pos (sq_pos_of_ne_zero h) (add_pos_of_nonneg_of_pos (div_nonneg (add_nonneg hE1 hE2) hN)
    (div_pos hE3 hQp))

/-- The Adam constants of the witness: η = 1, β = (0.9, 0.999), ε = 10⁻³. -/
def witAdam : AdamMlp.Cfg where
  act := id
  dact := fun _ => 1
  dl := id
  η := 1
  β₁ := 9 / 10
  β₂ := 999 / 1000
  ε := 1 / 1000

lemma ylogistic_one_neg (f : ℝ) : GenX.ylogistic 1 f < 0 := by
  simp only [GenX.ylogistic, GenX.dlogistic, one_mul, neg_lt_zero, inv_pos]
  positivity

/-- **The hypotheses of `out10_sign` are satisfiable at every S ≥ 1 with loss at every position**: d = S, the
    standard-basis tokens, the logistic loss with label 1 at every position, the constants `witAdam`. Then
    ⟨x_0, k_0⟩ = κ_0 = Σ_p P_0,p0 ℓ_p'(f_0p) < 0: every term is ≤ 0, the p = 0 term < 0. -/
theorem out10_witness (S : ℕ) [NeZero S] : ∃ c : Cfg S S, (∀ p, c.dl p = GenX.ylogistic 1) ∧ Reg c ∧
    LinearIndependent ℝ c.x ∧ 0 ≤ c.adam.β₁ ∧ c.adam.β₁ < 1 ∧ c.adam.η ≠ 0 ∧
    ∀ T, c.adam.η * ∑ b, c.x 0 b * kTok c (kap0 c T) b ≠ 0 := by
  refine ⟨{ adam := witAdam, dl := fun _ => GenX.ylogistic 1, x := Pi.basisFun ℝ (Fin S) }, fun _ => rfl,
    ⟨fun _ => GenX.lip_ylogistic 1, by norm_num [witAdam], by norm_num [witAdam], by norm_num [witAdam]⟩,
    (Pi.basisFun ℝ (Fin S)).linearIndependent, by norm_num [witAdam], by norm_num [witAdam], by norm_num [witAdam],
    fun T => mul_ne_zero (by norm_num [witAdam]) ?_⟩
  simp only [kTok, Pi.basisFun_apply, Pi.single_apply, mul_ite, mul_one, mul_zero, sum_ite_eq', mem_univ,
    ↓reduceIte, ite_mul, one_mul, zero_mul, sum_ite_eq]
  unfold kap0 kap
  refine (sum_neg' (fun p _ => mul_nonpos_of_nonneg_of_nonpos (causalSoftmaxRow_nonneg _ _ _)
    (ylogistic_one_neg _).le) ⟨0, mem_univ _, mul_neg_of_pos_of_neg ?_ (ylogistic_one_neg _)⟩).ne
  exact softmax_diag_pos (0 : Fin S) _

/-- **The step-1 output at position 0 has the sign of −η⟨x_0, k_0⟩**: the hypotheses are satisfiable at every S ≥ 1,
    and under them the limit output f*_10 is nonzero of that sign. -/
theorem attention_adam_step1_output_sign :
    (∀ (S : ℕ) [NeZero S], ∃ c : Cfg S S, (∀ p, c.dl p = GenX.ylogistic 1) ∧ Reg c ∧
      LinearIndependent ℝ c.x ∧ 0 ≤ c.adam.β₁ ∧ c.adam.β₁ < 1 ∧ c.adam.η ≠ 0 ∧
      ∀ T, c.adam.η * ∑ b, c.x 0 b * kTok c (kap0 c T) b ≠ 0) ∧
    ∀ {S d : ℕ} [NeZero S] (c : Cfg S d) (T : ℕ), Reg c → LinearIndependent ℝ c.x → 0 ≤ c.adam.β₁ →
      c.adam.β₁ < 1 → 1 ≤ T →
      c.adam.η * ∑ b, c.x 0 b * kTok c (kap0 c T) b ≠ 0 →
      c.adam.η * (∑ b, c.x 0 b * kTok c (kap0 c T) b) * momLim c T 1 (.f 0) < 0 :=
  ⟨fun S _ => out10_witness S, fun c T hc hx hβ0 hβ1 hT h => out10_sign hc hx hβ0 hβ1 hT h⟩

end TensorEngine.Programs.AttentionAdam.AsNet
