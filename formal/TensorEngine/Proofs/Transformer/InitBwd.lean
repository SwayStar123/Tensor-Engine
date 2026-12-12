/- Init positivity through the transposed uses at zero lr: W_V, W_up and the block gains.

   Their left gradient factors are the generated adjoints built from step-0 transposed uses (`tu`): ad v_r =
   Σ_p P_pr tu o_p (tu o = W_Oᵀ ad y), ad hid_p = act'(h_p) tu dn_p (tu dn = W_downᵀ ad x), ad a = Σ_h (tu q + tu k +
   tu v), ad b = tu hid (= W_upᵀ ad hid). A transposed use
   whose input has positive second moment (ad y, ad x: they correlate with a readout row's init) has a nonzero Cholesky
   entry on a transposed use a of its matrix (`AdamNet.Net.exists_pg_ne_bwd`), and moving a's coordinate moves exactly
   the transposed uses of a's matrix, linearly, and no forward row (`AdamNet.Net.uStar_update_bwd`). Hence:
   * some ad v_r (P lower triangular with a positive diagonal) and some ad hid_p (move h_p to 0 first, act'(0) ≠ 0) has
     positive second moment, and the W_V / W_up Grams are ≥ Σ_p sN_p² E[L_p²] > 0 (`gram_ge_diag`, Gram(x), Gram(y)
     ⪰ I);
   * the block gains' gradients Σ_p da_p x̂_p, Σ_p db_p ŷ_p move linearly with the coordinate of a W_V (W_up)
     transposed use, with slope Σ_p w_p x̂_p (ŷ_p), w ≠ 0, so they are not a.e. zero (`not_ae_zero_of_update`). -/
import TensorEngine.Proofs.AdamNet.SupportTr
import TensorEngine.Proofs.Transformer.InitPos

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet GenX Ops

variable {c : Cfg} (T : ℕ)

local notation "φ" => FNet.fw (tfF c)

/-- The Gaussian coordinate of the step-0 slot of instruction a. -/
abbrev slotIdx (a : (tfF c).GTag) : Fin ((tfF c).net.K T) :=
  ⟨(tfF c).net.slot a 0, Net.slot_lt_K (Nat.zero_le T) a⟩

/-- The limit Cholesky entry of the step-0 use b on the step-0 use a. -/
abbrev chol0 (a b : (tfF c).GTag) : ℝ :=
  GenX.pg ((tfF c).net.thStar T ((tfF c).net.Ostar T)) 0 ((tfF c).net.slot b 0) ((tfF c).net.slot a 0)

/-! ### Rows through the transposed uses -/

section Rows

variable (hz : ∀ g, c.lr g = 0)

include hz in
lemma row0_tu {a : FTag c.L c.H c.S c.O} (h : ∃ k e, (tfF c).ins a = .fwd k e)
    (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (.inl (.tu a))) ξ = us0 T (.inl (.tu a)) ξ :=
  let ⟨_, _, h⟩ := h
  row0_use T hz (Or.inr (FNet.ins_tu_fwd h)) ξ

omit hz in
lemma row0_ad_A (l : Fin c.L) (h : Fin c.H) (p : Fin c.S) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (.inl (.ad (.A l h p)))) ξ = row0 c T (.row (.inl (.tu (.o l h p)))) ξ := by
  rw [row0, FNet.reR_ad tfF_wf (ne_mom (a := .A l h p) (Or.inr trivial))]
  rw [FTag.sum_univ_succ]
  adj_simp

include hz in
lemma row0_ad_v (l : Fin c.L) (h : Fin c.H) (r : Fin c.S) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (.inl (.ad (.v l h r)))) ξ =
      ∑ p, causalSoftmaxRow p (fun j => ms0 c T (φ (.s l h p j))) r * us0 T (.inl (.tu (.o l h p))) ξ := by
  rw [row0, FNet.reR_ad tfF_wf (ne_mom (a := .v l h r) (Or.inl trivial))]
  rw [FTag.sum_univ_succ]
  adj_simp
  refine sum_congr rfl fun p _ => ?_
  congr 1
  · congr 1
    funext j
    exact Net.momR_zStar (FNet.ins_fw_mom (F := tfF c) (a := .s l h p j) rfl) ξ
  · exact (row0_ad_A T l h p ξ).trans (row0_tu T hz ⟨_, _, rfl⟩ ξ)

include hz in
lemma row0_ad_hid (l : Fin c.L) (p : Fin c.S) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (.inl (.ad (.hid l p)))) ξ = c.dact (us0 T (φ (.hid l p)) ξ) * us0 T (.inl (.tu (.dn l p))) ξ := by
  rw [row0, FNet.reR_ad tfF_wf (ne_mom (a := .hid l p) (Or.inl trivial))]
  rw [FTag.sum_univ_succ]
  adj_simp
  exact congrArg₂ _ (congrArg c.dact (row0_use T hz (Or.inl (FNet.ins_fw_fwd (F := tfF c) (a := .hid l p)
    (e := .row (.b l p)) rfl)) ξ)) (row0_tu T hz ⟨_, _, rfl⟩ ξ)


include hz in
lemma row0_ad_b (l : Fin c.L) (p : Fin c.S) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (.inl (.ad (.b l p)))) ξ = us0 T (.inl (.tu (.hid l p))) ξ := by
  rw [row0, FNet.reR_ad tfF_wf (ne_mom (a := .b l p) (Or.inr trivial))]
  rw [FTag.sum_univ_succ]
  adj_simp
  exact row0_tu T hz ⟨_, _, rfl⟩ ξ

include hz in
lemma row0_ad_a (l : Fin c.L) (p : Fin c.S) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (.inl (.ad (.a l p)))) ξ =
      ∑ h, (us0 T (.inl (.tu (.q l h p))) ξ + us0 T (.inl (.tu (.k l h p))) ξ + us0 T (.inl (.tu (.v l h p))) ξ) := by
  rw [row0, FNet.reR_ad tfF_wf (ne_mom (a := .a l p) (Or.inr trivial))]
  rw [FTag.sum_univ_succ]
  adj_simp
  rw [add_assoc]
  exact congrArg₂ _ (sum_congr rfl fun h _ => row0_tu T hz ⟨_, _, rfl⟩ ξ) (congrArg₂ _
    (sum_congr rfl fun h _ => row0_tu T hz ⟨_, _, rfl⟩ ξ) (sum_congr rfl fun h _ => row0_tu T hz ⟨_, _, rfl⟩ ξ))


end Rows

lemma row0_nrm {ε : ℝ} {ms : FTag c.L c.H c.S c.O} {e' e'' : FE (FTag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (hms : (tfF c).ins ms = .mom e' e'') (e : GRE c) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.scl (fun u : Fin 1 → ℝ => NormNet.sN ε (u 0)) (fun _ => φ ms) e) ξ =
      NormNet.sN ε (ms0 c T (φ ms)) * row0 c T e ξ := by
  rw [row0, Net.reR_scl, ← row0]
  simp only [Net.momR_zStar (FNet.ins_fw_mom hms)]

/-! ### Moving the coordinate of a transposed use -/

section Move

variable (hc : Reg c)
include hc

/-- A step-0 transposed use b moves with the coordinate of the transposed use a by its Cholesky entry on a when b
    uses a's matrix at or after a, and not at all otherwise. -/
lemma us0_update_bwd {a b : (tfF c).GTag} {ka kb : Mat c.L c.H} {ea eb : GRE c}
    (ha : (tfF c).net.ins a = .bwd ka ea) (hb : (tfF c).net.ins b = .bwd kb eb)
    (ζ : Fin ((tfF c).net.K T) → ℝ) (x : ℝ) :
    us0 T b (Function.update ζ (slotIdx T a) x) = us0 T b ζ +
      (if ka = kb ∧ (tfF c).net.N.idx a ≤ (tfF c).net.N.idx b then chol0 T a b else 0) * (x - ζ (slotIdx T a)) :=
  Net.uStar_update_bwd (tfF_netReg hc) (Net.outerPL_star T (tfF_netReg hc)) ha hb
    (fun _ _ _ h => FNet.idx_fwd_lt_bwd h ha) ζ x

/-- A transposed use whose input has positive second moment has a nonzero Cholesky entry on a transposed use of its
    matrix at or before it. -/
lemma exists_chol0_ne {b : (tfF c).GTag} {k : Mat c.L c.H} {e : GRE c} (hb : (tfF c).net.ins b = .bwd k e)
    (hpos : 0 < ∫ ξ, row0 c T e ξ ^ 2 ∂(stdPi ((tfF c).net.K T))) :
    ∃ a e', (tfF c).net.ins a = .bwd k e' ∧ (tfF c).net.N.idx a ≤ (tfF c).net.N.idx b ∧ chol0 T a b ≠ 0 :=
  Net.exists_pg_ne_bwd (tfF_netReg hc) (Net.outerPL_star T (tfF_netReg hc)) tfF_netWf hb hpos

/-- A step-0 row correlated with a readout row's init has positive second moment. -/
lemma sq_pos_of_corr (o : Fin c.O) {e : GRE c} (hre : e.Reg (tfF c).net.Bdd)
    (h : ∫ ξ, row0 c T e ξ * xiV c T (.rd o) ξ ∂(stdPi ((tfF c).net.K T)) ≠ 0) :
    0 < ∫ ξ, row0 c T e ξ ^ 2 ∂(stdPi ((tfF c).net.K T)) := by
  obtain ⟨L, p, hpl⟩ := pl_row0 T hc hre
  by_cases h0 : ∀ ξ, row0 c T e ξ = 0
  · simp [h0] at h
  · push Not at h0
    obtain ⟨ξ, hξ⟩ := h0
    exact integral_sq_pos_of_ne hpl hξ

/-- **A gradient Σ_p L_p R_p of step-0 rows is not a.e. zero** when moving coordinate j moves each L_p by w_p (x − ξ_j),
    no R_p, and Σ_p w_p R_p has positive second moment (`not_ae_zero_of_update`). -/
lemma sum_not_ae_zero {fl fr : Fin c.S → GRE c} (hfl : ∀ p, (fl p).Reg (tfF c).net.Bdd)
    (hfr : ∀ p, (fr p).Reg (tfF c).net.Bdd) (j : Fin ((tfF c).net.K T))
    {w : Fin c.S → ℝ} (hL : ∀ p ζ x, row0 c T (fl p) (Function.update ζ j x) = row0 c T (fl p) ζ + w p * (x - ζ j))
    (hR : ∀ p ζ x, row0 c T (fr p) (Function.update ζ j x) = row0 c T (fr p) ζ)
    (hpos : 0 < ∫ ζ, (∑ p, w p * row0 c T (fr p) ζ) ^ 2 ∂(stdPi ((tfF c).net.K T))) :
    ¬ ∀ᵐ ζ ∂(stdPi ((tfF c).net.K T)), ∑ p, row0 c T (fl p) ζ * row0 c T (fr p) ζ = 0 := by
  have hcont : ∀ e : GRE c, e.Reg (tfF c).net.Bdd → Continuous (row0 c T e) := fun e he => by
    obtain ⟨L, p, h⟩ := pl_row0 T hc he
    exact h.continuous
  refine not_ae_zero_of_update (continuous_finsetSum _ fun p _ => (hcont _ (hfl p)).mul (hcont _ (hfr p))) j
    (s := fun ζ => ∑ p, w p * row0 c T (fr p) ζ) (fun ζ x => ?_) ?_
  · simp only [hL, hR, add_mul, sum_add_distrib, mul_sum]
    exact congrArg _ (sum_congr rfl fun p _ => by ring)
  · by_contra h0
    push Not at h0
    simp [h0] at hpos

/-- Gram positivity from a left row of positive second moment when the right Gram dominates a positive diagonal. -/
lemma gramPosP_of_diag {fl fr : Fin c.S → GRE c} (hfl : ∀ p, (fl p).Reg (tfF c).net.Bdd)
    (hfr : ∀ p, (fr p).Reg (tfF c).net.Bdd) {σ : Fin c.S → ℝ} (hσ : ∀ p, 0 < σ p)
    (hgram : ∀ w : Fin c.S → ℝ, ∑ p, σ p * w p ^ 2 ≤ ∫ ζ, (∑ p, w p * row0 c T (fr p) ζ) ^ 2 ∂(stdPi ((tfF c).net.K T)))
    {r : Fin c.S} (hr : 0 < ∫ ξ, row0 c T (fl r) ξ ^ 2 ∂(stdPi ((tfF c).net.K T))) : GramPosP T fl fr := by
  have hreg := tfF_netReg hc
  refine lt_of_lt_of_le ?_ (gram_ge_diag (Net.l2Vec_rows hreg (Net.outerPL_star T hreg) 0 hfl)
    (Net.l2Vec_rows hreg (Net.outerPL_star T hreg) 0 hfr) hgram)
  exact lt_of_lt_of_le (mul_pos (hσ r) hr) (single_le_sum (f := fun p => σ p * ∫ ξ, row0 c T (fl p) ξ ^ 2
    ∂(stdPi ((tfF c).net.K T))) (fun p _ => mul_nonneg (hσ p).le (integral_nonneg fun _ => sq_nonneg _)) (mem_univ r))

end Move

/-! ### W_V and W_up -/

section Init

variable (hc : Reg c) (hz : ∀ g, c.lr g = 0) (htok : ∀ p q, ∑ a, c.x p a * c.x q a = if p = q then 1 else 0)
  {o : Fin c.O} (hb : ∃ p, bTop T o p ≠ 0) (hres : c.res ≠ 0)
include hc hz htok hb hres

omit htok in
/-- **Some ad v_r of every layer and head has positive second moment.** -/
theorem exists_dv_sq_pos (l : Fin c.L) (h : Fin c.H) :
    ∃ r, 0 < ∫ ξ, row0 c T (.row (.inl (.ad (.v l h r)))) ξ ^ 2 ∂(stdPi ((tfF c).net.K T)) := by
  obtain ⟨q, hq⟩ := hb
  have hbq : (tfF c).net.ins (.inl (.tu (.o l h q))) = .bwd (.o l h) (.row (.inl (.ad (.o l h q)))) :=
    FNet.ins_tu_fwd (F := tfF c) (a := .o l h q) rfl
  obtain ⟨a, e', ha, hidx, hne⟩ := exists_chol0_ne T hc hbq (sq_pos_of_corr T hc o trivial
    (by rw [integral_ado_mul_rd T hc hz]; exact mul_ne_zero hres hq))
  have hmv := us0_update_bwd T hc ha hbq 0 1
  rw [ite_eq_left ⟨rfl, hidx⟩] at hmv
  obtain ⟨ζ, hζ⟩ : ∃ ζ, us0 T (.inl (.tu (.o l h q))) ζ ≠ 0 := by
    by_contra h0
    push Not at h0
    rw [h0, h0] at hmv
    simp only [Pi.zero_apply, sub_zero, mul_one, zero_add] at hmv
    exact hne hmv.symm
  obtain ⟨r, hr⟩ := exists_causal_ne (b := fun p => us0 T (.inl (.tu (.o l h p))) ζ) ⟨q, hζ⟩
    fun p j => ms0 c T (φ (.s l h p j))
  obtain ⟨L, p, hpl⟩ := pl_row0 T hc (e := .row (.inl (.ad (.v l h r)))) trivial
  refine ⟨r, integral_sq_pos_of_ne hpl (x := ζ) ?_⟩
  rw [row0_ad_v T hz]
  simpa only [mul_comm] using hr

/-- **W_V^{lh}: the step-0 gradient Gram is positive.** -/
theorem gramPos_v (l : Fin c.L) (h : Fin c.H) : GramPos T ((tfF c).net.mgrad (.v l h)) := by
  obtain ⟨r, hr⟩ := exists_dv_sq_pos T hc hz hb hres l h
  exact (GramPos.iff_pairs (fun f hf => sum_gm_v f l h hf)).2 (gramPosP_of_diag T hc (fun _ => trivial) (fun _ => trivial)
    (fun p => pow_pos (sN_pos hc.εN (ms0 c T (φ (.msx l.castSucc p)))) 2)
    (gram_scaled T (fun w => gram_x T hc hz htok l.castSucc w) fun p ζ => row0_a T l p ζ) hr)

/-- **Some ad hid_p of every layer has positive second moment** (act'(0) ≠ 0): move h_p to 0 with its own coordinate (a
    nonzero W_up pivot), then tu dn_p with the coordinate of a W_down transposed use. -/
theorem exists_dh_sq_pos (hdact : c.dact 0 ≠ 0) (l : Fin c.L) :
    ∃ p, 0 < ∫ ξ, row0 c T (.row (.inl (.ad (.hid l p)))) ξ ^ 2 ∂(stdPi ((tfF c).net.K T)) := by
  obtain ⟨p, hp⟩ := hb
  have hbd : (tfF c).net.ins (.inl (.tu (.dn l p))) = .bwd (.down l) (.row (.inl (.ad (.dn l p)))) :=
    FNet.ins_tu_fwd (F := tfF c) (a := .dn l p) rfl
  obtain ⟨a, e', ha, hidx, hne⟩ := exists_chol0_ne T hc hbd (sq_pos_of_corr T hc o trivial
    (by rw [integral_adn_mul_rd T hc hz]; exact mul_ne_zero hres hp))
  have hpiv := pivot_up T hc hz htok l p
  set jh := slotIdx T (φ (.hid l p))
  set ζ₁ := Function.update (0 : Fin ((tfF c).net.K T) → ℝ) jh
    (-us0 T (φ (.hid l p)) 0 / GenX.pg ((tfF c).net.thStar T ((tfF c).net.Ostar T)) 0 jh jh)
  have h1 : us0 T (φ (.hid l p)) ζ₁ = 0 := by
    have hpiv' : GenX.pg ((tfF c).net.thStar T ((tfF c).net.Ostar T)) 0 jh jh ≠ 0 := hpiv
    rw [us0, Net.uStar_eq_zG jh.isLt, zG_update_self, ← Net.uStar_eq_zG jh.isLt]
    field_simp
    simp only [Pi.zero_apply, mul_zero, sub_zero]
    exact sub_self _
  set ζ₂ := Function.update ζ₁ (slotIdx T a) (ζ₁ (slotIdx T a) + 1)
  have hlt : (tfF c).net.slot (φ (.hid l p)) 0 < (tfF c).net.slot a 0 := by
    have := FNet.idx_fwd_lt_bwd (b := φ (.hid l p)) (FNet.ins_fw_fwd (F := tfF c) (a := .hid l p) (e := .row (.b l p))
      rfl) ha
    unfold Net.slot
    omega
  have h2 : us0 T (φ (.hid l p)) ζ₂ = us0 T (φ (.hid l p)) ζ₁ :=
    Net.uStar_prefix (fun j hj => Function.update_of_ne (Fin.ne_of_val_ne hj.ne) _ _) hlt
  have h3 : us0 T (.inl (.tu (.dn l p))) ζ₂ = us0 T (.inl (.tu (.dn l p))) ζ₁ + chol0 T a (.inl (.tu (.dn l p))) := by
    rw [us0_update_bwd T hc ha hbd, ite_eq_left ⟨rfl, hidx⟩]
    ring
  obtain ⟨L, q, hpl⟩ := pl_row0 T hc (e := .row (.inl (.ad (.hid l p)))) trivial
  refine ⟨p, integral_sq_pos_of_ne_pair hpl (x := ζ₂) (y := ζ₁) ?_⟩
  rw [row0_ad_hid T hz, row0_ad_hid T hz, h2, h1, h3, mul_add]
  intro h
  exact mul_ne_zero hdact hne (by linarith)

/-- **W_up^l: the step-0 gradient Gram is positive** (act'(0) ≠ 0). -/
theorem gramPos_up (hdact : c.dact 0 ≠ 0) (l : Fin c.L) : GramPos T ((tfF c).net.mgrad (.up l)) := by
  obtain ⟨r, hr⟩ := exists_dh_sq_pos T hc hz htok hb hres hdact l
  exact (GramPos.iff_pairs (fun f hf => sum_gm_up f l hf)).2 (gramPosP_of_diag T hc (fun _ => trivial) (fun _ => trivial)
    (fun p => pow_pos (sN_pos hc.εN (ms0 c T (φ (.msy l p)))) 2)
    (gram_scaled T (fun w => gram_y T hc hz htok l w) fun p ζ => row0_b T l p ζ) hr)

/-! ### The block gains -/

/-- **The attention gain's step-0 gradient Σ_p ad a_p x̂_p is not a.e. zero** (H ≥ 1): it moves with the coordinate of
    a W_V^{l0} transposed use, with slope Σ_p w_p x̂_p, w ≠ 0. -/
theorem gA_not_ae_zero (hH : 0 < c.H) (l : Fin c.L) :
    ¬ ∀ᵐ ξ ∂(stdPi ((tfF c).net.K T)), ∑ i, row0 c T (((tfF c).net.vgrad (.gA l)).l i) ξ *
      row0 c T (((tfF c).net.vgrad (.gA l)).r i) ξ = 0 := by
  set h₀ : Fin c.H := ⟨0, hH⟩
  obtain ⟨r, hr⟩ := exists_dv_sq_pos T hc hz hb hres l h₀
  have hbr : (tfF c).net.ins (.inl (.tu (.v l h₀ r))) = .bwd (.v l h₀) (.row (.inl (.ad (.v l h₀ r)))) :=
    FNet.ins_tu_fwd (F := tfF c) (a := .v l h₀ r) rfl
  obtain ⟨a, e', ha, hidx, hne⟩ := exists_chol0_ne T hc hbr hr
  set w : Fin c.S → ℝ := fun p => if (tfF c).net.N.idx a ≤ (tfF c).net.N.idx (.inl (.tu (.v l h₀ p)))
    then chol0 T a (.inl (.tu (.v l h₀ p))) else 0
  have hR : ∀ p, (RE.scl (fun u : Fin 1 → ℝ => NormNet.sN c.εN (u 0)) (fun _ => φ (.msx l.castSucc p))
      (.row (φ (.x l.castSucc p))) : GRE c).Reads fun b => (tfF c).net.N.rk b < (tfF c).net.N.rk a := fun p => by
    obtain ⟨a', -, rfl, -⟩ := FNet.ins_bwd_eq ha
    exact ⟨fun _ => FNet.rk_fw_lt _ (by simp), FNet.rk_fw_lt _ (by simp)⟩
  intro hae
  refine sum_not_ae_zero T hc (fl := fun p => .row (.inl (.ad (.a l p))))
    (fr := fun p => .scl (fun u : Fin 1 → ℝ => NormNet.sN c.εN (u 0)) (fun _ => φ (.msx l.castSucc p))
      (.row (φ (.x l.castSucc p)))) (fun _ => trivial) (fun _ => ⟨pl_sN hc.εN, trivial⟩) (slotIdx T a) (w := w)
    (fun p ζ x => ?_) (fun p ζ x => row0_update T (hR p) ζ x) ?_ (hae.mono fun ξ h => ?_)
  · have hh : ∀ h, us0 T (.inl (.tu (.q l h p))) (Function.update ζ (slotIdx T a) x) +
        us0 T (.inl (.tu (.k l h p))) (Function.update ζ (slotIdx T a) x) +
        us0 T (.inl (.tu (.v l h p))) (Function.update ζ (slotIdx T a) x) =
        us0 T (.inl (.tu (.q l h p))) ζ + us0 T (.inl (.tu (.k l h p))) ζ + us0 T (.inl (.tu (.v l h p))) ζ +
          if h = h₀ then w p * (x - ζ (slotIdx T a)) else 0 := fun h => by
      rw [us0_update_bwd T hc ha (FNet.ins_tu_fwd (F := tfF c) (a := .q l h p) rfl),
        us0_update_bwd T hc ha (FNet.ins_tu_fwd (F := tfF c) (a := .k l h p) rfl),
        us0_update_bwd T hc ha (FNet.ins_tu_fwd (F := tfF c) (a := .v l h p) rfl)]
      by_cases hh : h = h₀
      · subst hh
        simp [w]
        ring
      · simp [hh, Ne.symm hh]
    rw [row0_ad_a T hz, row0_ad_a T hz]
    simp_rw [hh]
    rw [sum_add_distrib, sum_ite_eq' univ h₀]
    simp
  · refine (pos_of_gram T (fun w => gram_x T hc hz htok l.castSucc w)
      (fun p => sN_pos hc.εN (ms0 c T (φ (.msx l.castSucc p)))) r (w := w) (by simp [w, hidx, hne])).trans_eq
      (integral_congr_ae (Filter.Eventually.of_forall fun ζ => ?_))
    simp only [row0_nrm T (ms := .msx l.castSucc _) rfl]
  · rw [← sum_gv_gA (fun L R => row0 c T L ξ * row0 c T R ξ) l] at *
    exact h

/-- **The MLP gain's step-0 gradient Σ_p ad b_p ŷ_p is not a.e. zero** (act'(0) ≠ 0): it moves with the coordinate of
    a W_up transposed use, with slope Σ_p w_p ŷ_p, w ≠ 0. -/
theorem gM_not_ae_zero (hdact : c.dact 0 ≠ 0) (l : Fin c.L) :
    ¬ ∀ᵐ ξ ∂(stdPi ((tfF c).net.K T)), ∑ i, row0 c T (((tfF c).net.vgrad (.gM l)).l i) ξ *
      row0 c T (((tfF c).net.vgrad (.gM l)).r i) ξ = 0 := by
  obtain ⟨r, hr⟩ := exists_dh_sq_pos T hc hz htok hb hres hdact l
  have hbr : (tfF c).net.ins (.inl (.tu (.hid l r))) = .bwd (.up l) (.row (.inl (.ad (.hid l r)))) :=
    FNet.ins_tu_fwd (F := tfF c) (a := .hid l r) rfl
  obtain ⟨a, e', ha, hidx, hne⟩ := exists_chol0_ne T hc hbr hr
  set w : Fin c.S → ℝ := fun p => if (tfF c).net.N.idx a ≤ (tfF c).net.N.idx (.inl (.tu (.hid l p)))
    then chol0 T a (.inl (.tu (.hid l p))) else 0
  have hR : ∀ p, (RE.scl (fun u : Fin 1 → ℝ => NormNet.sN c.εN (u 0)) (fun _ => φ (.msy l p))
      (.row (φ (.y l p))) : GRE c).Reads fun b => (tfF c).net.N.rk b < (tfF c).net.N.rk a := fun p => by
    obtain ⟨a', -, rfl, -⟩ := FNet.ins_bwd_eq ha
    exact ⟨fun _ => FNet.rk_fw_lt _ (by simp), FNet.rk_fw_lt _ (by simp)⟩
  intro hae
  refine sum_not_ae_zero T hc (fl := fun p => .row (.inl (.ad (.b l p))))
    (fr := fun p => .scl (fun u : Fin 1 → ℝ => NormNet.sN c.εN (u 0)) (fun _ => φ (.msy l p)) (.row (φ (.y l p))))
    (fun _ => trivial) (fun _ => ⟨pl_sN hc.εN, trivial⟩) (slotIdx T a) (w := w) (fun p ζ x => ?_)
    (fun p ζ x => row0_update T (hR p) ζ x) ?_ (hae.mono fun ξ h => ?_)
  · rw [row0_ad_b T hz, row0_ad_b T hz, us0_update_bwd T hc ha (FNet.ins_tu_fwd (F := tfF c) (a := .hid l p) rfl)]
    simp [w, ite_mul]
  · refine (pos_of_gram T (fun w => gram_y T hc hz htok l w) (fun p => sN_pos hc.εN (ms0 c T (φ (.msy l p)))) r
      (w := w) (by simp [w, hidx, hne])).trans_eq (integral_congr_ae (Filter.Eventually.of_forall fun ζ => ?_))
    simp only [row0_nrm T (ms := .msy l _) rfl]
  · rw [← sum_gv_gM (fun L R => row0 c T L ξ * row0 c T R ξ) l] at *
    exact h

end Init

/-! ### The witness -/

/-- The witness's act' is nonzero at 0. -/
lemma Witness.dact_zero (hw : Witness c) : c.dact 0 ≠ 0 := by
  rcases hw.act with ⟨-, hd⟩ | ⟨-, hd⟩
  · rw [hd, Gelu.geluVjp_one, Gelu.geluD, Gelu.normCdf_zero]
    norm_num
  · rw [hd, tanhVjp_real]
    simp

/-- **Init positivity through the transposed uses at the witness** (zero lr, any horizon T): the step-0 gradient Grams
    of W_V and W_up are positive in every layer and head, and the step-0 gradients of the MLP gains, and of the
    attention gains when H ≥ 1, are not a.e. zero. -/
theorem witness_initPos_bwd (hw : Witness c) :
    (∀ l h, GramPos (c := c.scaleLr 0) T ((tfF (c.scaleLr 0)).net.mgrad (.v l h))) ∧
    (∀ l, GramPos (c := c.scaleLr 0) T ((tfF (c.scaleLr 0)).net.mgrad (.up l))) ∧
    (0 < c.H → ∀ l : Fin c.L, ¬ ∀ᵐ ξ ∂(stdPi ((tfF (c.scaleLr 0)).net.K T)),
      ∑ i, row0 (c.scaleLr 0) T (((tfF (c.scaleLr 0)).net.vgrad (.gA l)).l i) ξ *
        row0 (c.scaleLr 0) T (((tfF (c.scaleLr 0)).net.vgrad (.gA l)).r i) ξ = 0) ∧
    ∀ l : Fin c.L, ¬ ∀ᵐ ξ ∂(stdPi ((tfF (c.scaleLr 0)).net.K T)),
      ∑ i, row0 (c.scaleLr 0) T (((tfF (c.scaleLr 0)).net.vgrad (.gM l)).l i) ξ *
        row0 (c.scaleLr 0) T (((tfF (c.scaleLr 0)).net.vgrad (.gM l)).r i) ξ = 0 := by
  obtain ⟨hc', hz', o, p, -, hb⟩ := hw.zeroLr T
  have hres : ∀ l : Fin c.L, (c.scaleLr 0).res ≠ 0 := fun l =>
    div_ne_zero hw.c₀ (Nat.cast_ne_zero.2 l.pos.ne')
  exact ⟨fun l h => gramPos_v T hc' hz' hw.tokens ⟨p, hb⟩ (hres l) l h,
    fun l => gramPos_up T hc' hz' hw.tokens ⟨p, hb⟩ (hres l) hw.dact_zero l,
    fun hH l => gA_not_ae_zero T hc' hz' hw.tokens ⟨p, hb⟩ (hres l) hH l,
    fun l => gM_not_ae_zero T hc' hz' hw.tokens ⟨p, hb⟩ (hres l) hw.dact_zero l⟩

end TensorEngine.Programs.Transformer
