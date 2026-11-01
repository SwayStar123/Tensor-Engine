/- Init positivity through the transposed uses at zero lr: W_V, W_up and the block gains.

   Their left gradient factors are built from step-0 transposed uses: dv_r = Σ_p P_pr dA_p with dA = W_Oᵀ dy,
   dh_p = act'(h_p) dd_p with dd = W_downᵀ dx, da = Σ_h (W_Qᵀ dq + W_Kᵀ dk + W_Vᵀ dv), db = W_upᵀ dh. A transposed use
   whose input has positive second moment (dy, dx: they correlate with a readout row's init) has a nonzero Cholesky
   entry on a transposed use a of its matrix (`AdamNet.Net.exists_pg_ne_bwd`), and moving a's coordinate moves exactly
   the transposed uses of a's matrix, linearly, and no forward row (`AdamNet.Net.uStar_update_bwd`). Hence:
   * some dv_r (P lower triangular with a positive diagonal) and some dh_p (move h_p to 0 first, act'(0) ≠ 0) has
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

/-- The Gaussian coordinate of the step-0 slot of instruction a. -/
abbrev slotIdx (a : Tag c.L c.H c.S c.O) : Fin ((tfNet c).K T) := ⟨(tfNet c).slot a 0, Net.slot_lt_K (Nat.zero_le T) a⟩

/-- The limit Cholesky entry of the step-0 use b on the step-0 use a. -/
abbrev chol0 (a b : Tag c.L c.H c.S c.O) : ℝ :=
  GenX.pg ((tfNet c).thStar T ((tfNet c).Ostar T)) 0 ((tfNet c).slot b 0) ((tfNet c).slot a 0)

/-! ### Rows through the transposed uses -/

section Rows

variable (hz : ∀ g, c.lr g = 0)
include hz

lemma row0_dv (l : Fin c.L) (h : Fin c.H) (r : Fin c.S) (ξ : Fin ((tfNet c).K T) → ℝ) :
    row0 c T (.row (.dv l h r)) ξ =
      ∑ p, causalSoftmaxRow p (fun j => ms0 c T (.s l h p j)) r * us0 T (.dA l h p) ξ := by
  have hv : (tfNet c).ins (.dv l h r) = .row (.sum fun p => .scl (fun u => causalSoftmaxRow p u r) (Tag.s l h p)
      (.row (.dA l h p))) := rfl
  rw [row0, Net.reR_row_row _ _ _ tfNet_wf hv, Net.reR_sum]
  refine sum_congr rfl fun p _ => ?_
  rw [Net.reR_scl, ← row0, row0_use T hz (b := .dA l h p) (Or.inr rfl)]
  simp only [momR_zStar0 T (b := .s l h p _) rfl]

lemma row0_dh (l : Fin c.L) (p : Fin c.S) (ξ : Fin ((tfNet c).K T) → ℝ) :
    row0 c T (.row (.dh l p)) ξ = c.dact (us0 T (.hid l p) ξ) * us0 T (.dd l p) ξ := by
  have h : (tfNet c).ins (.dh l p) = .row (.bmul c.dact (.row (.hid l p)) (.row (.dd l p))) := rfl
  rw [row0, Net.reR_row_row _ _ _ tfNet_wf h]
  show c.dact (row0 c T (.row (.hid l p)) ξ) * row0 c T (.row (.dd l p)) ξ = _
  rw [row0_use T hz (Or.inl rfl), row0_use T hz (Or.inr rfl)]

lemma row0_da (l : Fin c.L) (p : Fin c.S) (ξ : Fin ((tfNet c).K T) → ℝ) :
    row0 c T (.row (.da l p)) ξ = ∑ h, (us0 T (.bq l h p) ξ + us0 T (.bk l h p) ξ + us0 T (.bv l h p) ξ) := by
  have hd : (tfNet c).ins (.da l p) =
      .row (.sum fun h => .sum ![.row (.bq l h p), .row (.bk l h p), .row (.bv l h p)]) := rfl
  rw [row0, Net.reR_row_row _ _ _ tfNet_wf hd, Net.reR_sum]
  refine sum_congr rfl fun h _ => ?_
  rw [Net.reR_sum, Fin.sum_univ_three]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons]
  rw [← row0, ← row0, ← row0, row0_use T hz (Or.inr rfl), row0_use T hz (Or.inr rfl), row0_use T hz (Or.inr rfl)]

end Rows

lemma row0_nrm {ε : ℝ} {ms : Tag c.L c.H c.S c.O} {e e' e'' : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (hms : (tfNet c).ins ms = .mom e' e'') (ξ : Fin ((tfNet c).K T) → ℝ) :
    row0 c T (nrm ε ms e) ξ = NormNet.sN ε (ms0 c T ms) * row0 c T e ξ := by
  rw [nrm, row0, Net.reR_scl, momR_zStar0 T hms]

/-! ### Moving the coordinate of a transposed use -/

section Move

variable (hc : Reg c)
include hc

/-- A step-0 transposed use b moves with the coordinate of the transposed use a by its Cholesky entry on a when b
    uses a's matrix at or after a, and not at all otherwise. -/
lemma us0_update_bwd {a b : Tag c.L c.H c.S c.O} {ka kb : Mat c.L c.H}
    {ea eb : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)} (ha : (tfNet c).ins a = .bwd ka ea)
    (hb : (tfNet c).ins b = .bwd kb eb) (ζ : Fin ((tfNet c).K T) → ℝ) (x : ℝ) :
    us0 T b (Function.update ζ (slotIdx T a) x) = us0 T b ζ +
      (if ka = kb ∧ (tfNet c).N.idx a ≤ (tfNet c).N.idx b then chol0 T a b else 0) * (x - ζ (slotIdx T a)) :=
  Net.uStar_update_bwd (tfNet_reg hc) (Net.outerPL_star T (tfNet_reg hc)) ha hb (fun _ _ _ h => idx_fwd_lt_bwd h ha) ζ x

/-- A transposed use whose input has positive second moment has a nonzero Cholesky entry on a transposed use of its
    matrix at or before it. -/
lemma exists_chol0_ne {b : Tag c.L c.H c.S c.O} {k : Mat c.L c.H} {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (hb : (tfNet c).ins b = .bwd k e) (hpos : 0 < ∫ ξ, row0 c T e ξ ^ 2 ∂(stdPi ((tfNet c).K T))) :
    ∃ a e', (tfNet c).ins a = .bwd k e' ∧ (tfNet c).N.idx a ≤ (tfNet c).N.idx b ∧ chol0 T a b ≠ 0 :=
  Net.exists_pg_ne_bwd (tfNet_reg hc) (Net.outerPL_star T (tfNet_reg hc)) tfNet_wf hb hpos

/-- A step-0 row correlated with a readout row's init has positive second moment. -/
lemma sq_pos_of_corr (o : Fin c.O) {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)} (hre : e.Reg (tfNet c).Bdd)
    (h : ∫ ξ, row0 c T e ξ * xiV c T (.rd o) ξ ∂(stdPi ((tfNet c).K T)) ≠ 0) :
    0 < ∫ ξ, row0 c T e ξ ^ 2 ∂(stdPi ((tfNet c).K T)) := by
  obtain ⟨L, p, hpl⟩ := pl_row0 T hc hre
  by_cases h0 : ∀ ξ, row0 c T e ξ = 0
  · simp [h0] at h
  · push Not at h0
    obtain ⟨ξ, hξ⟩ := h0
    exact integral_sq_pos_of_ne hpl hξ

/-- **A gradient Σ_p L_p R_p of step-0 rows is not a.e. zero** when moving coordinate j moves each L_p by w_p (x − ξ_j),
    no R_p, and Σ_p w_p R_p has positive second moment (`not_ae_zero_of_update`). -/
lemma sum_not_ae_zero {fl fr : Fin c.S → RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (hfl : ∀ p, (fl p).Reg (tfNet c).Bdd) (hfr : ∀ p, (fr p).Reg (tfNet c).Bdd) (j : Fin ((tfNet c).K T))
    {w : Fin c.S → ℝ} (hL : ∀ p ζ x, row0 c T (fl p) (Function.update ζ j x) = row0 c T (fl p) ζ + w p * (x - ζ j))
    (hR : ∀ p ζ x, row0 c T (fr p) (Function.update ζ j x) = row0 c T (fr p) ζ)
    (hpos : 0 < ∫ ζ, (∑ p, w p * row0 c T (fr p) ζ) ^ 2 ∂(stdPi ((tfNet c).K T))) :
    ¬ ∀ᵐ ζ ∂(stdPi ((tfNet c).K T)), ∑ p, row0 c T (fl p) ζ * row0 c T (fr p) ζ = 0 := by
  have hcont : ∀ e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O), e.Reg (tfNet c).Bdd → Continuous (row0 c T e) :=
    fun e he => by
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
lemma gramPos_of_diag {fl fr : Fin c.S → RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (hfl : ∀ p, (fl p).Reg (tfNet c).Bdd) (hfr : ∀ p, (fr p).Reg (tfNet c).Bdd) {σ : Fin c.S → ℝ} (hσ : ∀ p, 0 < σ p)
    (hgram : ∀ w : Fin c.S → ℝ, ∑ p, σ p * w p ^ 2 ≤ ∫ ζ, (∑ p, w p * row0 c T (fr p) ζ) ^ 2 ∂(stdPi ((tfNet c).K T)))
    {r : Fin c.S} (hr : 0 < ∫ ξ, row0 c T (fl r) ξ ^ 2 ∂(stdPi ((tfNet c).K T))) : GramPos T fl fr := by
  have hreg := tfNet_reg hc
  refine lt_of_lt_of_le ?_ (gram_ge_diag (Net.l2Vec_rows hreg (Net.outerPL_star T hreg) 0 hfl)
    (Net.l2Vec_rows hreg (Net.outerPL_star T hreg) 0 hfr) hgram)
  exact lt_of_lt_of_le (mul_pos (hσ r) hr) (single_le_sum (f := fun p => σ p * ∫ ξ, row0 c T (fl p) ξ ^ 2
    ∂(stdPi ((tfNet c).K T))) (fun p _ => mul_nonneg (hσ p).le (integral_nonneg fun _ => sq_nonneg _)) (mem_univ r))

/-- The residual-scaled stream gradients dx, dy at a position of nonzero top correlation have positive second
    moment. -/
lemma sq_pos_res (hres : c.res ≠ 0) {o : Fin c.O} {p : Fin c.S} (hp : bTop T o p ≠ 0) {b : Tag c.L c.H c.S c.O}
    (hbo : ∫ ξ, row0 c T (.row b) ξ * xiV c T (.rd o) ξ ∂(stdPi ((tfNet c).K T)) = bTop T o p) :
    0 < ∫ ξ, row0 c T (smul c.res (.row b)) ξ ^ 2 ∂(stdPi ((tfNet c).K T)) := by
  refine sq_pos_of_corr T hc o ⟨lip_const_mul _, trivial⟩ ?_
  simp only [row0, smul, Net.reR_lip]
  simp_rw [mul_assoc]
  rw [integral_const_mul]
  exact mul_ne_zero hres (hbo ▸ hp)

end Move

/-- Scaling the positions of a family with Gram ⪰ I by σ gives Gram ⪰ diag(σ²). -/
lemma gram_scaled {X Y : Fin c.S → (Fin ((tfNet c).K T) → ℝ) → ℝ}
    (hgram : ∀ w : Fin c.S → ℝ, ∑ p, w p ^ 2 ≤ ∫ ζ, (∑ p, w p * X p ζ) ^ 2 ∂(stdPi ((tfNet c).K T)))
    {σ : Fin c.S → ℝ} (hY : ∀ p ζ, Y p ζ = σ p * X p ζ) (w : Fin c.S → ℝ) :
    ∑ p, σ p ^ 2 * w p ^ 2 ≤ ∫ ζ, (∑ p, w p * Y p ζ) ^ 2 ∂(stdPi ((tfNet c).K T)) := by
  refine ((hgram fun p => w p * σ p).trans_eq' (sum_congr rfl fun p _ => by ring)).trans_eq
    (integral_congr_ae (Filter.Eventually.of_forall fun ζ => ?_))
  simp only [hY]
  exact congrArg (· ^ 2) (sum_congr rfl fun p _ => by ring)

/-! ### W_V and W_up -/

section Init

variable (hc : Reg c) (hz : ∀ g, c.lr g = 0) (htok : ∀ p q, ∑ a, c.x p a * c.x q a = if p = q then 1 else 0)
  {o : Fin c.O} (hb : ∃ p, bTop T o p ≠ 0) (hres : c.res ≠ 0)
include hc hz htok hb hres

omit htok in
/-- **Some dv_r of every layer and head has positive second moment.** -/
theorem exists_dv_sq_pos (l : Fin c.L) (h : Fin c.H) :
    ∃ r, 0 < ∫ ξ, row0 c T (.row (.dv l h r)) ξ ^ 2 ∂(stdPi ((tfNet c).K T)) := by
  obtain ⟨q, hq⟩ := hb
  obtain ⟨a, e', ha, hidx, hne⟩ := exists_chol0_ne T hc (b := .dA l h q) rfl
    (sq_pos_res T hc hres hq (integral_dy_mul_rd T hc hz o l q))
  have hmv := us0_update_bwd T hc ha (b := .dA l h q) rfl 0 1
  rw [ite_eq_left ⟨rfl, hidx⟩] at hmv
  obtain ⟨ζ, hζ⟩ : ∃ ζ, us0 T (.dA l h q) ζ ≠ 0 := by
    by_contra h0
    push Not at h0
    rw [h0, h0] at hmv
    simp only [Pi.zero_apply, sub_zero, mul_one, zero_add] at hmv
    exact hne hmv.symm
  obtain ⟨r, hr⟩ := exists_causal_ne (b := fun p => us0 T (.dA l h p) ζ) ⟨q, hζ⟩ fun p j => ms0 c T (.s l h p j)
  obtain ⟨L, p, hpl⟩ := pl_row0 T hc (e := .row (.dv l h r)) trivial
  refine ⟨r, integral_sq_pos_of_ne hpl (x := ζ) ?_⟩
  rw [row0_dv T hz]
  simpa only [mul_comm] using hr

/-- **W_V^{lh}: the step-0 gradient Gram is positive.** -/
theorem gramPos_v (l : Fin c.L) (h : Fin c.H) :
    GramPos T ((tfNet c).mgrad (.v l h)).l ((tfNet c).mgrad (.v l h)).r := by
  show GramPos T (fun p => .row (.dv l h p)) (fun p => .row (.a l p))
  obtain ⟨r, hr⟩ := exists_dv_sq_pos T hc hz hb hres l h
  exact gramPos_of_diag T hc (fun _ => trivial) (fun _ => trivial)
    (fun p => pow_pos (sN_pos hc.εN (ms0 c T (.msx l.castSucc p))) 2)
    (gram_scaled T (fun w => gram_x T hc hz htok l.castSucc w) fun p ζ => row0_a T l p ζ) hr

/-- **Some dh_p of every layer has positive second moment** (act'(0) ≠ 0): move h_p to 0 with its own coordinate (a
    nonzero W_up pivot), then dd_p with the coordinate of a W_down transposed use. -/
theorem exists_dh_sq_pos (hdact : c.dact 0 ≠ 0) (l : Fin c.L) :
    ∃ p, 0 < ∫ ξ, row0 c T (.row (.dh l p)) ξ ^ 2 ∂(stdPi ((tfNet c).K T)) := by
  obtain ⟨p, hp⟩ := hb
  obtain ⟨a, e', ha, hidx, hne⟩ := exists_chol0_ne T hc (b := .dd l p) rfl
    (sq_pos_res T hc hres hp (integral_dx_mul_rd T hc hz o l.succ p))
  have hpiv := pivot_up T hc hz htok l p
  set jh := slotIdx T (.hid l p)
  set ζ₁ := Function.update (0 : Fin ((tfNet c).K T) → ℝ) jh
    (-us0 T (.hid l p) 0 / GenX.pg ((tfNet c).thStar T ((tfNet c).Ostar T)) 0 jh jh)
  have h1 : us0 T (.hid l p) ζ₁ = 0 := by
    have hpiv' : GenX.pg ((tfNet c).thStar T ((tfNet c).Ostar T)) 0 jh jh ≠ 0 := hpiv
    rw [us0, Net.uStar_eq_zG jh.isLt, zG_update_self, ← Net.uStar_eq_zG jh.isLt]
    field_simp
    simp only [Pi.zero_apply, mul_zero, sub_zero]
    exact sub_self _
  set ζ₂ := Function.update ζ₁ (slotIdx T a) (ζ₁ (slotIdx T a) + 1)
  have hlt : (tfNet c).slot (.hid l p) 0 < (tfNet c).slot a 0 := by
    have := idx_fwd_lt_bwd (b := .hid l p) rfl ha
    unfold Net.slot
    omega
  have h2 : us0 T (.hid l p) ζ₂ = us0 T (.hid l p) ζ₁ :=
    Net.uStar_prefix (fun j hj => Function.update_of_ne (Fin.ne_of_val_ne hj.ne) _ _) hlt
  have h3 : us0 T (.dd l p) ζ₂ = us0 T (.dd l p) ζ₁ + chol0 T a (.dd l p) := by
    rw [us0_update_bwd T hc ha (b := .dd l p) rfl, ite_eq_left ⟨rfl, hidx⟩]
    ring
  obtain ⟨L, q, hpl⟩ := pl_row0 T hc (e := .row (.dh l p)) trivial
  refine ⟨p, integral_sq_pos_of_ne_pair hpl (x := ζ₂) (y := ζ₁) ?_⟩
  rw [row0_dh T hz, row0_dh T hz, h2, h1, h3, mul_add]
  intro h
  exact mul_ne_zero hdact hne (by linarith)

/-- **W_up^l: the step-0 gradient Gram is positive** (act'(0) ≠ 0). -/
theorem gramPos_up (hdact : c.dact 0 ≠ 0) (l : Fin c.L) :
    GramPos T ((tfNet c).mgrad (.up l)).l ((tfNet c).mgrad (.up l)).r := by
  show GramPos T (fun p => .row (.dh l p)) (fun p => .row (.b l p))
  obtain ⟨r, hr⟩ := exists_dh_sq_pos T hc hz htok hb hres hdact l
  exact gramPos_of_diag T hc (fun _ => trivial) (fun _ => trivial)
    (fun p => pow_pos (sN_pos hc.εN (ms0 c T (.msy l p))) 2)
    (gram_scaled T (fun w => gram_y T hc hz htok l w) fun p ζ => row0_b T l p ζ) hr

/-! ### The block gains -/

/-- **The attention gain's step-0 gradient Σ_p da_p x̂_p is not a.e. zero** (H ≥ 1): it moves with the coordinate of
    a W_V^{l0} transposed use, with slope Σ_p w_p x̂_p, w ≠ 0. -/
theorem gA_not_ae_zero (hH : 0 < c.H) (l : Fin c.L) :
    ¬ ∀ᵐ ξ ∂(stdPi ((tfNet c).K T)), ∑ p, row0 c T (.row (.da l p)) ξ *
      row0 c T (nrm c.εN (.msx l.castSucc p) (.row (.x l.castSucc p))) ξ = 0 := by
  set h₀ : Fin c.H := ⟨0, hH⟩
  obtain ⟨r, hr⟩ := exists_dv_sq_pos T hc hz hb hres l h₀
  obtain ⟨a, e', ha, hidx, hne⟩ := exists_chol0_ne T hc (b := .bv l h₀ r) rfl hr
  set w : Fin c.S → ℝ := fun p => if (tfNet c).N.idx a ≤ (tfNet c).N.idx (.bv l h₀ p) then chol0 T a (.bv l h₀ p) else 0
  have hrk := rk_bwd ha
  have hl := l.isLt
  have hR : ∀ p, ∀ R, 12 * c.L + 7 ≤ R →
      (nrm (Vc := Vec c.L c.d c.O) c.εN (Tag.msx l.castSucc p) (.row (.x l.castSucc p))).Reads
        fun b : Tag c.L c.H c.S c.O => b.rk < R :=
    fun p R hR => by
      simp [nrm, RE.Reads, Tag.rk]
      omega
  refine sum_not_ae_zero T hc (fun _ => trivial) (fun _ => ⟨pl_sN hc.εN, trivial⟩) (slotIdx T a) (w := w)
    (fun p ζ x => ?_) (fun p ζ x => row0_update T (hR p _ hrk) ζ x) ?_
  · have hh : ∀ h, us0 T (.bq l h p) (Function.update ζ (slotIdx T a) x) +
        us0 T (.bk l h p) (Function.update ζ (slotIdx T a) x) + us0 T (.bv l h p) (Function.update ζ (slotIdx T a) x) =
        us0 T (.bq l h p) ζ + us0 T (.bk l h p) ζ + us0 T (.bv l h p) ζ +
          if h = h₀ then w p * (x - ζ (slotIdx T a)) else 0 := fun h => by
      rw [us0_update_bwd T hc ha (b := .bq l h p) rfl, us0_update_bwd T hc ha (b := .bk l h p) rfl,
        us0_update_bwd T hc ha (b := .bv l h p) rfl]
      by_cases hh : h = h₀
      · subst hh
        simp [w]
        ring
      · simp [hh, Ne.symm hh]
    rw [row0_da T hz, row0_da T hz]
    simp_rw [hh]
    rw [sum_add_distrib, sum_ite_eq' univ h₀]
    simp
  · refine (pos_of_gram T (fun w => gram_x T hc hz htok l.castSucc w)
      (fun p => sN_pos hc.εN (ms0 c T (.msx l.castSucc p))) r (w := w) (by simp [w, hidx, hne])).trans_eq
      (integral_congr_ae (Filter.Eventually.of_forall fun ζ => ?_))
    simp only [row0_nrm T (ms := .msx l.castSucc _) rfl]

/-- **The MLP gain's step-0 gradient Σ_p db_p ŷ_p is not a.e. zero** (act'(0) ≠ 0): it moves with the coordinate of
    a W_up transposed use, with slope Σ_p w_p ŷ_p, w ≠ 0. -/
theorem gM_not_ae_zero (hdact : c.dact 0 ≠ 0) (l : Fin c.L) :
    ¬ ∀ᵐ ξ ∂(stdPi ((tfNet c).K T)), ∑ p, row0 c T (.row (.db l p)) ξ *
      row0 c T (nrm c.εN (.msy l p) (.row (.y l p))) ξ = 0 := by
  obtain ⟨r, hr⟩ := exists_dh_sq_pos T hc hz htok hb hres hdact l
  obtain ⟨a, e', ha, hidx, hne⟩ := exists_chol0_ne T hc (b := .db l r) rfl hr
  set w : Fin c.S → ℝ := fun p => if (tfNet c).N.idx a ≤ (tfNet c).N.idx (.db l p) then chol0 T a (.db l p) else 0
  have hrk := rk_bwd ha
  have hl := l.isLt
  have hR : ∀ p, ∀ R, 12 * c.L + 7 ≤ R → (nrm (Vc := Vec c.L c.d c.O) c.εN (Tag.msy l p) (.row (.y l p))).Reads
      fun b : Tag c.L c.H c.S c.O => b.rk < R :=
    fun p R hR => by
      simp [nrm, RE.Reads, Tag.rk]
      omega
  refine sum_not_ae_zero T hc (fun _ => trivial) (fun _ => ⟨pl_sN hc.εN, trivial⟩) (slotIdx T a) (w := w)
    (fun p ζ x => ?_) (fun p ζ x => row0_update T (hR p _ hrk) ζ x) ?_
  · rw [row0_use T hz (Or.inr rfl), row0_use T hz (Or.inr rfl), us0_update_bwd T hc ha (b := .db l p) rfl]
    simp [w, ite_mul]
  · refine (pos_of_gram T (fun w => gram_y T hc hz htok l w) (fun p => sN_pos hc.εN (ms0 c T (.msy l p))) r
      (w := w) (by simp [w, hidx, hne])).trans_eq (integral_congr_ae (Filter.Eventually.of_forall fun ζ => ?_))
    simp only [row0_nrm T (ms := .msy l _) rfl]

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
    (∀ l h, GramPos (c := c.scaleLr 0) T ((tfNet (c.scaleLr 0)).mgrad (.v l h)).l
      ((tfNet (c.scaleLr 0)).mgrad (.v l h)).r) ∧
    (∀ l, GramPos (c := c.scaleLr 0) T ((tfNet (c.scaleLr 0)).mgrad (.up l)).l
      ((tfNet (c.scaleLr 0)).mgrad (.up l)).r) ∧
    (0 < c.H → ∀ l : Fin c.L, ¬ ∀ᵐ ξ ∂(stdPi ((tfNet (c.scaleLr 0)).K T)),
      ∑ p, row0 (c.scaleLr 0) T (.row (.da l p)) ξ *
        row0 (c.scaleLr 0) T (nrm c.εN (.msx l.castSucc p) (.row (.x l.castSucc p))) ξ = 0) ∧
    ∀ l : Fin c.L, ¬ ∀ᵐ ξ ∂(stdPi ((tfNet (c.scaleLr 0)).K T)), ∑ p, row0 (c.scaleLr 0) T (.row (.db l p)) ξ *
      row0 (c.scaleLr 0) T (nrm c.εN (.msy l p) (.row (.y l p))) ξ = 0 := by
  obtain ⟨hc', hz', o, p, -, hb⟩ := hw.zeroLr T
  have hres : ∀ l : Fin c.L, (c.scaleLr 0).res ≠ 0 := fun l =>
    div_ne_zero hw.c₀ (Nat.cast_ne_zero.2 l.pos.ne')
  exact ⟨fun l h => gramPos_v T hc' hz' hw.tokens ⟨p, hb⟩ (hres l) l h,
    fun l => gramPos_up T hc' hz' hw.tokens ⟨p, hb⟩ (hres l) hw.dact_zero l,
    fun hH l => gA_not_ae_zero T hc' hz' hw.tokens ⟨p, hb⟩ (hres l) hH l,
    fun l => gM_not_ae_zero T hc' hz' hw.tokens ⟨p, hb⟩ (hres l) hw.dact_zero l⟩

end TensorEngine.Programs.Transformer
