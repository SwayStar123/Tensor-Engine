/- The transformer's frozen limit at zero lr: the forward Gram matrices are positive definite.

   At step 0 the residual branches are first-in-time uses of fresh matrices (W_O, W_down), uncorrelated with the
   stream that feeds them (`AdamNet.Net.integral_mul_use0`), so adding them only adds a PSD Gram:
   Gram(x_l) ⪰ Gram(y_l) ⪰ ... ⪰ Gram(x_0) = token Gram = I (`gram_x`, `gram_y`). The norms scale positions by
   sN(ms) > 0, so the inputs of W_V (a_l) and W_up (b_l) are L²-independent and the pivots of their uses are nonzero
   (`pivot_v`, `pivot_up`). -/
import TensorEngine.Proofs.AdamNet.SupportGram
import TensorEngine.Proofs.Blocks.GaussLin
import TensorEngine.Proofs.Transformer.Init

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet GenX Ops
open Limits (PseudoLipschitz)

variable {c : Cfg} (T : ℕ)

/-- Unfold an instruction of the table. -/
local macro "ins_tac" : tactic => `(tactic| (
  simp [tfNet, tfIns, RE.Reads, gnorm, nrm, smul, Tag.rk, Tag.bw] at *))

/-- The step-0 limit G-var of instruction b. -/
abbrev us0 (b : Tag c.L c.H c.S c.O) (ξ : Fin ((tfNet c).K T) → ℝ) : ℝ :=
  (tfNet c).uStar T ((tfNet c).Ostar T) ξ ((tfNet c).slot b 0)

/-! ### The forward rows at step 0 -/

section Rows

variable (hz : ∀ g, c.lr g = 0)
include hz

lemma row0_use {b : Tag c.L c.H c.S c.O} {k : Mat c.L c.H} {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (h : (tfNet c).ins b = .fwd k e ∨ (tfNet c).ins b = .bwd k e) (ξ : Fin ((tfNet c).K T) → ℝ) :
    row0 c T (.row b) ξ = us0 T b ξ :=
  Net.reR_row_use (zeroLr c hz) h

omit hz in
lemma row0_x0 (p : Fin c.S) (ξ : Fin ((tfNet c).K T) → ℝ) :
    row0 c T (.row (.x 0 p)) ξ = ∑ a, c.x p a * xiV c T (.emb a) ξ := by
  have h : (tfNet c).ins (.x 0 p) = .row (.sum fun a => smul (c.x p a) (.vpar (.emb a))) := by
    simp [tfNet, tfIns]
  rw [row0, Net.reR_row_row _ _ _ tfNet_wf h, Net.reR_sum]
  refine sum_congr rfl fun a _ => ?_
  rw [smul, Net.reR_lip, ← row0, vpar0_free T rfl]

lemma row0_xs (l : Fin c.L) (p : Fin c.S) (ξ : Fin ((tfNet c).K T) → ℝ) :
    row0 c T (.row (.x l.succ p)) ξ = row0 c T (.row (.y l p)) ξ + c.res * us0 T (.dn l p) ξ := by
  have h : (tfNet c).ins (.x l.succ p) = .row (.sum ![.row (.y l p), smul c.res (.row (.dn l p))]) := by
    simp [tfNet, tfIns]
  rw [row0, Net.reR_row_row _ _ _ tfNet_wf h, Net.reR_sum, Fin.sum_univ_two]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, smul, Net.reR_lip]
  rw [← row0, ← row0, row0_use T hz (b := .dn l p) (Or.inl rfl)]

lemma row0_y (l : Fin c.L) (p : Fin c.S) (ξ : Fin ((tfNet c).K T) → ℝ) :
    row0 c T (.row (.y l p)) ξ = row0 c T (.row (.x l.castSucc p)) ξ + c.res * ∑ h, us0 T (.o l h p) ξ := by
  have h : (tfNet c).ins (.y l p) = .row (.sum ![.row (.x l.castSucc p),
      smul c.res (.sum fun h => .row (.o l h p))]) := rfl
  rw [row0, Net.reR_row_row _ _ _ tfNet_wf h, Net.reR_sum, Fin.sum_univ_two]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, smul, Net.reR_lip, Net.reR_sum]
  rw [← row0]
  congr 2
  exact sum_congr rfl fun h _ => row0_use T hz (b := .o l h p) (Or.inl rfl) ξ

omit hz in
lemma row0_a (l : Fin c.L) (p : Fin c.S) (ξ : Fin ((tfNet c).K T) → ℝ) :
    row0 c T (.row (.a l p)) ξ =
      NormNet.sN c.εN (ms0 c T (.msx l.castSucc p)) * row0 c T (.row (.x l.castSucc p)) ξ := by
  have h : (tfNet c).ins (.a l p) = .row (gnorm c.εN (.gA l) (.msx l.castSucc p) (.row (.x l.castSucc p))) := rfl
  rw [row0, Net.reR_row_row _ _ _ tfNet_wf h, gnorm, nrm, Net.reR_vmul, Net.reR_scl, vpar0_gain T (v := .gA l) rfl,
    one_mul, momR_zStar0 T rfl]

omit hz in
lemma row0_b (l : Fin c.L) (p : Fin c.S) (ξ : Fin ((tfNet c).K T) → ℝ) :
    row0 c T (.row (.b l p)) ξ = NormNet.sN c.εN (ms0 c T (.msy l p)) * row0 c T (.row (.y l p)) ξ := by
  have h : (tfNet c).ins (.b l p) = .row (gnorm c.εN (.gM l) (.msy l p) (.row (.y l p))) := rfl
  rw [row0, Net.reR_row_row _ _ _ tfNet_wf h, gnorm, nrm, Net.reR_vmul, Net.reR_scl, vpar0_gain T (v := .gM l) rfl,
    one_mul, momR_zStar0 T rfl]

lemma row0_A (l : Fin c.L) (h : Fin c.H) (p : Fin c.S) (ξ : Fin ((tfNet c).K T) → ℝ) :
    row0 c T (.row (.A l h p)) ξ = ∑ r, causalSoftmaxRow p (fun j => ms0 c T (.s l h p j)) r * us0 T (.v l h r) ξ := by
  have hA : (tfNet c).ins (.A l h p) = .row (.sum fun r => .scl (fun u => causalSoftmaxRow p u r) (Tag.s l h p)
      (.row (.v l h r))) := rfl
  rw [row0, Net.reR_row_row _ _ _ tfNet_wf hA, Net.reR_sum]
  refine sum_congr rfl fun r _ => ?_
  rw [Net.reR_scl, ← row0, row0_use T hz (b := .v l h r) (Or.inl rfl)]
  simp only [momR_zStar0 T (b := .s l h p _) rfl]

end Rows


/-! ### The uses of one matrix -/

section Uses

variable {b : Tag c.L c.H c.S c.O} {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}

lemma fwd_down {l : Fin c.L} (h : (tfNet c).ins b = .fwd (.down l) e) : ∃ p, b = .dn l p := by
  cases b
  case x l p => cases l using Fin.cases <;> ins_tac
  case dx l p => cases l using Fin.lastCases <;> ins_tac
  case dn l' p => exact ⟨p, by simp_all [tfNet, tfIns]⟩
  all_goals ins_tac

lemma fwd_o {l : Fin c.L} {h : Fin c.H} (hb : (tfNet c).ins b = .fwd (.o l h) e) : ∃ p, b = .o l h p := by
  cases b
  case x l p => cases l using Fin.cases <;> ins_tac
  case dx l p => cases l using Fin.lastCases <;> ins_tac
  case o l' h' p => exact ⟨p, by simp_all [tfNet, tfIns]⟩
  all_goals ins_tac

lemma fwd_v {l : Fin c.L} {h : Fin c.H} (hb : (tfNet c).ins b = .fwd (.v l h) e) : ∃ p, b = .v l h p := by
  cases b
  case x l p => cases l using Fin.cases <;> ins_tac
  case dx l p => cases l using Fin.lastCases <;> ins_tac
  case v l' h' p => exact ⟨p, by simp_all [tfNet, tfIns]⟩
  all_goals ins_tac

lemma fwd_up {l : Fin c.L} (h : (tfNet c).ins b = .fwd (.up l) e) : ∃ p, b = .hid l p := by
  cases b
  case x l p => cases l using Fin.cases <;> ins_tac
  case dx l p => cases l using Fin.lastCases <;> ins_tac
  case hid l' p => exact ⟨p, by simp_all [tfNet, tfIns]⟩
  all_goals ins_tac

/-- Every forward use comes before every transposed use. -/
lemma idx_fwd_lt_bwd {b' : Tag c.L c.H c.S c.O} {k k' : Mat c.L c.H} {e' : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (h : (tfNet c).ins b = .fwd k e) (h' : (tfNet c).ins b' = .bwd k' e') :
    (tfNet c).N.idx b < (tfNet c).N.idx b' :=
  (tfNet c).N.mono b b' (by
    have h1 := rk_fwd h
    have h2 := rk_bwd h'
    simp only [tfNet, numbering_rk]
    omega)

end Uses


/-! ### The forward Gram matrices -/

section Gram

variable (hc : Reg c)
include hc

lemma plx_row0 {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)} (hre : e.Reg (tfNet c).Bdd) : Plx (row0 c T e) :=
  (tfNet c).genPL_reR (tfNet_reg hc) 0 hre _ _ _ (Net.plx_uStar (tfNet_reg hc) T (Net.outerPL_star T (tfNet_reg hc)))
    (Net.plx_zStar (tfNet_reg hc) T (Net.outerPL_star T (tfNet_reg hc)))

lemma plx_us0 (b : Tag c.L c.H c.S c.O) : Plx (us0 T b) :=
  Net.plx_uStar (tfNet_reg hc) T (Net.outerPL_star T (tfNet_reg hc)) _

lemma plx_wsum_row {ι : Type*} [Fintype ι] (w : ι → ℝ) (f : ι → Tag c.L c.H c.S c.O) :
    Plx fun ξ => ∑ i, w i * row0 c T (.row (f i)) ξ :=
  AdamMlp.Plx.sum _ fun i _ => (plx_const _).mul (plx_row0 T hc (e := .row (f i)) trivial)

omit hc in
/-- A step-0 row reading ranks below a does not move with the coordinate of a's step-0 slot. -/
lemma row0_update {a : Tag c.L c.H c.S c.O} {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (he : e.Reads fun b => b.rk < a.rk) (ζ : Fin ((tfNet c).K T) → ℝ) (x : ℝ) :
    row0 c T e (Function.update ζ ⟨(tfNet c).slot a 0, Net.slot_lt_K (Nat.zero_le T) a⟩ x) = row0 c T e ζ :=
  Net.reR0_prefix tfNet_wf he fun _ hj => Function.update_of_ne (Fin.ne_of_val_ne hj.ne) _ _

/-- **A first-in-time forward use is uncorrelated with every function of the rows below it** (rank < r ≤ the
    rank of every forward use of its matrix). -/
lemma integral_mul_fwd0 {b : Tag c.L c.H c.S c.O} {k : Mat c.L c.H} {e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)}
    (hb : (tfNet c).ins b = .fwd k e) {ι : Type*} [Fintype ι] (w : ι → ℝ) (f : ι → Tag c.L c.H c.S c.O)
    (hf : ∀ i b' e', (tfNet c).ins b' = .fwd k e' → (f i).rk < b'.rk) :
    ∫ ζ, (∑ i, w i * row0 c T (.row (f i)) ζ) * us0 T b ζ ∂(stdPi ((tfNet c).K T)) = 0 := by
  have hreg := tfNet_reg hc
  obtain ⟨L, p, hpl⟩ := (plx_wsum_row T hc w f).pl
  refine Net.integral_mul_use0 hreg (Net.outerPL_star T hreg) hb (fun b' e' h' => idx_fwd_lt_bwd hb h') hpl
    fun b' e' h' ζ x => sum_congr rfl fun i _ => ?_
  rw [row0_update T (a := b') (by simpa [RE.Reads] using hf i b' e' h')]

omit hc in
/-- The token Gram: E[(Σ_p w_p x_0p)²] = Σ_p w_p² (orthonormal tokens). -/
lemma gram_x0 (htok : ∀ p q, ∑ a, c.x p a * c.x q a = if p = q then 1 else 0) (w : Fin c.S → ℝ) :
    ∫ ζ, (∑ p, w p * row0 c T (.row (.x 0 p)) ζ) ^ 2 ∂(stdPi ((tfNet c).K T)) = ∑ p, w p ^ 2 := by
  have hinj : Function.Injective fun a : Fin c.d => (⟨(tfNet c).vslot (.emb a), Net.vslot_lt_K T _⟩ :
      Fin ((tfNet c).K T)) := fun a a' h => by
    have := (Fintype.equivFin _).injective (Fin.ext (Fin.mk.inj_iff.1 h))
    exact Vec.emb.inj this
  have e : ∀ ζ, ∑ p, w p * row0 c T (.row (.x 0 p)) ζ
      = ∑ a, (∑ p, w p * c.x p a) * ζ ⟨(tfNet c).vslot (.emb a), Net.vslot_lt_K T _⟩ := fun ζ => by
    simp_rw [row0_x0 T, mul_sum, sum_mul]
    rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  simp_rw [e, sq]
  rw [integral_lin_mul_lin hinj]
  simp_rw [sum_mul, mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun p _ => ?_
  rw [sum_comm]
  have : ∀ q, ∑ a, w p * c.x p a * (w q * c.x q a) = w p * w q * (if p = q then 1 else 0) := fun q => by
    rw [← htok p q, mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  simp_rw [this]
  simp

variable (hz : ∀ g, c.lr g = 0)
include hz

/-- The attention branch only adds: E[(Σ w x_l)²] ≤ E[(Σ w y_l)²]. -/
lemma gram_y_ge (l : Fin c.L) (w : Fin c.S → ℝ) :
    ∫ ζ, (∑ p, w p * row0 c T (.row (.x l.castSucc p)) ζ) ^ 2 ∂(stdPi ((tfNet c).K T)) ≤
      ∫ ζ, (∑ p, w p * row0 c T (.row (.y l p)) ζ) ^ 2 ∂(stdPi ((tfNet c).K T)) := by
  set D : (Fin ((tfNet c).K T) → ℝ) → ℝ := fun ζ => ∑ ph : Fin c.S × Fin c.H, w ph.1 * us0 T (.o l ph.2 ph.1) ζ
  have e : ∀ ζ, ∑ p, w p * row0 c T (.row (.y l p)) ζ
      = ∑ p, w p * row0 c T (.row (.x l.castSucc p)) ζ + c.res * D ζ := fun ζ => by
    simp only [row0_y T hz, D, Fintype.sum_prod_type, mul_add, sum_add_distrib, mul_sum]
    congr 1
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  simp_rw [e]
  have hX := plx_wsum_row T hc w fun p => .x l.castSucc p
  have hD : Plx D := AdamMlp.Plx.sum _ fun _ _ => (plx_const _).mul (plx_us0 T hc _)
  have h0 : ∫ ζ, (∑ p, w p * row0 c T (.row (.x l.castSucc p)) ζ) * D ζ ∂(stdPi ((tfNet c).K T)) = 0 := by
    refine integral_mul_wsum_eq_zero (f := fun ph : Fin c.S × Fin c.H => us0 T (.o l ph.2 ph.1))
      (fun _ => integrable_mul_plx hX (plx_us0 T hc _)) (fun ph => ?_) (fun ph => w ph.1)
    refine integral_mul_fwd0 T hc (b := .o l ph.2 ph.1) (k := .o l ph.2) (e := .row (.A l ph.2 ph.1)) rfl w _
      fun i b' e' h' => ?_
    obtain ⟨p', rfl⟩ := fwd_o h'
    simp [Tag.rk]
  exact integral_sq_le_add hX hD h0 _

/-- The MLP branch only adds: E[(Σ w y_l)²] ≤ E[(Σ w x_(l+1))²]. -/
lemma gram_xs_ge (l : Fin c.L) (w : Fin c.S → ℝ) :
    ∫ ζ, (∑ p, w p * row0 c T (.row (.y l p)) ζ) ^ 2 ∂(stdPi ((tfNet c).K T)) ≤
      ∫ ζ, (∑ p, w p * row0 c T (.row (.x l.succ p)) ζ) ^ 2 ∂(stdPi ((tfNet c).K T)) := by
  have e : ∀ ζ, ∑ p, w p * row0 c T (.row (.x l.succ p)) ζ
      = ∑ p, w p * row0 c T (.row (.y l p)) ζ + c.res * ∑ p, w p * us0 T (.dn l p) ζ := fun ζ => by
    simp only [row0_xs T hz, mul_add, sum_add_distrib, mul_sum]
    congr 1
    exact sum_congr rfl fun _ _ => by ring
  simp_rw [e]
  have hX := plx_wsum_row T hc w fun p => .y l p
  have hD : Plx fun ζ => ∑ p, w p * us0 T (.dn l p) ζ := AdamMlp.Plx.sum _ fun _ _ => (plx_const _).mul (plx_us0 T hc _)
  have h0 : ∫ ζ, (∑ p, w p * row0 c T (.row (.y l p)) ζ) * ∑ p, w p * us0 T (.dn l p) ζ
      ∂(stdPi ((tfNet c).K T)) = 0 := by
    refine integral_mul_wsum_eq_zero (f := fun p => us0 T (.dn l p))
      (fun _ => integrable_mul_plx hX (plx_us0 T hc _)) (fun p => ?_) w
    refine integral_mul_fwd0 T hc (b := .dn l p) (k := .down l) (e := .lip c.act (.row (.hid l p))) rfl w _
      fun i b' e' h' => ?_
    obtain ⟨p', rfl⟩ := fwd_down h'
    simp [Tag.rk]
  exact integral_sq_le_add hX hD h0 _

/-- **Gram(x_l) ⪰ I**: E[(Σ_p w_p x_lp)²] ≥ Σ_p w_p² at every layer. -/
theorem gram_x (htok : ∀ p q, ∑ a, c.x p a * c.x q a = if p = q then 1 else 0) (l : Fin (c.L + 1))
    (w : Fin c.S → ℝ) : ∑ p, w p ^ 2 ≤ ∫ ζ, (∑ p, w p * row0 c T (.row (.x l p)) ζ) ^ 2 ∂(stdPi ((tfNet c).K T)) := by
  induction l using Fin.induction with
  | zero => exact (gram_x0 T htok w).ge
  | succ l ih => exact (ih.trans (gram_y_ge T hc hz l w)).trans (gram_xs_ge T hc hz l w)

/-- **Gram(y_l) ⪰ I.** -/
theorem gram_y (htok : ∀ p q, ∑ a, c.x p a * c.x q a = if p = q then 1 else 0) (l : Fin c.L) (w : Fin c.S → ℝ) :
    ∑ p, w p ^ 2 ≤ ∫ ζ, (∑ p, w p * row0 c T (.row (.y l p)) ζ) ^ 2 ∂(stdPi ((tfNet c).K T)) :=
  (gram_x T hc hz htok l.castSucc w).trans (gram_y_ge T hc hz l w)


omit hc hz in
lemma sN_pos (hε : 0 < c.εN) (m : ℝ) : 0 < NormNet.sN c.εN m :=
  one_div_pos.2 (Real.sqrt_pos.2 (add_pos_of_nonneg_of_pos (le_max_right _ _) hε))

omit hc hz in
/-- Scaling the positions of a family with Gram ⪰ I by σ gives Gram ⪰ diag(σ²). -/
lemma gram_scaled {X Y : Fin c.S → (Fin ((tfNet c).K T) → ℝ) → ℝ}
    (hgram : ∀ w : Fin c.S → ℝ, ∑ p, w p ^ 2 ≤ ∫ ζ, (∑ p, w p * X p ζ) ^ 2 ∂(stdPi ((tfNet c).K T)))
    {σ : Fin c.S → ℝ} (hY : ∀ p ζ, Y p ζ = σ p * X p ζ) (w : Fin c.S → ℝ) :
    ∑ p, σ p ^ 2 * w p ^ 2 ≤ ∫ ζ, (∑ p, w p * Y p ζ) ^ 2 ∂(stdPi ((tfNet c).K T)) := by
  refine ((hgram fun p => w p * σ p).trans_eq' (sum_congr rfl fun p _ => by ring)).trans_eq
    (integral_congr_ae (Filter.Eventually.of_forall fun ζ => ?_))
  simp only [hY]
  exact congrArg (· ^ 2) (sum_congr rfl fun p _ => by ring)

omit hc hz in
/-- Scaling the positions of a family with Gram ⪰ I by positive factors keeps every nonzero combination of
    positive second moment. -/
lemma pos_of_gram {X : Fin c.S → (Fin ((tfNet c).K T) → ℝ) → ℝ}
    (hgram : ∀ w : Fin c.S → ℝ, ∑ p, w p ^ 2 ≤ ∫ ζ, (∑ p, w p * X p ζ) ^ 2 ∂(stdPi ((tfNet c).K T)))
    {σ : Fin c.S → ℝ} (hσ : ∀ p, 0 < σ p) {w : Fin c.S → ℝ} (i : Fin c.S) (hw : w i ≠ 0) :
    0 < ∫ ζ, (∑ p, w p * (σ p * X p ζ)) ^ 2 ∂(stdPi ((tfNet c).K T)) := by
  refine lt_of_lt_of_le ?_ (gram_scaled T hgram (fun _ _ => rfl) w)
  refine lt_of_lt_of_le ?_ (single_le_sum (fun p _ => by positivity) (mem_univ i))
  have := hσ i
  positivity

/-- **The pivots of the W_V uses are nonzero** (their inputs a_l are L²-independent). -/
theorem pivot_v (htok : ∀ p q, ∑ a, c.x p a * c.x q a = if p = q then 1 else 0) (l : Fin c.L) (h : Fin c.H)
    (r : Fin c.S) : GenX.pg ((tfNet c).thStar T ((tfNet c).Ostar T)) 0 ((tfNet c).slot (.v l h r) 0)
      ((tfNet c).slot (.v l h r) 0) ≠ 0 := by
  have hreg := tfNet_reg hc
  refine Net.pivot_use0_ne hreg (Net.outerPL_star T hreg) tfNet_wf (k := .v l h) (F := fun r => .v l h r)
    (G := fun r => .row (.a l r)) (fun _ => rfl) (fun b e hb => fwd_v hb) (fun i w hw => ?_) r
  have := pos_of_gram T (fun w => gram_x T hc hz htok l.castSucc w) (fun p => sN_pos hc.εN
    (ms0 c T (.msx l.castSucc p))) i (w := w) (by simp [hw])
  simpa only [← row0_a] using this

/-- **The pivots of the W_up uses are nonzero** (their inputs b_l are L²-independent). -/
theorem pivot_up (htok : ∀ p q, ∑ a, c.x p a * c.x q a = if p = q then 1 else 0) (l : Fin c.L) (r : Fin c.S) :
    GenX.pg ((tfNet c).thStar T ((tfNet c).Ostar T)) 0 ((tfNet c).slot (.hid l r) 0)
      ((tfNet c).slot (.hid l r) 0) ≠ 0 := by
  have hreg := tfNet_reg hc
  refine Net.pivot_use0_ne hreg (Net.outerPL_star T hreg) tfNet_wf (k := .up l) (F := fun r => .hid l r)
    (G := fun r => .row (.b l r)) (fun _ => rfl) (fun b e hb => fwd_up hb) (fun i w hw => ?_) r
  have := pos_of_gram T (fun w => gram_y T hc hz htok l w) (fun p => sN_pos hc.εN (ms0 c T (.msy l p))) i (w := w)
    (by simp [hw])
  simpa only [← row0_b] using this

end Gram

end TensorEngine.Programs.Transformer
