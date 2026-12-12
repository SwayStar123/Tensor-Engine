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

local notation "φ" => FNet.fw (tfF c)

/-- The step-0 limit G-var of instruction b. -/
abbrev us0 (b : (tfF c).GTag) (ξ : Fin ((tfF c).net.K T) → ℝ) : ℝ :=
  (tfF c).net.uStar T ((tfF c).net.Ostar T) ξ ((tfF c).net.slot b 0)

/-- Unfold the forward row of a tag. -/
local macro "row_tac" : tactic => `(tactic| (
  rw [row0, Net.reR_row_row _ _ _ tfF_netWf (FNet.ins_fw_row rfl)]
  simp only [FE.toRE, fsmul, fgnorm, fnrm]))

/-! ### The forward rows at step 0 -/

section Rows

variable (hz : ∀ g, c.lr g = 0)
include hz

lemma row0_use {b : (tfF c).GTag} {k : Mat c.L c.H} {e : RE (tfF c).GTag (Vec c.L c.d c.O)}
    (h : (tfF c).net.ins b = .fwd k e ∨ (tfF c).net.ins b = .bwd k e) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row b) ξ = us0 T b ξ :=
  Net.reR_row_use (zeroLr hz) h

omit hz in
lemma row0_x0 (p : Fin c.S) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (φ (.x 0 p))) ξ = ∑ a, c.x p a * xiV c T (.emb a) ξ := by
  row_tac
  simp only [Net.reR_sum, Net.reR_lip, Net.reR_vpar]
  exact sum_congr rfl fun a _ => by rw [vpar0_free T (v := .emb a) rfl]

lemma row0_xs (l : Fin c.L) (p : Fin c.S) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (φ (.x l.succ p))) ξ = row0 c T (.row (φ (.y l p))) ξ + c.res * us0 T (φ (.dn l p)) ξ := by
  rw [row0, Net.reR_row_row _ _ _ tfF_netWf (FNet.ins_fw_row rfl), toRE_sum_vec2]
  simp only [FE.toRE, fsmul, Net.reR_sum, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, Net.reR_lip]
  rw [← row0, ← row0, row0_use T hz (b := φ (.dn l p)) (Or.inl (FNet.ins_fw_fwd rfl))]

lemma row0_y (l : Fin c.L) (p : Fin c.S) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (φ (.y l p))) ξ = row0 c T (.row (φ (.x l.castSucc p))) ξ +
      c.res * ∑ h, us0 T (φ (.o l h p)) ξ := by
  rw [row0, Net.reR_row_row _ _ _ tfF_netWf (FNet.ins_fw_row rfl), toRE_sum_vec2]
  simp only [FE.toRE, fsmul, Net.reR_sum, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, Net.reR_lip]
  rw [← row0]
  congr 2
  exact sum_congr rfl fun h _ => row0_use T hz (b := φ (.o l h p)) (Or.inl (FNet.ins_fw_fwd rfl)) ξ

omit hz in
lemma row0_a (l : Fin c.L) (p : Fin c.S) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (φ (.a l p))) ξ =
      NormNet.sN c.εN (ms0 c T (φ (.msx l.castSucc p))) * row0 c T (.row (φ (.x l.castSucc p))) ξ := by
  row_tac
  rw [Net.reR_vmul, Net.reR_scl, vpar0_gain T (v := .gA l) rfl, one_mul]
  simp only [Function.comp_apply, Net.momR_zStar (FNet.ins_fw_mom (F := tfF c) (a := .msx l.castSucc p) rfl)]

omit hz in
lemma row0_b (l : Fin c.L) (p : Fin c.S) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (φ (.b l p))) ξ = NormNet.sN c.εN (ms0 c T (φ (.msy l p))) * row0 c T (.row (φ (.y l p))) ξ := by
  row_tac
  rw [Net.reR_vmul, Net.reR_scl, vpar0_gain T (v := .gM l) rfl, one_mul]
  simp only [Function.comp_apply, Net.momR_zStar (FNet.ins_fw_mom (F := tfF c) (a := .msy l p) rfl)]

lemma row0_A (l : Fin c.L) (h : Fin c.H) (p : Fin c.S) (ξ : Fin ((tfF c).net.K T) → ℝ) :
    row0 c T (.row (φ (.A l h p))) ξ =
      ∑ r, causalSoftmaxRow p (fun j => ms0 c T (φ (.s l h p j))) r * us0 T (φ (.v l h r)) ξ := by
  row_tac
  rw [Net.reR_sum]
  refine sum_congr rfl fun r _ => ?_
  rw [Net.reR_scl, ← row0, row0_use T hz (b := φ (.v l h r)) (Or.inl (FNet.ins_fw_fwd rfl))]
  simp only [Function.comp_apply, Net.momR_zStar (FNet.ins_fw_mom (F := tfF c) (a := .s l h p _) rfl)]

end Rows


/-! ### The uses of one matrix -/

section Uses

variable {a : FTag c.L c.H c.S c.O} {e : FE (FTag c.L c.H c.S c.O) (Vec c.L c.d c.O)}

set_option hygiene false in
/-- The forward uses of a matrix are the tags of its forward instructions. -/
local macro "fwd_tac" : tactic => `(tactic| (
  cases a
  case x l₁ p₁ => cases l₁ using Fin.cases <;> simp [tfF_ins_eq, tfFins] at h
  all_goals simp [tfF_ins_eq, tfFins] at h <;> first | (obtain ⟨⟨rfl, rfl⟩, -⟩ := h; exact ⟨_, rfl⟩) |
    (obtain ⟨rfl, -⟩ := h; exact ⟨_, rfl⟩)))

lemma fwd_down {l : Fin c.L} (h : (tfF c).ins a = .fwd (.down l) e) : ∃ p, a = .dn l p := by fwd_tac

lemma fwd_o {l : Fin c.L} {h' : Fin c.H} (h : (tfF c).ins a = .fwd (.o l h') e) : ∃ p, a = .o l h' p := by fwd_tac

lemma fwd_v {l : Fin c.L} {h' : Fin c.H} (h : (tfF c).ins a = .fwd (.v l h') e) : ∃ p, a = .v l h' p := by fwd_tac

lemma fwd_up {l : Fin c.L} (h : (tfF c).ins a = .fwd (.up l) e) : ∃ p, a = .hid l p := by fwd_tac

/-- A forward use of the generated network is a forward tag's. -/
lemma fwd_fw {b : (tfF c).GTag} {k : Mat c.L c.H} {e : RE (tfF c).GTag (Vec c.L c.d c.O)}
    (h : (tfF c).net.ins b = .fwd k e) : ∃ a e₀, b = φ a ∧ (tfF c).ins a = .fwd k e₀ :=
  let ⟨a, e₀, h1, h2, _⟩ := FNet.ins_fwd_eq h
  ⟨a, e₀, h1, h2⟩

end Uses


/-! ### The forward Gram matrices -/

section Gram

variable (hc : Reg c)
include hc

lemma plx_row0 {e : GRE c} (hre : e.Reg (tfF c).net.Bdd) : Plx (row0 c T e) :=
  (tfF c).net.genPL_reR (tfF_netReg hc) 0 hre _ _ _ (Net.plx_uStar (tfF_netReg hc) T
    (Net.outerPL_star T (tfF_netReg hc))) (Net.plx_zStar (tfF_netReg hc) T (Net.outerPL_star T (tfF_netReg hc)))

lemma plx_us0 (b : (tfF c).GTag) : Plx (us0 T b) :=
  Net.plx_uStar (tfF_netReg hc) T (Net.outerPL_star T (tfF_netReg hc)) _

lemma plx_wsum_row {ι : Type*} [Fintype ι] (w : ι → ℝ) (f : ι → FTag c.L c.H c.S c.O) :
    Plx fun ξ => ∑ i, w i * row0 c T (.row (φ (f i))) ξ :=
  AdamMlp.Plx.sum _ fun i _ => (plx_const _).mul (plx_row0 T hc (e := .row (φ (f i))) trivial)

omit hc in
/-- A step-0 row reading ranks below a does not move with the coordinate of a's step-0 slot. -/
lemma row0_update {a : (tfF c).GTag} {e : GRE c} (he : e.Reads fun b => (tfF c).net.N.rk b < (tfF c).net.N.rk a)
    (ζ : Fin ((tfF c).net.K T) → ℝ) (x : ℝ) :
    row0 c T e (Function.update ζ ⟨(tfF c).net.slot a 0, Net.slot_lt_K (Nat.zero_le T) a⟩ x) = row0 c T e ζ :=
  Net.reR0_prefix tfF_netWf he fun _ hj => Function.update_of_ne (Fin.ne_of_val_ne hj.ne) _ _

/-- **A first-in-time forward use is uncorrelated with every function of the rows below it** (rank < r ≤ the
    rank of every forward use of its matrix). -/
lemma integral_mul_fwd0 {b : (tfF c).GTag} {k : Mat c.L c.H} {e : RE (tfF c).GTag (Vec c.L c.d c.O)}
    (hb : (tfF c).net.ins b = .fwd k e) {ι : Type*} [Fintype ι] (w : ι → ℝ) (f : ι → FTag c.L c.H c.S c.O)
    (hf : ∀ i a e', (tfF c).ins a = .fwd k e' → (f i).rk < a.rk) :
    ∫ ζ, (∑ i, w i * row0 c T (.row (φ (f i))) ζ) * us0 T b ζ ∂(stdPi ((tfF c).net.K T)) = 0 := by
  have hreg := tfF_netReg hc
  obtain ⟨L, p, hpl⟩ := (plx_wsum_row T hc w f).pl
  refine Net.integral_mul_use0 hreg (Net.outerPL_star T hreg) hb (fun b' e' h' => FNet.idx_fwd_lt_bwd hb h') hpl
    fun b' e' h' ζ x => sum_congr rfl fun i _ => ?_
  obtain ⟨a, e₀, rfl, h2⟩ := fwd_fw h'
  rw [row0_update T (a := φ a) (e := .row (φ (f i))) (hf i a e₀ h2)]

omit hc in
/-- The token Gram: E[(Σ_p w_p x_0p)²] = Σ_p w_p² (orthonormal tokens). -/
lemma gram_x0 (htok : ∀ p q, ∑ a, c.x p a * c.x q a = if p = q then 1 else 0) (w : Fin c.S → ℝ) :
    ∫ ζ, (∑ p, w p * row0 c T (.row (φ (.x 0 p))) ζ) ^ 2 ∂(stdPi ((tfF c).net.K T)) = ∑ p, w p ^ 2 := by
  have hinj : Function.Injective fun a : Fin c.d => (⟨(tfF c).net.vslot (.emb a), Net.vslot_lt_K T _⟩ :
      Fin ((tfF c).net.K T)) := fun a a' h => by
    have := (Fintype.equivFin _).injective (Fin.ext (Fin.mk.inj_iff.1 h))
    exact Vec.emb.inj this
  have e : ∀ ζ, ∑ p, w p * row0 c T (.row (φ (.x 0 p))) ζ
      = ∑ a, (∑ p, w p * c.x p a) * ζ ⟨(tfF c).net.vslot (.emb a), Net.vslot_lt_K T _⟩ := fun ζ => by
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
    ∫ ζ, (∑ p, w p * row0 c T (.row (φ (.x l.castSucc p))) ζ) ^ 2 ∂(stdPi ((tfF c).net.K T)) ≤
      ∫ ζ, (∑ p, w p * row0 c T (.row (φ (.y l p))) ζ) ^ 2 ∂(stdPi ((tfF c).net.K T)) := by
  set D : (Fin ((tfF c).net.K T) → ℝ) → ℝ := fun ζ => ∑ ph : Fin c.S × Fin c.H, w ph.1 * us0 T (φ (.o l ph.2 ph.1)) ζ
  have e : ∀ ζ, ∑ p, w p * row0 c T (.row (φ (.y l p))) ζ
      = ∑ p, w p * row0 c T (.row (φ (.x l.castSucc p))) ζ + c.res * D ζ := fun ζ => by
    simp only [row0_y T hz, D, Fintype.sum_prod_type, mul_add, sum_add_distrib, mul_sum]
    congr 1
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  simp_rw [e]
  have hX := plx_wsum_row T hc w fun p => .x l.castSucc p
  have hD : Plx D := AdamMlp.Plx.sum _ fun _ _ => (plx_const _).mul (plx_us0 T hc _)
  have h0 : ∫ ζ, (∑ p, w p * row0 c T (.row (φ (.x l.castSucc p))) ζ) * D ζ ∂(stdPi ((tfF c).net.K T)) = 0 := by
    refine integral_mul_wsum_eq_zero (f := fun ph : Fin c.S × Fin c.H => us0 T (φ (.o l ph.2 ph.1)))
      (fun _ => integrable_mul_plx hX (plx_us0 T hc _)) (fun ph => ?_) (fun ph => w ph.1)
    refine integral_mul_fwd0 T hc (b := φ (.o l ph.2 ph.1)) (k := .o l ph.2) (e := _) (FNet.ins_fw_fwd rfl) w _
      fun i a e' h' => ?_
    obtain ⟨p', rfl⟩ := fwd_o h'
    simp [FTag.rk, FTag.toTag, Tag.rk]
  exact integral_sq_le_add hX hD h0 _

/-- The MLP branch only adds: E[(Σ w y_l)²] ≤ E[(Σ w x_(l+1))²]. -/
lemma gram_xs_ge (l : Fin c.L) (w : Fin c.S → ℝ) :
    ∫ ζ, (∑ p, w p * row0 c T (.row (φ (.y l p))) ζ) ^ 2 ∂(stdPi ((tfF c).net.K T)) ≤
      ∫ ζ, (∑ p, w p * row0 c T (.row (φ (.x l.succ p))) ζ) ^ 2 ∂(stdPi ((tfF c).net.K T)) := by
  have e : ∀ ζ, ∑ p, w p * row0 c T (.row (φ (.x l.succ p))) ζ
      = ∑ p, w p * row0 c T (.row (φ (.y l p))) ζ + c.res * ∑ p, w p * us0 T (φ (.dn l p)) ζ := fun ζ => by
    simp only [row0_xs T hz, mul_add, sum_add_distrib, mul_sum]
    congr 1
    exact sum_congr rfl fun _ _ => by ring
  simp_rw [e]
  have hX := plx_wsum_row T hc w fun p => .y l p
  have hD : Plx fun ζ => ∑ p, w p * us0 T (φ (.dn l p)) ζ :=
    AdamMlp.Plx.sum _ fun _ _ => (plx_const _).mul (plx_us0 T hc _)
  have h0 : ∫ ζ, (∑ p, w p * row0 c T (.row (φ (.y l p))) ζ) * ∑ p, w p * us0 T (φ (.dn l p)) ζ
      ∂(stdPi ((tfF c).net.K T)) = 0 := by
    refine integral_mul_wsum_eq_zero (f := fun p => us0 T (φ (.dn l p)))
      (fun _ => integrable_mul_plx hX (plx_us0 T hc _)) (fun p => ?_) w
    refine integral_mul_fwd0 T hc (b := φ (.dn l p)) (k := .down l) (e := _) (FNet.ins_fw_fwd rfl) w _
      fun i a e' h' => ?_
    obtain ⟨p', rfl⟩ := fwd_down h'
    simp [FTag.rk, FTag.toTag, Tag.rk]
  exact integral_sq_le_add hX hD h0 _

/-- **Gram(x_l) ⪰ I**: E[(Σ_p w_p x_lp)²] ≥ Σ_p w_p² at every layer. -/
theorem gram_x (htok : ∀ p q, ∑ a, c.x p a * c.x q a = if p = q then 1 else 0) (l : Fin (c.L + 1))
    (w : Fin c.S → ℝ) :
    ∑ p, w p ^ 2 ≤ ∫ ζ, (∑ p, w p * row0 c T (.row (φ (.x l p))) ζ) ^ 2 ∂(stdPi ((tfF c).net.K T)) := by
  induction l using Fin.induction with
  | zero => exact (gram_x0 T htok w).ge
  | succ l ih => exact (ih.trans (gram_y_ge T hc hz l w)).trans (gram_xs_ge T hc hz l w)

/-- **Gram(y_l) ⪰ I.** -/
theorem gram_y (htok : ∀ p q, ∑ a, c.x p a * c.x q a = if p = q then 1 else 0) (l : Fin c.L) (w : Fin c.S → ℝ) :
    ∑ p, w p ^ 2 ≤ ∫ ζ, (∑ p, w p * row0 c T (.row (φ (.y l p))) ζ) ^ 2 ∂(stdPi ((tfF c).net.K T)) :=
  (gram_x T hc hz htok l.castSucc w).trans (gram_y_ge T hc hz l w)


omit hc hz in
lemma sN_pos (hε : 0 < c.εN) (m : ℝ) : 0 < NormNet.sN c.εN m :=
  one_div_pos.2 (Real.sqrt_pos.2 (add_pos_of_nonneg_of_pos (le_max_right _ _) hε))

omit hc hz in
/-- Scaling the positions of a family with Gram ⪰ I by σ gives Gram ⪰ diag(σ²). -/
lemma gram_scaled {X Y : Fin c.S → (Fin ((tfF c).net.K T) → ℝ) → ℝ}
    (hgram : ∀ w : Fin c.S → ℝ, ∑ p, w p ^ 2 ≤ ∫ ζ, (∑ p, w p * X p ζ) ^ 2 ∂(stdPi ((tfF c).net.K T)))
    {σ : Fin c.S → ℝ} (hY : ∀ p ζ, Y p ζ = σ p * X p ζ) (w : Fin c.S → ℝ) :
    ∑ p, σ p ^ 2 * w p ^ 2 ≤ ∫ ζ, (∑ p, w p * Y p ζ) ^ 2 ∂(stdPi ((tfF c).net.K T)) := by
  refine ((hgram fun p => w p * σ p).trans_eq' (sum_congr rfl fun p _ => by ring)).trans_eq
    (integral_congr_ae (Filter.Eventually.of_forall fun ζ => ?_))
  simp only [hY]
  exact congrArg (· ^ 2) (sum_congr rfl fun p _ => by ring)

omit hc hz in
/-- Scaling the positions of a family with Gram ⪰ I by positive factors keeps every nonzero combination of
    positive second moment. -/
lemma pos_of_gram {X : Fin c.S → (Fin ((tfF c).net.K T) → ℝ) → ℝ}
    (hgram : ∀ w : Fin c.S → ℝ, ∑ p, w p ^ 2 ≤ ∫ ζ, (∑ p, w p * X p ζ) ^ 2 ∂(stdPi ((tfF c).net.K T)))
    {σ : Fin c.S → ℝ} (hσ : ∀ p, 0 < σ p) {w : Fin c.S → ℝ} (i : Fin c.S) (hw : w i ≠ 0) :
    0 < ∫ ζ, (∑ p, w p * (σ p * X p ζ)) ^ 2 ∂(stdPi ((tfF c).net.K T)) := by
  refine lt_of_lt_of_le ?_ (gram_scaled T hgram (fun _ _ => rfl) w)
  refine lt_of_lt_of_le ?_ (single_le_sum (fun p _ => by positivity) (mem_univ i))
  have := hσ i
  positivity

/-- **The pivots of the W_V uses are nonzero** (their inputs a_l are L²-independent). -/
theorem pivot_v (htok : ∀ p q, ∑ a, c.x p a * c.x q a = if p = q then 1 else 0) (l : Fin c.L) (h : Fin c.H)
    (r : Fin c.S) : GenX.pg ((tfF c).net.thStar T ((tfF c).net.Ostar T)) 0 ((tfF c).net.slot (φ (.v l h r)) 0)
      ((tfF c).net.slot (φ (.v l h r)) 0) ≠ 0 := by
  have hreg := tfF_netReg hc
  refine Net.pivot_use0_ne hreg (Net.outerPL_star T hreg) tfF_netWf (k := .v l h) (F := fun r => φ (.v l h r))
    (G := fun r => .row (φ (.a l r)))
    (fun r => FNet.ins_fw_fwd (F := tfF c) (a := .v l h r) (e := .row (.a l r)) rfl) (fun b e hb => ?_) (fun i w hw => ?_) r
  · obtain ⟨a, e₀, rfl, h⟩ := fwd_fw hb
    obtain ⟨p, rfl⟩ := fwd_v h
    exact ⟨p, rfl⟩
  · have := pos_of_gram T (fun w => gram_x T hc hz htok l.castSucc w) (fun p => sN_pos hc.εN
      (ms0 c T (φ (.msx l.castSucc p)))) i (w := w) (by simp [hw])
    simpa only [← row0_a T] using this

/-- **The pivots of the W_up uses are nonzero** (their inputs b_l are L²-independent). -/
theorem pivot_up (htok : ∀ p q, ∑ a, c.x p a * c.x q a = if p = q then 1 else 0) (l : Fin c.L) (r : Fin c.S) :
    GenX.pg ((tfF c).net.thStar T ((tfF c).net.Ostar T)) 0 ((tfF c).net.slot (φ (.hid l r)) 0)
      ((tfF c).net.slot (φ (.hid l r)) 0) ≠ 0 := by
  have hreg := tfF_netReg hc
  refine Net.pivot_use0_ne hreg (Net.outerPL_star T hreg) tfF_netWf (k := .up l) (F := fun r => φ (.hid l r))
    (G := fun r => .row (φ (.b l r)))
    (fun r => FNet.ins_fw_fwd (F := tfF c) (a := .hid l r) (e := .row (.b l r)) rfl) (fun b e hb => ?_) (fun i w hw => ?_) r
  · obtain ⟨a, e₀, rfl, h⟩ := fwd_fw hb
    obtain ⟨p, rfl⟩ := fwd_up h
    exact ⟨p, rfl⟩
  · have := pos_of_gram T (fun w => gram_y T hc hz htok l w) (fun p => sN_pos hc.εN (ms0 c T (φ (.msy l p)))) i
      (w := w) (by simp [hw])
    simpa only [← row0_b T] using this

end Gram

end TensorEngine.Programs.Transformer
