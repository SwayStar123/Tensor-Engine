/- The batch MLP of `AdamBatch` as an `AdamNet.Net` with the SAME slot layout (tags h2_b, o_b, d1_b = 3b, 3b + 1,
   3b + 2, h1 and δh2 are inlined as row expressions), and its vector parameters as the batch rows `hh` / `vv`. -/
import TensorEngine.Proofs.AdamBatch.Consistent
import TensorEngine.Proofs.AdamNet.IdealProg
import TensorEngine.Proofs.AdamNet.MatVal
import TensorEngine.Proofs.AdamNet.Unique

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch.AsNet

open AdamNet GenX

variable {d : ℕ} (c : Cfg d)

/-- Labels: slot 3b is h2_b (W forward), 3b + 1 the output moment, 3b + 2 d1_b (W transposed). -/
abbrev Tg : Type := Fin (3 * c.B)

/-- Vector parameters: column j of U, or the readout v, named so that `vslot` is j, resp. d. -/
abbrev Vc (d : ℕ) : Type := Fin (d + 1)

def colV (j : Fin d) : Vc d := (Fintype.equivFin (Vc d)).symm ⟨j, by
  have := j.isLt
  simp [Vc] <;> omega⟩
def rdV : Vc d := (Fintype.equivFin (Vc d)).symm ⟨d, by simp [Vc]⟩

def bT (a : Tg c) : Fin c.B := ⟨a / 3, by omega⟩
def h2T (b : Fin c.B) : Tg c := ⟨3 * b, by omega⟩
def oT (b : Fin c.B) : Tg c := ⟨3 * b + 1, by omega⟩
def d1T (b : Fin c.B) : Tg c := ⟨3 * b + 2, by omega⟩

/-- h1_b = Σ_j x_bj U_j. -/
def H1 (b : Fin c.B) : RE (Tg c) (Vc d) := .sum fun j => RE.smul (c.xs b j) (.vpar (colV j))

/-- δh2_b = act'(h2_b) ℓ'_b(f_b) v. -/
def DD (e : NonSmooth.PExpr 1) (b : Fin c.B) : RE (Tg c) (Vc d) :=
  .bmul e (.row (h2T c b)) (.scl (fun u : Fin 1 → ℝ => c.dl b (u 0)) (fun _ => oT c b) (.vpar rdV))

def ins (e : NonSmooth.PExpr 1) (a : Tg c) : Ins (Tg c) Unit (Vc d) :=
  if a.val % 3 = 0 then .fwd () (.lip c.act (H1 c (bT c a)))
  else if a.val % 3 = 1 then .mom (.vpar rdV) (.lip c.act (.row (h2T c (bT c a))))
  else .bwd () (DD c e (bT c a))

def vgrad (e : NonSmooth.PExpr 1) (v : Vc d) : Outer (Tg c) (Vc d) :=
  if h : Fintype.equivFin (Vc d) v < d then
    ⟨c.B, fun b => .bmul e (H1 c b) (.row (d1T c b)), fun b => .cst (c.xs b ⟨_, h⟩ / c.B)⟩
  else ⟨c.B, fun b => .scl (fun u : Fin 1 → ℝ => c.dl b (u 0)) (fun _ => oT c b) (.lip c.act (.row (h2T c b))),
    fun _ => .cst (1 / (c.B : ℝ))⟩

/-- The batch MLP (activation derivative the kernel `e`) as an AdamNet network. -/
def net (e : NonSmooth.PExpr 1) : AdamNet.Net (Tg c) Unit (Vc d) where
  N := ⟨Fin.val, Fin.val, Fin.val_injective, fun a => by simp, fun _ _ h => h⟩
  ins := ins c e
  mgrad := fun _ => ⟨c.B, DD c e, fun b => RE.smul (1 / (c.B : ℝ)) (.lip c.act (H1 c b))⟩
  vgrad := vgrad c e
  vinit := fun _ => none
  β₁ := c.β₁
  β₂ := c.β₂
  mlr := fun _ => c.η
  meps := fun _ => c.ε
  vlr := fun _ => c.η
  veps := fun _ => c.ε

lemma B_ne (c : Cfg d) : (c.B : ℝ) ≠ 0 := Nat.cast_ne_zero.2 c.Bpos.ne'

variable {c} {e : NonSmooth.PExpr 1}

lemma tg_cases (a : Tg c) : (∃ b, a = h2T c b) ∨ (∃ b, a = oT c b) ∨ (∃ b, a = d1T c b) := by
  have h : a.val % 3 = 0 ∨ a.val % 3 = 1 ∨ a.val % 3 = 2 := by omega
  rcases h with h | h | h
  · exact .inl ⟨bT c a, Fin.ext (by
      simp [h2T, bT]
      omega)⟩
  · exact .inr (.inl ⟨bT c a, Fin.ext (by
      simp [oT, bT]
      omega)⟩)
  · exact .inr (.inr ⟨bT c a, Fin.ext (by
      simp [d1T, bT]
      omega)⟩)

lemma bT_h2 (b : Fin c.B) : bT c (h2T c b) = b := Fin.ext (by simp [bT, h2T])
lemma bT_o (b : Fin c.B) : bT c (oT c b) = b := Fin.ext (by
  simp [bT, oT]
  omega)
lemma bT_d1 (b : Fin c.B) : bT c (d1T c b) = b := Fin.ext (by
  simp [bT, d1T]
  omega)

lemma ins_h2 (b : Fin c.B) : (net c e).ins (h2T c b) = .fwd () (.lip c.act (H1 c b)) := by
  have h : (h2T c b).val % 3 = 0 := by simp [h2T]
  simp [net, ins, h, bT_h2]

lemma ins_o (b : Fin c.B) :
    (net c e).ins (oT c b) = .mom (.vpar rdV) (.lip c.act (.row (h2T c b))) := by
  have h : (oT c b).val % 3 = 1 := by simp [oT]
  simp [net, ins, h, bT_o]

lemma ins_d1 (b : Fin c.B) : (net c e).ins (d1T c b) = .bwd () (DD c e b) := by
  have h : (d1T c b).val % 3 = 2 := by simp [d1T]
  simp [net, ins, h, bT_d1]

theorem net_wf : (net c e).WF := by
  intro a
  have h : a.val % 3 = 0 ∨ a.val % 3 = 1 ∨ a.val % 3 = 2 := by omega
  rcases h with h | h | h
  · simp [net, ins, h, Ins.Reads, RE.Reads, H1, RE.smul]
  · simp [net, ins, h, Ins.Reads, RE.Reads, h2T, bT]
    omega
  · simp [net, ins, h, Ins.Reads, RE.Reads, DD, h2T, oT, bT]
    omega

/-! ### Slots and rows -/

/-- The events of a net row, by AdamBatch's event index (slot minus the d + 1 vector inits). -/
def zs (d : ℕ) (z : ℕ → ℝ) : ℕ → ℝ := fun e => z (d + 1 + e)

/-- A net row's events from AdamBatch's (0 on the vector inits). -/
def liftZ (d : ℕ) (z : ℕ → ℝ) : ℕ → ℝ := fun i => if d + 1 ≤ i then z (i - (d + 1)) else 0

lemma zs_liftZ (z : ℕ → ℝ) : zs d (liftZ d z) = z := funext fun x => by simp [zs, liftZ]

lemma lab_lt {j : ℕ} (h : j < d + 1) : (net c e).lab j = none := by
  simp [AdamNet.Net.lab, not_le.2 h]

lemma slot_h2 (b : Fin c.B) (t : ℕ) : (net c e).slot (h2T c b) t = fI c.B d t b := by
  simp only [AdamNet.Net.slot, net, h2T, fI, Fintype.card_fin]
  ring

lemma slot_o (b : Fin c.B) (t : ℕ) : (net c e).slot (oT c b) t = oI c.B d t b := by
  simp only [AdamNet.Net.slot, net, oT, oI, Fintype.card_fin]
  ring

lemma slot_d1 (b : Fin c.B) (t : ℕ) : (net c e).slot (d1T c b) t = bI c.B d t b := by
  simp only [AdamNet.Net.slot, net, d1T, bI, Fintype.card_fin]
  ring

lemma vslot_col (j : Fin d) : (net c e).vslot (colV j) = j := by simp [AdamNet.Net.vslot, colV]
lemma vslot_rd : (net c e).vslot (rdV (d := d)) = d := by simp [AdamNet.Net.vslot, rdV]

variable (u z : ℕ → ℝ) (t : ℕ)

lemma fbR_h2 (b : Fin c.B) : (net c e).fbR u z t (h2T c b) = h2 c u (zs d z) t b := by
  simp only [AdamNet.Net.fbR, ins_h2, slot_h2]
  rfl

lemma fbR_d1 (b : Fin c.B) : (net c e).fbR u z t (d1T c b) = d1 c u (zs d z) t b := by
  simp only [AdamNet.Net.fbR, ins_d1, slot_d1]
  rfl

lemma momR_o (b : Fin c.B) : (net c e).momR z t (oT c b) = zs d z (eO c.B t b) := by
  simp only [AdamNet.Net.momR, ins_o, slot_o]
  rfl

lemma reR_h1 : (net c e).reR u z t (H1 c b) = h1of c (fun j => (net c e).vparR u z (colV j) t) b := by
  simp [AdamNet.Net.reR, AdamNet.Net.ev, RE.eval, H1, RE.smul, h1of]

lemma reR_row_h2 (b : Fin c.B) : (net c e).reR u z t (.row (h2T c b)) = h2 c u (zs d z) t b := by
  simp only [AdamNet.Net.reR, AdamNet.Net.ev, RE.eval, AdamNet.Net.rowVal_of_fwd (ins_h2 b)]
  exact fbR_h2 u z t b

lemma reR_row_d1 (b : Fin c.B) : (net c e).reR u z t (.row (d1T c b)) = d1 c u (zs d z) t b := by
  simp only [AdamNet.Net.reR, AdamNet.Net.ev, RE.eval, AdamNet.Net.rowVal_of_bwd (ins_d1 b)]
  exact fbR_d1 u z t b

lemma reR_DD (he : ∀ x, e.eval ![x] = c.dact x) (b : Fin c.B) :
    (net c e).reR u z t (DD c e b) =
      c.dact (h2 c u (zs d z) t b) * (c.dl b (zs d z (eO c.B t b)) * (net c e).vparR u z rdV t) := by
  simp only [AdamNet.Net.reR, AdamNet.Net.ev, RE.eval, DD, AdamNet.Net.rowVal_of_fwd (ins_h2 b), he]
  rw [fbR_h2, momR_o]

lemma reR_bmul (p : NonSmooth.PExpr 1) (a a' : RE (Tg c) (Vc d)) :
    (net c e).reR u z t (.bmul p a a') = p.eval ![(net c e).reR u z t a] * (net c e).reR u z t a' := rfl

lemma reR_cst (r : ℝ) : (net c e).reR u z t (.cst r) = r := rfl

lemma vgrad_col (j : Fin d) : (net c e).vgrad (colV j) =
    ⟨c.B, fun b => .bmul e (H1 c b) (.row (d1T c b)), fun b => .cst (c.xs b j / c.B)⟩ := by
  simp [net, vgrad, colV]

lemma vgrad_rd : (net c e).vgrad (rdV (d := d)) =
    ⟨c.B, fun b => .scl (fun u : Fin 1 → ℝ => c.dl b (u 0)) (fun _ => oT c b) (.lip c.act (.row (h2T c b))),
      fun _ => .cst (1 / (c.B : ℝ))⟩ := by
  simp [net, vgrad, rdV]

lemma vOuterR_col (he : ∀ x, e.eval ![x] = c.dact x) (j : Fin d) :
    (net c e).vOuterR u z (colV j) t = (∑ b ∈ range c.B, d1 c u (zs d z) t b *
      c.dact (h1of c (fun j' => (net c e).vparR u z (colV j') t) b) * c.xs b j) / c.B := by
  rw [AdamNet.Net.vOuterR, vgrad_col, Finset.sum_div]
  simp only [reR_bmul, reR_cst, reR_h1, reR_row_d1, he]
  rw [← Fin.sum_univ_eq_sum_range (fun b => d1 c u (zs d z) t b *
      c.dact (h1of c (fun j' => (net c e).vparR u z (colV j') t) b) * c.xs b j / c.B) c.B]
  exact Finset.sum_congr rfl fun b _ => by ring

lemma reR_scl {k : ℕ} (σ : (Fin k → ℝ) → ℝ) (ms : Fin k → Tg c) (a : RE (Tg c) (Vc d)) :
    (net c e).reR u z t (.scl σ ms a) = σ (fun j => (net c e).momR z t (ms j)) * (net c e).reR u z t a := rfl

lemma reR_lip (g : ℝ → ℝ) (a : RE (Tg c) (Vc d)) :
    (net c e).reR u z t (.lip g a) = g ((net c e).reR u z t a) := rfl

lemma reR_vpar (v : Vc d) : (net c e).reR u z t (.vpar v) = (net c e).vparR u z v t := rfl

lemma vOuterR_rd : (net c e).vOuterR u z rdV t = (∑ b ∈ range c.B,
    c.dl b (zs d z (eO c.B t b)) * c.act (h2 c u (zs d z) t b)) / c.B := by
  rw [AdamNet.Net.vOuterR, vgrad_rd, Finset.sum_div]
  simp only [reR_scl, reR_lip, reR_cst, reR_row_h2, momR_o]
  rw [← Fin.sum_univ_eq_sum_range (fun b => c.dl b (zs d z (eO c.B t b)) * c.act (h2 c u (zs d z) t b) / c.B) c.B]
  exact Finset.sum_congr rfl fun b _ => by ring

lemma adS_acfg {m : ℕ} (g : Fin m → ℝ) : AdamMlp.adS ((net c e).acfg c.ε) g = adS c g := rfl

lemma initR_vec (v : Vc d) : (net c e).initR u v = u ((net c e).vslot v) := rfl

lemma vparR_rd : (net c e).vparR u z rdV t = vv c u (zs d z) t := by
  rw [AdamNet.Net.vparR_eq, initR_vec, vslot_rd]
  unfold vv AdamNet.accUpd
  refine congrArg (fun x => u d - c.η * x) (Finset.sum_congr rfl fun s _ => ?_)
  exact (adS_acfg _).trans (congrArg (adS c) (funext fun r => vOuterR_rd u z r))

lemma hh_eq (u z : ℕ → ℝ) (j : Fin d) (t : ℕ) : hh c u z t j = u j - c.η * ∑ s : Fin t, adS c (fun r : Fin (s + 1) =>
    (∑ b ∈ range c.B, d1 c u z r b * c.dact (h1of c (hh c u z r) b) * c.xs b j) / c.B) := by
  induction t with
  | zero => simp [hh_zero]
  | succ t ih =>
    rw [hh_succ, ih, Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last]
    ring

lemma vparR_col (he : ∀ x, e.eval ![x] = c.dact x) (u z : ℕ → ℝ) :
    ∀ (t : ℕ) (j : Fin d), (net c e).vparR u z (colV j) t = hh c u (zs d z) t j := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro j
  rw [AdamNet.Net.vparR_eq, initR_vec, vslot_col, hh_eq]
  unfold AdamNet.accUpd
  refine congrArg (fun x => u j - c.η * x) (Finset.sum_congr rfl fun s _ => ?_)
  refine (adS_acfg _).trans (congrArg (adS c) (funext fun r => ?_))
  have hr : (r : ℕ) < t := by
    have := s.isLt
    have := r.isLt
    omega
  rw [vOuterR_col u z r he]
  simp only [ih r hr]

/-- The vector parameters at step t read the G-vars below `sI t` and the events below 3 t B. -/
lemma vparR_congr_lt {u u' z z' : ℕ → ℝ} (hu : ∀ i < sI c.B d t, u i = u' i) (hz : ∀ x < 3 * (t * c.B), z x = z' x)
    (v : Vc d) : (net c e).vparR u (liftZ d z) v t = (net c e).vparR u' (liftZ d z') v t := by
  have h0 : (net c e).slot (h2T c ⟨0, c.Bpos⟩) t = sI c.B d t := by
    rw [slot_h2]
    unfold fI sI
    omega
  refine AdamNet.Net.vparR_congr hu (fun i hi => ?_) (fun v => (AdamNet.Net.vslot_lt_slot v _ t).trans_eq h0) v t
    fun b r hr => (AdamNet.Net.slot_lt_slot_step hr _ b).trans_eq h0
  unfold liftZ
  split_ifs
  · exact hz _ (by unfold sI at hi; omega)
  · rfl

/-! ### The ideal inputs and moments are AdamBatch's -/

/-- The label of slot d + 1 + x: instruction x mod 3B at step x / 3B. -/
def lbl (x : ℕ) : Tg c × ℕ := (⟨x % (3 * c.B), Nat.mod_lt _ (by
  have := c.Bpos
  omega)⟩, x / (3 * c.B))

lemma lab_eq (x : ℕ) : (net c e).lab (d + 1 + x) = some (lbl x) := by
  have h : (net c e).N.lab (x % (3 * c.B)) = some (lbl x).1 :=
    AttnNet.Numbering.lab_idx (net c e).N (lbl x).1
  simp only [AdamNet.Net.lab, Fintype.card_fin, le_add_iff_nonneg_right, zero_le, ite_true,
    Nat.add_sub_cancel_left, h, Option.map_some]
  rfl

lemma lbl_mod (x : ℕ) : (lbl (c := c) x).1.val % 3 = x % 3 := Nat.mod_mod_of_dvd _ (dvd_mul_right 3 _)

lemma lbl_t (x : ℕ) : (lbl (c := c) x).2 = tOf c.B (x / 3) := by
  simp [lbl, tOf, Nat.div_div_eq_div_mul, mul_comm]

lemma lbl_b (x : ℕ) : (bT c (lbl x).1 : ℕ) = bOf c.B (x / 3) := by
  simp [lbl, bT, bOf, Nat.mod_mul_right_div_self]

lemma ins_0 {x : ℕ} (h : x % 3 = 0) :
    (net c e).ins (lbl x).1 = .fwd () (.lip c.act (H1 c (bT c (lbl x).1))) := by
  have := lbl_mod (c := c) x
  simp [net, ins, this, h]

lemma ins_1 {x : ℕ} (h : x % 3 = 1) : (net c e).ins (lbl x).1 =
    .mom (.vpar rdV) (.lip c.act (.row (h2T c (bT c (lbl x).1)))) := by
  have := lbl_mod (c := c) x
  simp [net, ins, this, h]

lemma ins_2 {x : ℕ} (h : x % 3 = 2) : (net c e).ins (lbl x).1 = .bwd () (DD c e (bT c (lbl x).1)) := by
  have := lbl_mod (c := c) x
  simp [net, ins, this, h]

variable (he : ∀ x, e.eval ![x] = c.dact x)
include he

lemma phiR_eq (j : ℕ) : (net c e).phiR u z j = phiRow c j u (zs d z) := by
  by_cases hj : j < d + 1
  · have hd : ¬ d < j := by omega
    simp [AdamNet.Net.phiR, lab_lt hj, phiRow, hd]
  obtain ⟨x, rfl⟩ : ∃ x, j = d + 1 + x := ⟨j - (d + 1), by omega⟩
  have h3 : x % 3 = 0 ∨ x % 3 = 1 ∨ x % 3 = 2 := by omega
  simp only [AdamNet.Net.phiR, lab_eq, phiRow, Nat.add_sub_cancel_left, le_add_iff_nonneg_right, zero_le, true_and,
    ← lbl_t, ← lbl_b]
  rcases h3 with h | h | h
  · rw [ins_0 h]
    simp [h, x1, h1, reR_lip, reR_h1, vparR_col he]
  · rw [ins_1 h]
    simp [h]
  · rw [ins_2 h]
    simp [h, dd, reR_DD u z _ he, vparR_rd]
    ring

omit he in
lemma psiR_eq (j : ℕ) : (net c e).psiR u z j = psiRow c j u (zs d z) := by
  by_cases hj : j < d + 1
  · have hd : ¬ d < j := by omega
    simp [AdamNet.Net.psiR, lab_lt hj, psiRow, hd]
  obtain ⟨x, rfl⟩ : ∃ x, j = d + 1 + x := ⟨j - (d + 1), by omega⟩
  have h3 : x % 3 = 0 ∨ x % 3 = 1 ∨ x % 3 = 2 := by omega
  simp only [AdamNet.Net.psiR, lab_eq, psiRow, Nat.add_sub_cancel_left, le_add_iff_nonneg_right, zero_le, true_and,
    ← lbl_t, ← lbl_b]
  rcases h3 with h | h | h
  · rw [ins_0 h]
    simp [h]
  · rw [ins_1 h]
    simp [h, reR_lip, reR_row_h2, reR_vpar, vparR_rd]
  · rw [ins_2 h]
    simp [h]

/-! ### The ideal events -/

/-- The net's outer functions of a pair: Fs on h2_b, Gs on d1_b (its own factors carry the 1/B of the gradient). -/
def ofPair (Fs Gs : OuterFns c.B) : (net c e).OuterFns := fun a _ t x =>
  if a.val % 3 = 0 then Fs t (bT c a) x else if a.val % 3 = 2 then Gs t (bT c a) (fun i => x i * c.B) else 0

lemma ownRow_fwd {k : Unit} (e₀ : RE (Tg c) (Vc d)) :
    (net c e).ownRow k false e₀ t u z = histD c u (zs d z) t := by
  funext i
  simp only [AdamNet.Net.ownRow, AdamNet.Net.oRow_own]
  refine (reR_DD u z _ he _).trans ?_
  rw [vparR_rd]
  have h : (net c e).oP k = c.B := rfl
  simp only [histD, dd, finProdFinEquiv_symm_apply, Fin.divNat, Fin.modNat, Fin.val_mk, h]
  ring

lemma ownRow_bwd {k : Unit} (e₀ : RE (Tg c) (Vc d)) :
    (net c e).ownRow k true e₀ t u z = fun i => histX c u (zs d z) t i / c.B := by
  funext i
  simp only [AdamNet.Net.ownRow, AdamNet.Net.oRow_own]
  have h : (net c e).oP k = c.B := rfl
  simp only [histX, x1, h1, Bool.not_true, Bool.false_eq_true, ite_false, finProdFinEquiv_symm_apply, Fin.divNat,
    Fin.modNat, Fin.val_mk, h]
  refine (reR_lip u z _ _ _).trans ?_
  rw [reR_lip]
  erw [reR_h1]
  simp only [vparR_col he]
  ring

lemma evIdeal_eq (Fs Gs : OuterFns c.B) (m : ℕ → ℝ) (x : ℕ) :
    (net c e).evIdeal (ofPair Fs Gs) u m z (d + 1 + x) = evIdeal c Fs Gs u m (zs d z) x := by
  have h3 : x % 3 = 0 ∨ x % 3 = 1 ∨ x % 3 = 2 := by omega
  have hdec := slot_decomp c.B (x / 3)
  simp only [AdamNet.Net.evIdeal, lab_eq, evIdeal]
  rcases h3 with h | h | h
  · rw [ins_0 h]
    simp only [ofPair, lbl_mod, h, ownRow_fwd u z _ he]
    rw [lbl_t, lbl_b]
    simp
  · rw [ins_1 h]
    simp only [h, one_ne_zero, ite_false, ite_true]
    unfold oI
    rw [hdec]
    congr 1
    omega
  · rw [ins_2 h]
    simp only [ofPair, lbl_mod, h, ownRow_bwd u z _ he]
    have hB := B_ne c
    simp only [show (2 : ℕ) ≠ 0 by norm_num, show (2 : ℕ) ≠ 1 by norm_num, ite_false, ite_true, div_mul_cancel₀ _ hB]
    rw [lbl_t, lbl_b]

lemma idealZ_ab (Fs Gs : OuterFns c.B) (u m : ℕ → ℝ) (x : ℕ) :
    (net c e).idealZ (ofPair Fs Gs) u m (d + 1 + x) = idealZ c Fs Gs u m x :=
  AdamNet.Net.idealZ_shift (fun _ => lab_lt) (fun u m z x => evIdeal_eq u z he Fs Gs m x) (idealZ_unfold c Fs Gs) u m x

lemma idealPhi_ab (Fs Gs : OuterFns c.B) (k : ℕ) :
    (net c e).idealPhi (ofPair Fs Gs) k = idealPhi c Fs Gs k := by
  funext m u
  simp only [AdamNet.Net.idealPhi, idealPhi, phiR_eq _ _ he]
  congr 1
  exact funext (idealZ_ab he _ _ _ _)

lemma idealPsi_ab (Fs Gs : OuterFns c.B) (k : ℕ) :
    (net c e).idealPsi (ofPair Fs Gs) k = idealPsi c Fs Gs k := by
  funext m u
  simp only [AdamNet.Net.idealPsi, idealPsi, psiR_eq]
  congr 1
  exact funext (idealZ_ab he _ _ _ _)

/-! ### The ideal program's matrices -/

omit he in
lemma K_eq (T : ℕ) : (net c e).K T = K c.B d T := by
  simp only [AdamNet.Net.K, K, Fintype.card_fin]
  ring

omit he in
lemma pTr_eq : (net c e).pTr = aTr d := by
  funext j
  by_cases hj : j < d + 1
  · have hd : ¬ d < j := by omega
    simp [AdamNet.Net.pTr, aTr, AdamNet.Net.lab, hd]
  obtain ⟨x, rfl⟩ : ∃ x, j = d + 1 + x := ⟨j - (d + 1), by omega⟩
  have h3 : x % 3 = 0 ∨ x % 3 = 1 ∨ x % 3 = 2 := by omega
  simp only [AdamNet.Net.pTr, lab_eq, aTr, Nat.add_sub_cancel_left]
  rcases h3 with h | h | h
  · rw [ins_0 h]
    simp [h]
  · rw [ins_1 h]
    simp [h]
  · rw [ins_2 h]
    simp [h]

omit he in
lemma pMat_val (T : ℕ) {j : ℕ} (hj : j < K c.B d T) : ((net c e).pMat T j : ℕ) = (aMat c.B d T j : ℕ) := by
  have hK := K_eq (c := c) (e := e) T
  by_cases hd : j < d + 1
  · have hn : ¬ d < j := by omega
    have hw : ¬ IsW d j := by
      unfold IsW
      omega
    simp [AdamNet.Net.pMat, AdamNet.Net.lab, AdamNet.Net.freshIdx, aMat, hw, hn, hK, min_eq_left hj.le, min_eq_left (Nat.succ_le_of_lt hj)]
    omega
  obtain ⟨x, rfl⟩ : ∃ x, j = d + 1 + x := ⟨j - (d + 1), by omega⟩
  have h3 : x % 3 = 0 ∨ x % 3 = 1 ∨ x % 3 = 2 := by omega
  simp only [AdamNet.Net.pMat, lab_eq]
  rcases h3 with h | h | h
  · rw [ins_0 h]
    simp [aMat, IsW, AdamNet.Net.matIdx, h]
  · rw [ins_1 h]
    simp [AdamNet.Net.freshIdx, aMat, IsW, h, hK, min_eq_left hj.le, min_eq_left (Nat.succ_le_of_lt hj)]
    omega
  · rw [ins_2 h]
    simp [aMat, IsW, AdamNet.Net.matIdx, h]

/-- The net's limit row, moments and events are AdamBatch's, at Gaussian rows that agree on the common coordinates. -/
lemma limit_ab (T : ℕ) (Fs Gs : OuterFns c.B) (ξ : Fin ((net c e).K T) → ℝ) (ξ' : Fin (K c.B d T) → ℝ)
    (hξ : eg ξ = eg ξ') :
    (net c e).uStar T (ofPair Fs Gs) ξ = uStar c T Fs Gs ξ' ∧ (net c e).mStar T (ofPair Fs Gs) = mStar c T Fs Gs := by
  have hφ : (net c e).idealPhi (ofPair Fs Gs) = idealPhi c Fs Gs := funext (idealPhi_ab he Fs Gs)
  have hψ : (net c e).idealPsi (ofPair Fs Gs) = idealPsi c Fs Gs := funext (idealPsi_ab he Fs Gs)
  have hm : MatAgree ((net c e).pMat T) (aTr d) (fun _ => 1) (aMat c.B d T) (aTr d) (fun _ => 1) (K c.B d T) :=
    fun s hs => ⟨pMat_val T hs, rfl, rfl⟩
  have := limit_val (tr := aTr d) (σ := fun _ => 1) (φ := idealPhi c Fs Gs) (ψ := idealPsi c Fs Gs) (K_eq (e := e) T) hm ξ ξ' hξ
  refine ⟨?_, funext fun b => ?_⟩
  · simpa only [AdamNet.Net.uStar, AdamNet.Net.thStar, uStar, thStar, hφ, hψ, pTr_eq] using this.1
  · simpa only [AdamNet.Net.mStar, AdamNet.Net.thStar, mStar, thStar, hφ, hψ, pTr_eq] using this.2 b

/-! ### Outer averages -/

lemma zStar_ab (T : ℕ) (Fs Gs : OuterFns c.B) (ξ : Fin ((net c e).K T) → ℝ) (ξ' : Fin (K c.B d T) → ℝ)
    (hξ : eg ξ = eg ξ') :
    zs d ((net c e).zStar T (ofPair Fs Gs) ξ) = zStar c T Fs Gs ξ' := by
  obtain ⟨hu, hm⟩ := limit_ab he T Fs Gs ξ ξ' hξ
  funext x
  simp only [zs, AdamNet.Net.zStar, zStar, hu, hm]
  exact idealZ_ab he _ _ _ _ x

lemma reR_dd (b : Fin c.B) : (net c e).reR u z t (DD c e b) = dd c u (zs d z) t b := by
  rw [reR_DD u z t he, vparR_rd]
  simp only [dd]
  ring

lemma reR_x1 (b : Fin c.B) : (net c e).reR u z t (.lip c.act (H1 c b)) = x1 c u (zs d z) t b := by
  simp [reR_lip, reR_h1, x1, h1, vparR_col he]

lemma reR_x1B (b : Fin c.B) : (net c e).reR u z t (RE.smul (1 / (c.B : ℝ)) (.lip c.act (H1 c b))) =
    x1 c u (zs d z) t b / c.B := by
  rw [RE.smul, reR_lip, reR_x1 u z t he]
  ring

omit he in
lemma pad_iA {t : ℕ} (x : Fin (t * c.B) → ℝ) (r : Fin t) (p : Fin c.B) :
    pad x (AdamNet.Net.iA r p : Fin (t * c.B + t * c.B + 1)) = embA c t x (iA c.B t r p) := by
  rw [embA_iA]
  exact AdamNet.Net.pad_own x _ |>.trans (congrArg x (Fin.ext (by
    simp [finProdFinEquiv_apply_val]
    ring)))

lemma oQ_fwd (b : Fin c.B) (x : Fin (t * c.B) → ℝ) :
    (net c e).oQ () t (pad x) ((net c e).oRow () false (.lip c.act (H1 c b)) t u z) =
      QF c t (embA c t x) (rowF c t b u (zs d z)) := by
  have hB (r : Fin t) (p : Fin c.B) : (net c e).oRow () false (.lip c.act (H1 c b)) t u z (AdamNet.Net.iB r p) =
      x1 c u (zs d z) r p / c.B := (AdamNet.Net.oRow_iB _ _ _ _ _ _ _ _).trans (reR_x1B u z r he p)
  have hC : (net c e).oRow () false (.lip c.act (H1 c b)) t u z (AdamNet.Net.iC t ((net c e).oP ())) =
      x1 c u (zs d z) t b := (AdamNet.Net.oRow_iC _ _ _ _ _ _).trans (reR_x1 u z t he b)
  unfold AdamNet.Net.oQ QF AdamMlp.Uf accUpd
  rw [hC, ← rowF_iC (c := c) (t := t) (b := b) (u := u) (z := zs d z)]
  refine congrArg₂ (· * ·) (Finset.sum_congr rfl fun s _ => ?_) rfl
  refine (adS_acfg _).trans (congrArg (adS c) (funext fun r => ?_))
  have hr : (r : ℕ) < t := by
    have := s.isLt
    have := r.isLt
    omega
  simp only [hr, ↓reduceDIte, pairP, Finset.sum_div]
  refine Finset.sum_congr rfl fun p _ => ?_
  erw [pad_iA x ⟨r, hr⟩ p, hB ⟨r, hr⟩ p, rowF_iB]
  ring

omit he in
lemma pad_iB {t : ℕ} (x : Fin (t * c.B) → ℝ) (r : Fin t) (p : Fin c.B) :
    pad x (AdamNet.Net.iA r p : Fin (t * c.B + t * c.B + 1)) * c.B = embB c t (fun i => x i * c.B) (iB c.B t r p) := by
  rw [embB_iB]
  exact (congrArg (· * (c.B : ℝ)) (AdamNet.Net.pad_own x _)).trans (congrArg (fun i => x i * c.B)
    (Fin.ext (by
      simp [finProdFinEquiv_apply_val]
      ring)))

lemma oQ_bwd (b : Fin c.B) (x : Fin (t * c.B) → ℝ) :
    (net c e).oQ () t (pad x) ((net c e).oRow () true (DD c e b) t u z) =
      QG c t (embB c t (fun i => x i * c.B)) (rowG c t b u (zs d z)) := by
  have hA (r : Fin t) (p : Fin c.B) : (net c e).oRow () true (DD c e b) t u z (AdamNet.Net.iB r p) =
      dd c u (zs d z) r p := (AdamNet.Net.oRow_iB _ _ _ _ _ _ _ _).trans (reR_dd u z r he p)
  have hC : (net c e).oRow () true (DD c e b) t u z (AdamNet.Net.iC t ((net c e).oP ())) =
      dd c u (zs d z) t b := (AdamNet.Net.oRow_iC _ _ _ _ _ _).trans (reR_dd u z t he b)
  unfold AdamNet.Net.oQ QG AdamMlp.Uf accUpd
  rw [hC, ← rowG_iC (c := c) (t := t) (b := b) (u := u) (z := zs d z)]
  refine congrArg₂ (· * ·) (Finset.sum_congr rfl fun s _ => ?_) rfl
  refine (adS_acfg _).trans (congrArg (adS c) (funext fun r => ?_))
  have hr : (r : ℕ) < t := by
    have := s.isLt
    have := r.isLt
    omega
  simp only [hr, ↓reduceDIte, pairP, Finset.sum_div]
  refine Finset.sum_congr rfl fun p _ => ?_
  have hB := B_ne c
  erw [← pad_iB x ⟨r, hr⟩ p, hA ⟨r, hr⟩ p, rowG_iA]
  field_simp
  exact mul_comm _ _

omit he in
lemma ofPair_h2 (Fs Gs : OuterFns c.B) (b : Fin c.B) (t : ℕ) (x : Fin (t * c.B) → ℝ) :
    (ofPair (e := e) Fs Gs) (h2T c b) () t x = Fs t b x := by
  have h : (h2T c b).val % 3 = 0 := by simp [h2T]
  simp [ofPair, h, bT_h2]

omit he in
lemma ofPair_d1 (Fs Gs : OuterFns c.B) (b : Fin c.B) (t : ℕ) (x : Fin (t * c.B) → ℝ) :
    (ofPair (e := e) Fs Gs) (d1T c b) () t x = Gs t b (fun i => x i * c.B) := by
  have h : (d1T c b).val % 3 = 2 := by simp [d1T]
  simp [ofPair, h, bT_d1]

/-- The net's form at h2_b is AdamBatch's `Fform`. -/
lemma form_h2 (T : ℕ) (Fs Gs : OuterFns c.B) (b : Fin c.B) (t : ℕ) (x : Fin (t * c.B) → ℝ) :
    (net c e).Form T (ofPair Fs Gs) () false (.lip c.act (H1 c b)) t x = Fform c T Fs Gs t b x := by
  simp only [AdamNet.Net.Form, Fform, Outer.outerLim]
  refine integral_stdPi_cast (K_eq (e := e) T) _ _ fun ξ ξ' hξ => ?_
  obtain ⟨hu, -⟩ := limit_ab he T Fs Gs ξ ξ' hξ
  refine (oQ_fwd _ _ _ he b x).trans ?_
  rw [zStar_ab he T Fs Gs ξ ξ' hξ, hu]
  rfl

/-- The net's form at d1_b is AdamBatch's `Gform` (the 1/B sits on the gradient factor). -/
lemma form_d1 (T : ℕ) (Fs Gs : OuterFns c.B) (b : Fin c.B) (t : ℕ) (x : Fin (t * c.B) → ℝ) :
    (net c e).Form T (ofPair Fs Gs) () true (DD c e b) t x = Gform c T Fs Gs t b (fun i => x i * c.B) := by
  simp only [AdamNet.Net.Form, Gform, Outer.outerLim]
  refine integral_stdPi_cast (K_eq (e := e) T) _ _ fun ξ ξ' hξ => ?_
  obtain ⟨hu, -⟩ := limit_ab he T Fs Gs ξ ξ' hξ
  refine (oQ_bwd _ _ _ he b x).trans ?_
  rw [zStar_ab he T Fs Gs ξ ξ' hξ, hu]
  rfl

/-- **A pair is consistent for AdamBatch iff its net family is consistent.** -/
theorem consistent_ofPair (T : ℕ) (Fs Gs : OuterFns c.B) :
    (net c e).Consistent T (ofPair Fs Gs) ↔ Consistent c T Fs Gs := by
  refine ⟨fun h => ⟨fun t b hb x => ?_, fun t b hb x => ?_⟩, fun hcons a k e₀ tr h t x => ?_⟩
  · have := h (h2T c ⟨b, hb⟩) () _ false (Or.inl ⟨ins_h2 _, rfl⟩) t x
    rwa [ofPair_h2, form_h2 he] at this
  · have hB := B_ne c
    have hx : (fun i => x i / c.B * c.B) = x := funext fun i => div_mul_cancel₀ _ hB
    have := h (d1T c ⟨b, hb⟩) () _ true (Or.inr ⟨ins_d1 _, rfl⟩) t (fun i => x i / c.B)
    have h' := (ofPair_d1 (e := e) Fs Gs ⟨b, hb⟩ t (fun i => x i / c.B)).symm.trans this
    have h2 := form_d1 he T Fs Gs ⟨b, hb⟩ t (fun i => x i / c.B)
    simp only [hx] at h' h2
    exact h'.trans h2
  rcases tg_cases (c := c) a with ⟨b, rfl⟩ | ⟨b, rfl⟩ | ⟨b, rfl⟩
  · rw [ins_h2] at h
    obtain ⟨⟨hk, he₀⟩, rfl⟩ : (() = k ∧ .lip c.act (H1 c b) = e₀) ∧ tr = false := by
      rcases h with ⟨h, h'⟩ | ⟨h, _⟩
      · simpa [h'] using h
      · cases h
    subst hk he₀
    exact (ofPair_h2 Fs Gs b t x).trans ((hcons.1 t b b.isLt x).trans (form_h2 he T Fs Gs b t x).symm)
  · rw [ins_o] at h
    rcases h with ⟨h, _⟩ | ⟨h, _⟩ <;> cases h
  · rw [ins_d1] at h
    obtain ⟨⟨hk, he₀⟩, rfl⟩ : (() = k ∧ DD c e b = e₀) ∧ tr = true := by
      rcases h with ⟨h, _⟩ | ⟨h, h'⟩
      · cases h
      · simpa [h'] using h
    subst hk he₀
    exact (ofPair_d1 Fs Gs b t x).trans ((hcons.2 t b b.isLt _).trans (form_d1 he T Fs Gs b t x).symm)

omit he in
lemma ostar_o (T : ℕ) (b : Fin c.B) (t : ℕ) : (net c e).Ostar T (oT c b) () t = 0 :=
  AdamNet.Net.Ostar_nonuse net_wf () t (fun _ _ => by
    rw [ins_o]
    simp) fun _ _ => by
    rw [ins_o]
    simp

omit he in
/-- AdamBatch's limit outer functions: the net's `Ostar` read at h2_b and at d1_b (undoing its 1/B). -/
def _root_.TensorEngine.Programs.AdamBatch.Fstar (c : Cfg d) (T : ℕ) : OuterFns c.B := fun t b x =>
  if h : b < c.B then (net c (NonSmooth.fnE c.dact (.var 0))).Ostar T (h2T c ⟨b, h⟩) () t x else 0

omit he in
def _root_.TensorEngine.Programs.AdamBatch.Gstar (c : Cfg d) (T : ℕ) : OuterFns c.B := fun t b x =>
  if h : b < c.B then
    (net c (NonSmooth.fnE c.dact (.var 0))).Ostar T (d1T c ⟨b, h⟩) () t (fun i => x i / c.B) else 0

omit he in
lemma ofPair_star₀ (T : ℕ) :
    ofPair (e := NonSmooth.fnE c.dact (.var 0)) (Fstar c T) (Gstar c T) =
      (net c (NonSmooth.fnE c.dact (.var 0))).Ostar T := by
  funext a k t x
  cases k
  rcases tg_cases (c := c) a with ⟨b, rfl⟩ | ⟨b, rfl⟩ | ⟨b, rfl⟩
  · refine (ofPair_h2 _ _ b t x).trans ?_
    simp [Fstar]
  · rw [ostar_o]
    simp [ofPair, oT]
  · have hB := B_ne c
    refine (ofPair_d1 _ _ b t x).trans ?_
    simp [Gstar, hB]

omit he in
/-- **The limit pair is consistent.** -/
theorem consistent_star (T : ℕ) : Consistent c T (Fstar c T) (Gstar c T) :=
  (consistent_ofPair (e := NonSmooth.fnE c.dact (.var 0)) (fun _ => rfl) T _ _).1
    (ofPair_star₀ T ▸ AdamNet.Net.consistent_star T net_wf)

/-- **AdamBatch's limit outer functions are the net's.** -/
theorem ofPair_star (T : ℕ) : ofPair (e := e) (Fstar c T) (Gstar c T) = (net c e).Ostar T :=
  AdamNet.Net.consistent_unique net_wf ((consistent_ofPair he T _ _).2 (consistent_star T))
    (AdamNet.Net.consistent_star T net_wf) fun a k t hf hb => by
      rcases tg_cases (c := c) a with ⟨b, rfl⟩ | ⟨b, rfl⟩ | ⟨b, rfl⟩
      · exact absurd (ins_h2 (e := e) b) (hf _)
      · rw [ostar_o]
        funext x
        simp [ofPair, oT]
      · exact absurd (ins_d1 (e := e) b) (hb _)

/-! ### No atom -/

/-- No atom at AdamBatch's limit pre-activations is no atom at the net's kernel sites. -/
lemma siteNA_h2 {T : ℕ} {Fs Gs : OuterFns c.B} (hk : KinkFree c T e Fs Gs) {t : ℕ} (ht : t ≤ T) (b : Fin c.B) :
    (net c e).SiteNA T (ofPair Fs Gs) t e (.row (h2T c b)) := by
  refine (noKinkAtom_cast (K_eq (e := e) T) _ _ (fun ξ ξ' hξ => ?_) e).2 ((hk b b.isLt).2 t ht)
  rw [reR_row_h2, (limit_ab he T Fs Gs ξ ξ' hξ).1, zStar_ab he T Fs Gs ξ ξ' hξ]

lemma siteNA_h1 {T : ℕ} {Fs Gs : OuterFns c.B} (hk : KinkFree c T e Fs Gs) {t : ℕ} (ht : t < T) (b : Fin c.B) :
    (net c e).SiteNA T (ofPair Fs Gs) t e (H1 c b) := by
  refine (noKinkAtom_cast (K_eq (e := e) T) _ _ (fun ξ ξ' hξ => ?_) e).2 ((hk b b.isLt).1 t ht)
  rw [reR_h1]
  simp only [vparR_col he]
  show ![h1 c _ (zs d _) t b] = _
  rw [(limit_ab he T Fs Gs ξ ξ' hξ).1, zStar_ab he T Fs Gs ξ ξ' hξ]

theorem noAtom_ab (T : ℕ) (Fs Gs : OuterFns c.B) (hk : KinkFree c T e Fs Gs) :
    (net c e).NoAtom T (ofPair Fs Gs) := by
  have h2s (t : ℕ) (ht : t ≤ T) (b : Fin c.B) := siteNA_h2 he hk ht b
  have h1s (t : ℕ) (ht : t < T) (b : Fin c.B) := siteNA_h1 he hk ht b
  have triv {S : NonSmooth.PExpr 1 → RE (Tg c) (Vc d) → Prop} (b : Fin c.B) : (H1 (d := d) c b).Sites S := fun _ => trivial
  refine ⟨fun t ht a => ?_, fun t ht => ⟨fun k p => ?_, fun v => ?_⟩⟩
  · rcases tg_cases (c := c) a with ⟨b, rfl⟩ | ⟨b, rfl⟩ | ⟨b, rfl⟩
    · rw [ins_h2]
      exact triv b
    · rw [ins_o]
      exact ⟨trivial, trivial⟩
    · rw [ins_d1]
      exact ⟨h2s t ht b, trivial, trivial⟩
  · exact ⟨⟨h2s t ht.le p, trivial, trivial⟩, triv p⟩
  · show (vgrad c e v).Sites _
    unfold vgrad
    split_ifs
    · exact fun p => ⟨⟨h1s t ht p, triv p, trivial⟩, trivial⟩
    · exact fun p => ⟨trivial, trivial⟩

end TensorEngine.Programs.AdamBatch.AsNet

/-! ### Causality of the batch ideal program: the net's (act' = `fnE act' (var 0)`) -/

namespace TensorEngine.Programs.AdamBatch

open AsNet GenX

variable {d : ℕ} {c : Cfg d} (Fs Gs : OuterFns c.B)

lemma idealZ_eq (u m : ℕ → ℝ) (e : ℕ) : idealZ c Fs Gs u m e = evIdeal c Fs Gs u m (idealZ c Fs Gs u m) e :=
  AdamNet.Net.idealZ_eq_of_shift (net := net c (NonSmooth.fnE c.dact (.var 0))) (fun _ => lab_lt)
    (fun u m z x => evIdeal_eq u z (fun _ => rfl) Fs Gs m x) (idealZ_unfold c Fs Gs) u m e

/-- Event e of an ideal row reads the row below d + 1 + e and the moments up to d + 1 + e only. -/
lemma idealZ_congr (u u' m m' : ℕ → ℝ) :
    ∀ e, (∀ b < d + 1 + e, u b = u' b) → (∀ b < d + 1 + e + 1, m b = m' b) →
      idealZ c Fs Gs u m e = idealZ c Fs Gs u' m' e := fun e hu hm =>
  AdamNet.Net.idealZ_congr_of_shift (net := net c (NonSmooth.fnE c.dact (.var 0))) (fun _ => lab_lt)
    (fun u m z x => evIdeal_eq u z (fun _ => rfl) Fs Gs m x) (idealZ_unfold c Fs Gs) e hu fun i hi => hm i (by omega)

variable {Fs Gs} in
/-- The output event of slot (t, b) is the stored moment f_(t,b). -/
lemma idealZ_eO (u m : ℕ → ℝ) {t b : ℕ} (hb : b < c.B) :
    idealZ c Fs Gs u m (eO c.B t b) = m (oI c.B d t b) := by
  rw [idealZ_eq]
  unfold evIdeal
  rw [ite_eq_right (by unfold eO; omega), ite_eq_left (by unfold eO; omega),
    show eO c.B t b / 3 = t * c.B + b by unfold eO; omega, tOf_slot hb, bOf_slot hb]

/-- Input k of a row reads the row below k and the events e with d + 1 + e < k only. -/
lemma phiRow_congr (k : ℕ) (u u' z z' : ℕ → ℝ) (hu : ∀ i < k, u i = u' i)
    (hz : ∀ e, e + (d + 1) < k → z e = z' e) : phiRow c k u z = phiRow c k u' z' := by
  rw [← zs_liftZ (d := d) z, ← zs_liftZ (d := d) z', ← phiR_eq (e := NonSmooth.fnE c.dact (.var 0)) _ _
    (fun _ => rfl), ← phiR_eq (e := NonSmooth.fnE c.dact (.var 0)) _ _ (fun _ => rfl)]
  refine AdamNet.Net.phiR_congr net_wf hu fun i hi => ?_
  unfold liftZ
  split_ifs
  · exact hz _ (by omega)
  · rfl

/-- The moment summand k of a row reads the row below k and the events e with d + 1 + e < k only. -/
lemma psiRow_congr (k : ℕ) (u u' z z' : ℕ → ℝ) (hu : ∀ i < k, u i = u' i)
    (hz : ∀ e, e + (d + 1) < k → z e = z' e) : psiRow c k u z = psiRow c k u' z' := by
  rw [← zs_liftZ (d := d) z, ← zs_liftZ (d := d) z', ← psiR_eq (e := NonSmooth.fnE c.dact (.var 0)),
    ← psiR_eq (e := NonSmooth.fnE c.dact (.var 0))]
  refine AdamNet.Net.psiR_congr net_wf hu fun i hi => ?_
  unfold liftZ
  split_ifs
  · exact hz _ (by omega)
  · rfl

/-- The first layer at step t reads the G-vars below `sI t` and the events below 3 t B only. -/
lemma hh_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < sI c.B d t, u i = u' i) (hz : ∀ e < 3 * (t * c.B), z e = z' e)
    (j : Fin d) : hh c u z t j = hh c u' z' t j := by
  rw [← zs_liftZ (d := d) z, ← zs_liftZ (d := d) z',
    ← vparR_col (e := NonSmooth.fnE c.dact (.var 0)) (fun _ => rfl) u _ t,
    ← vparR_col (e := NonSmooth.fnE c.dact (.var 0)) (fun _ => rfl) u' _ t]
  exact vparR_congr_lt t hu hz _

lemma h1_congr (u u' z z' : ℕ → ℝ) (t b : ℕ) (hu : ∀ i < sI c.B d t, u i = u' i)
    (hz : ∀ e < 3 * (t * c.B), z e = z' e) : h1 c u z t b = h1 c u' z' t b := by
  unfold h1 h1of
  exact sum_congr rfl fun j _ => by rw [hh_congr u u' z z' t hu hz j]

/-- The readout at step t reads the G-vars below `sI t` and the events below 3 t B only. -/
lemma vv_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < sI c.B d t, u i = u' i)
    (hz : ∀ e < 3 * (t * c.B), z e = z' e) : vv c u z t = vv c u' z' t := by
  rw [← zs_liftZ (d := d) z, ← zs_liftZ (d := d) z', ← vparR_rd (e := NonSmooth.fnE c.dact (.var 0)),
    ← vparR_rd (e := NonSmooth.fnE c.dact (.var 0))]
  exact vparR_congr_lt t hu hz _

end TensorEngine.Programs.AdamBatch
