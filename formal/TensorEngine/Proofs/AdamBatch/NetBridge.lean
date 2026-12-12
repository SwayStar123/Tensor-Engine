/- The batch MLP of `AdamBatch` as an `AdamNet.Net` with the SAME slot layout (tags h2_b, o_b, d1_b = 3b, 3b + 1,
   3b + 2; h1 and δh2 are inlined as row expressions), and its vector parameters as the batch rows `hh` / `vv`. -/
import TensorEngine.Proofs.AdamNet.IdealProg
import TensorEngine.Proofs.AdamBatch.ReluLimit

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch.AsNet

open AdamNet GenX

variable {d : ℕ} (c : Cfg d)

/-- Labels: slot 3b is h2_b (W forward), 3b + 1 the output moment, 3b + 2 d1_b (W transposed). -/
abbrev Tg : Type := Fin (3 * c.B)

/-- Vector parameters: column j of U, or the readout v, named so that `vslot` is j, resp. d. -/
abbrev Vc (d : ℕ) : Type := Fin (d + 1)

def colV (j : Fin d) : Vc d := (Fintype.equivFin (Vc d)).symm ⟨j, by have := j.isLt; simp [Vc] <;> omega⟩
def rdV : Vc d := (Fintype.equivFin (Vc d)).symm ⟨d, by simp [Vc]⟩

def bT (a : Tg c) : Fin c.B := ⟨a / 3, by omega⟩
def h2T (b : Fin c.B) : Tg c := ⟨3 * b, by omega⟩
def oT (b : Fin c.B) : Tg c := ⟨3 * b + 1, by omega⟩
def d1T (b : Fin c.B) : Tg c := ⟨3 * b + 2, by omega⟩

/-- r e. -/
def smul {Tg Vc : Type} (r : ℝ) (e : RE Tg Vc) : RE Tg Vc := .lip (fun z => r * z) e

/-- h1_b = Σ_j x_bj U_j. -/
def H1 (b : Fin c.B) : RE (Tg c) (Vc d) := .sum fun j => smul (c.xs b j) (.vpar (colV j))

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
  mgrad := fun _ => ⟨c.B, DD c e, fun b => smul (1 / (c.B : ℝ)) (.lip c.act (H1 c b))⟩
  vgrad := vgrad c e
  vinit := fun _ => none
  β₁ := c.β₁
  β₂ := c.β₂
  mlr := fun _ => c.η
  meps := fun _ => c.ε
  vlr := fun _ => c.η
  veps := fun _ => c.ε

variable {c} {e : NonSmooth.PExpr 1}

lemma bT_h2 (b : Fin c.B) : bT c (h2T c b) = b := Fin.ext (by simp [bT, h2T])
lemma bT_o (b : Fin c.B) : bT c (oT c b) = b := Fin.ext (by simp [bT, oT]; omega)
lemma bT_d1 (b : Fin c.B) : bT c (d1T c b) = b := Fin.ext (by simp [bT, d1T]; omega)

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
  · simp [net, ins, h, Ins.Reads, RE.Reads, H1, smul]
  · simp [net, ins, h, Ins.Reads, RE.Reads, h2T, bT]
    omega
  · simp [net, ins, h, Ins.Reads, RE.Reads, DD, h2T, oT, bT]
    omega

end TensorEngine.Programs.AdamBatch.AsNet
