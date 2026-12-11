/- Prototype: the batch MLP of `AdamBatch` as an `AdamNet.Net` (Net encoding, WF / Reg discharge, moment limit). -/
import TensorEngine.Proofs.AdamNet.Limit
import TensorEngine.Proofs.AdamBatch.Limit
import TensorEngine.Proofs.AttentionLimit.Classes

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch.AsNet

open AdamNet GenX
open Limits (PseudoLipschitz)

/-- Labels per sample b: first layer h1, second layer h2 (the W use), output moment o, backprop signal dd at h2,
    backprop signal d1 at act(h1) (the Wᵀ use). -/
inductive Tag (B : ℕ) : Type
  | h1 (b : Fin B)
  | h2 (b : Fin B)
  | o (b : Fin B)
  | dd (b : Fin B)
  | d1 (b : Fin B)
  deriving DecidableEq, Fintype

namespace Tag

variable {B : ℕ}

def rk : Tag B → ℕ
  | h1 _ => 0
  | h2 _ => 1
  | o _ => 2
  | dd _ => 3
  | d1 _ => 4

def enc (a : Tag B) : ℕ := Fintype.equivFin (Tag B) a

lemma enc_inj : Function.Injective (enc (B := B)) := Fin.val_injective.comp (Fintype.equivFin _).injective

end Tag

def numbering (B : ℕ) : AttnNet.Numbering (Tag B) := AttnNet.Numbering.ofKey Tag.rk Tag.enc_inj

/-- Vector parameters: `none` the readout v, `some j` column j of U. -/
abbrev Vec (d : ℕ) : Type := Option (Fin d)

variable {d : ℕ} (c : Cfg d)

/-- r e. -/
def smul {Tg Vc : Type} (r : ℝ) (e : RE Tg Vc) : RE Tg Vc := .lip (fun z => r * z) e

def ins : Tag c.B → Ins (Tag c.B) Unit (Vec d)
  | .h1 b => .row (.sum fun j => smul (c.xs b j) (.vpar (some j)))
  | .h2 b => .fwd () (.lip c.act (.row (.h1 b)))
  | .o b => .mom (.vpar none) (.lip c.act (.row (.h2 b)))
  | .dd b => .row (.bmul c.dact (.row (.h2 b))
      (.scl (fun u : Fin 1 → ℝ => c.dl b (u 0)) (fun _ => Tag.o b) (.vpar none)))
  | .d1 b => .bwd () (.row (.dd b))

def mgrad : Outer (Tag c.B) (Vec d) :=
  ⟨c.B, fun b => .row (.dd b), fun b => smul (1 / (c.B : ℝ)) (.lip c.act (.row (.h1 b)))⟩

def vgrad : Vec d → Outer (Tag c.B) (Vec d)
  | none => ⟨c.B, fun b => .scl (fun u : Fin 1 → ℝ => c.dl b (u 0)) (fun _ => Tag.o b) (.lip c.act (.row (.h2 b))),
      fun _ => .cst (1 / (c.B : ℝ))⟩
  | some j => ⟨c.B, fun b => .bmul c.dact (.row (.h1 b)) (.row (.d1 b)), fun b => .cst (c.xs b j / c.B)⟩

/-- The batch MLP as an AdamNet network. -/
def net : AdamNet.Net (Tag c.B) Unit (Vec d) where
  N := numbering c.B
  ins := ins c
  mgrad := fun _ => mgrad c
  vgrad := vgrad c
  vinit := fun _ => none
  β₁ := c.β₁
  β₂ := c.β₂
  mlr := fun _ => c.η
  meps := fun _ => c.ε
  vlr := fun _ => c.η
  veps := fun _ => c.ε

variable {c}

theorem net_wf : (net c).WF := by
  intro a
  cases a <;> simp [net, ins, Ins.Reads, RE.Reads, smul, numbering, Tag.rk, AttnNet.Numbering.ofKey]

lemma pl_dl {g : ℝ → ℝ} (hg : Lip g) : ∃ L p, PseudoLipschitz (fun u : Fin 1 → ℝ => g (u 0)) L p := by
  obtain ⟨K, hKn, hK⟩ := hg
  refine ⟨K, 0, fun u u' => ?_⟩
  rw [pow_zero, mul_one]
  have h0 : |u 0 - u' 0| ≤ ‖u - u'‖ := by
    simpa [Real.norm_eq_abs] using norm_le_pi_norm (u - u') 0
  exact (hK _ _).trans (mul_le_mul_of_nonneg_left h0 hKn)

theorem net_reg (hc : Reg c) (hβ₁ : 0 ≤ c.β₁ ∧ c.β₁ < 1) : (net c).Reg where
  β₁nonneg := hβ₁.1
  β₁lt := hβ₁.2
  β₂pos := hc.β₂pos
  β₂lt := hc.β₂lt
  meps _ := hc.εpos
  veps _ := hc.εpos
  ins a := by
    cases a <;> simp [net, ins, Ins.Reg, RE.Reg, smul, lip_const_mul, hc.act, hc.dact, hc.dactB, pl_dl (hc.dl _ (Fin.is_lt _))]
  mgrad _ := by
    intro p
    simp [net, mgrad, smul, RE.Reg, lip_const_mul, hc.act]
  vgrad v := by
    intro p
    cases v
    · have := pl_dl (hc.dl p.val p.isLt)
      simp [net, vgrad, RE.Reg, hc.act, this]
    · simp [net, vgrad, RE.Reg, hc.act, hc.dact, hc.dactB]


/-! ### Run bridge: the batch network's Adam state is the IR's state -/

section Run

variable {n : ℕ}

/-- The network's Adam state as the IR's: U's columns and v are the vector parameters. -/
def toIR (S : AdamBatch.Net n d) : AdamNet.State Unit (Vec d) n where
  mat := fun _ => ⟨S.W, S.mW, S.wW⟩
  vec := fun
    | none => ⟨fun i _ => S.v i, fun i _ => S.mv i, fun i _ => S.wv i⟩
    | some j => ⟨fun i _ => S.U i j, fun i _ => S.mU i j, fun i _ => S.wU i j⟩

variable (S : AdamBatch.Net n d)

local notation "ℛ" => AdamNet.Net.reW (net c) (AdamNet.State.W (toIR S)) (AdamNet.State.w (toIR S))

lemma reW_h1 (b : Fin c.B) (i : Fin n) : ℛ (.row (.h1 b)) i = BatchLimit.netH1 S.U (c.xs b) i := by
  rw [AdamNet.Net.reW_row_row _ _ net_wf (a := .h1 b) rfl, AdamNet.Net.reW_sum]
  simp only [BatchLimit.netH1, Ops.linear_apply, mul_one]
  exact Finset.sum_congr rfl fun j _ => mul_comm _ _

lemma reW_h2 (b : Fin c.B) :
    ℛ (.row (.h2 b)) = BatchLimit.netH2 c.act S.W S.U (c.xs b) := by
  rw [AdamNet.Net.reW_row_fwd _ _ net_wf (a := .h2 b) (k := ()) rfl]
  refine congrArg (Ops.linear (1 / Real.sqrt n) S.W) (funext fun j => ?_)
  exact congrArg c.act (reW_h1 S b j)

lemma momW_o (b : Fin c.B) :
    AdamNet.Net.momW (net c) (AdamNet.State.W (toIR S)) (AdamNet.State.w (toIR S)) (.o b) =
      BatchLimit.netOut c.act S.W S.U S.v (c.xs b) := by
  rw [AdamNet.Net.momW_mom _ _ net_wf (a := .o b) rfl]
  have h2 : ∀ i, ℛ (.lip c.act (.row (.h2 b))) i = c.act (BatchLimit.netH2 c.act S.W S.U (c.xs b) i) :=
    fun i => congrArg c.act (congrFun (reW_h2 S b) i)
  simp only [BatchLimit.netOut, Ops.linear_apply]
  show (∑ i, S.v i * ℛ (.lip c.act (.row (.h2 b))) i) / n = _
  simp only [h2]
  rw [div_eq_mul_inv, one_div]

lemma reW_dd (b : Fin c.B) (i : Fin n) :
    ℛ (.row (.dd b)) i = BatchLimit.netDelta2 c.act c.dact (c.dl b) S.W S.U S.v (c.xs b) i := by
  rw [AdamNet.Net.reW_row_row _ _ net_wf (a := .dd b) rfl]
  show c.dact (ℛ (.row (.h2 b)) i) * ((c.dl b (AdamNet.Net.momW (net c) _ _ (.o b))) * S.v i) = _
  rw [momW_o, congrFun (reW_h2 S b) i]
  simp only [BatchLimit.netDelta2]
  ring

lemma reW_d1 (b : Fin c.B) :
    ℛ (.row (.d1 b)) = BatchLimit.netDx1 c.act c.dact (c.dl b) S.W S.U S.v (c.xs b) := by
  rw [AdamNet.Net.reW_row_bwd _ _ net_wf (a := .d1 b) (k := ()) rfl]
  exact congrArg (Ops.linearT (1 / Real.sqrt n) S.W) (funext (reW_dd S b))

end Run

end TensorEngine.Programs.AdamBatch.AsNet
