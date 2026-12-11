/- Prototype: the batch MLP of `AdamBatch` as an `AdamNet.Net` (Net encoding, WF / Reg discharge, moment limit). -/
import TensorEngine.Proofs.AdamNet.Limit
import TensorEngine.Proofs.AdamBatch.Limit
import TensorEngine.Proofs.AttentionLimit.Classes

open Finset MeasureTheory ProbabilityTheory Filter

noncomputable section

namespace TensorEngine.Programs.AdamBatch.AsNet

open AdamNet GenX AttentionAdam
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
    · simp [net, vgrad, RE.Reg, hc.dact, hc.dactB]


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

lemma sum_fin_range (f : ℕ → ℝ) : ∑ b : Fin c.B, f b = ∑ b ∈ range c.B, f b :=
  (Finset.sum_range f).symm

lemma gradW_eq (i j : Fin n) :
    (net c).mOuterW (AdamNet.State.W (toIR S)) (AdamNet.State.w (toIR S)) () i j / (n * Real.sqrt n) =
      gradW c.act c.dact c.B c.xs c.dl S.W S.U S.v i j := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  have hs : Real.sqrt n ≠ 0 := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 (Fin.pos i))
  have hB : (c.B : ℝ) ≠ 0 := Nat.cast_ne_zero.2 c.Bpos.ne'
  have h : (net c).mOuterW (AdamNet.State.W (toIR S)) (AdamNet.State.w (toIR S)) () i j =
      ∑ b ∈ range c.B, (BatchLimit.netDelta2 c.act c.dact (c.dl b) S.W S.U S.v (c.xs b) i *
        (1 / (c.B : ℝ) * c.act (BatchLimit.netH1 S.U (c.xs b) j))) := by
    rw [← sum_fin_range (c := c) (fun b => BatchLimit.netDelta2 c.act c.dact (c.dl b) S.W S.U S.v (c.xs b) i *
        (1 / (c.B : ℝ) * c.act (BatchLimit.netH1 S.U (c.xs b) j)))]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [← reW_dd S b i, ← reW_h1 S b j]
    rfl
  rw [h, gradW, Finset.sum_div, Finset.sum_div]
  refine Finset.sum_congr rfl fun b _ => ?_
  simp only [BatchLimit.netGradW]
  field_simp

lemma gradU_eq (i : Fin n) (j : Fin d) :
    (net c).vOuterW (AdamNet.State.W (toIR S)) (AdamNet.State.w (toIR S)) (some j) i / n =
      gradU c.act c.dact c.B c.xs c.dl S.W S.U S.v i j := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  have hB : (c.B : ℝ) ≠ 0 := Nat.cast_ne_zero.2 c.Bpos.ne'
  have h : (net c).vOuterW (AdamNet.State.W (toIR S)) (AdamNet.State.w (toIR S)) (some j) i =
      ∑ b ∈ range c.B, (c.dact (BatchLimit.netH1 S.U (c.xs b) i) *
        BatchLimit.netDx1 c.act c.dact (c.dl b) S.W S.U S.v (c.xs b) i * (c.xs b j / c.B)) := by
    rw [← sum_fin_range (c := c) (fun b => c.dact (BatchLimit.netH1 S.U (c.xs b) i) *
        BatchLimit.netDx1 c.act c.dact (c.dl b) S.W S.U S.v (c.xs b) i * (c.xs b j / c.B))]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [← congrFun (reW_d1 S b) i, ← reW_h1 S b i]
    rfl
  rw [h, gradU, Finset.sum_div, Finset.sum_div]
  refine Finset.sum_congr rfl fun b _ => ?_
  simp only [BatchLimit.netGradU]
  field_simp

lemma gradV_eq (i : Fin n) :
    (net c).vOuterW (AdamNet.State.W (toIR S)) (AdamNet.State.w (toIR S)) none i / n =
      gradV c.act c.B c.xs c.dl S.W S.U S.v i := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  have hB : (c.B : ℝ) ≠ 0 := Nat.cast_ne_zero.2 c.Bpos.ne'
  have h : (net c).vOuterW (AdamNet.State.W (toIR S)) (AdamNet.State.w (toIR S)) none i =
      ∑ b ∈ range c.B, (c.dl b (BatchLimit.netOut c.act S.W S.U S.v (c.xs b)) *
        c.act (BatchLimit.netH2 c.act S.W S.U (c.xs b) i) * (1 / (c.B : ℝ))) := by
    rw [← sum_fin_range (c := c) (fun b => c.dl b (BatchLimit.netOut c.act S.W S.U S.v (c.xs b)) *
        c.act (BatchLimit.netH2 c.act S.W S.U (c.xs b) i) * (1 / (c.B : ℝ)))]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [← momW_o S b, ← congrFun (reW_h2 S b) i]
    rfl
  rw [h, gradV, Finset.sum_div, Finset.sum_div]
  refine Finset.sum_congr rfl fun b _ => ?_
  simp only [BatchLimit.netGradV]
  field_simp

/-- One executed batch Adam step is one step of the IR. -/
theorem toIR_step (t : ℕ) : toIR (AdamBatch.step c S t) = (net c).step t (toIR S) := by
  refine congrArg₂ AdamNet.State.mk (funext fun k => ?_) (funext fun v => ?_)
  · have hg : (fun i j => (net c).mOuterW (AdamNet.State.W (toIR S)) (AdamNet.State.w (toIR S)) () i j /
        (n * Real.sqrt n)) = gradW c.act c.dact c.B c.xs c.dl S.W S.U S.v :=
      funext fun i => funext fun j => gradW_eq S i j
    show _ = matrixStep _ _ t (fun i j => (net c).mOuterW (AdamNet.State.W (toIR S)) (AdamNet.State.w (toIR S)) k i j /
        (n * Real.sqrt n)) _
    rw [hg]
    rfl
  · cases v with
    | none =>
      have hg : (fun (i : Fin n) (_ : Fin 1) => (net c).vOuterW (AdamNet.State.W (toIR S))
          (AdamNet.State.w (toIR S)) none i / n) = fun i _ => gradV c.act c.B c.xs c.dl S.W S.U S.v i :=
        funext fun i => funext fun _ => gradV_eq S i
      show _ = matrixStep _ _ t (fun (i : Fin n) (_ : Fin 1) => (net c).vOuterW (AdamNet.State.W (toIR S))
          (AdamNet.State.w (toIR S)) none i / n) _
      rw [hg]
      rfl
    | some j =>
      have hg : (fun (i : Fin n) (_ : Fin 1) => (net c).vOuterW (AdamNet.State.W (toIR S))
          (AdamNet.State.w (toIR S)) (some j) i / n) = fun i _ => gradU c.act c.dact c.B c.xs c.dl S.W S.U S.v i j :=
        funext fun i => funext fun _ => gradU_eq S i j
      show _ = matrixStep _ _ t (fun (i : Fin n) (_ : Fin 1) => (net c).vOuterW (AdamNet.State.W (toIR S))
          (AdamNet.State.w (toIR S)) (some j) i / n) _
      rw [hg]
      rfl

end Run


section Init

variable (T : ℕ) {n : ℕ}

/-- The network started from the IR's initial arrays: U's columns and v are the IR's vector inits, W is its matrix. -/
def initB (Ws : Idx ((net c).nMat T) n → ℝ) : AdamBatch.Net n d where
  U := fun i j => (net c).g0 T Ws (some j) i
  W := (net c).W0 T Ws ()
  v := fun i => (net c).g0 T Ws none i
  mU := 0
  wU := 0
  mW := 0
  wW := 0
  mv := 0
  wv := 0

lemma toIR_initB (Ws : Idx ((net c).nMat T) n → ℝ) :
    toIR (initB T Ws) = (net c).init ((net c).W0 T Ws) ((net c).g0 T Ws) :=
  congrArg₂ AdamNet.State.mk (funext fun _ => rfl) (funext fun v => by cases v <;> rfl)

/-- **The executed batch run from the IR's arrays is the IR's executed run**, at every step and width. -/
theorem run_toIR (Ws : Idx ((net c).nMat T) n → ℝ) :
    ∀ t, toIR (run c (initB T Ws) t) = (net c).exRun T Ws t
  | 0 => toIR_initB T Ws
  | t + 1 => by
      rw [AdamBatch.run, toIR_step, run_toIR Ws t]
      rfl

/-- The executed output on x_b after t steps is the IR's moment of the output instruction. -/
theorem netOut_run (Ws : Idx ((net c).nMat T) n → ℝ) (t : ℕ) (b : Fin c.B) :
    BatchLimit.netOut c.act (run c (initB T Ws) t).W (run c (initB T Ws) t).U (run c (initB T Ws) t).v (c.xs b) =
      (net c).momW ((net c).exRun T Ws t).W ((net c).exRun T Ws t).w (.o b) := by
  rw [← momW_o (run c (initB T Ws) t) b, run_toIR]

end Init


section Index

variable (T : ℕ)

/-- The vector parameter of init column k: U's column k, or v for k = d. -/
def vecOf (k : ℕ) : Vec d := if h : k < d then some ⟨k, h⟩ else none

lemma vecOf_inj {k k' : ℕ} (hk : k ≤ d) (hk' : k' ≤ d) (h : vecOf (d := d) k = vecOf k') : k = k' := by
  unfold vecOf at h
  by_cases h1 : k < d <;> by_cases h2 : k' < d <;> simp [h1, h2] at h
  · exact h
  · omega

lemma card_vec : Fintype.card (Vec d) = d + 1 := by simp [Vec]

/-- The number of labels is 5B. -/
def Tag.equiv (B : ℕ) : Tag B ≃ Fin 5 × Fin B where
  toFun := fun
    | .h1 b => (0, b)
    | .h2 b => (1, b)
    | .o b => (2, b)
    | .dd b => (3, b)
    | .d1 b => (4, b)
  invFun := fun x => match x with
    | (0, b) => .h1 b
    | (1, b) => .h2 b
    | (2, b) => .o b
    | (3, b) => .dd b
    | (4, b) => .d1 b
  left_inv := fun a => by cases a <;> rfl
  right_inv := fun x => by
    obtain ⟨k, b⟩ := x
    fin_cases k <;> rfl

lemma card_tag (B : ℕ) : Fintype.card (Tag B) = 5 * B := by
  rw [Fintype.card_congr (Tag.equiv B)]
  simp

lemma M_le : K c.B d T + 1 ≤ (net c).nMat T := by
  have h1 : (net c).nMat T = Fintype.card Unit + ((net c).K T) + 1 := rfl
  have h2 : (net c).K T = Fintype.card (Vec d) + (T + 1) * Fintype.card (Tag c.B) := rfl
  rw [h1, h2, card_vec, card_tag]
  unfold K
  simp only [Fintype.card_unit]
  nlinarith

/-- Index of the IR's array matrix used by the batch program's matrix w: W first, then the columns of U and v. -/
def ιv (w : ℕ) : ℕ := if w = 0 then 0 else if w ≤ d + 1 then 1 + (Fintype.equivFin (Vec d) (vecOf (w - 1))).val else w

lemma ιv_lt (w : Fin (K c.B d T + 1)) : ιv (d := d) w.val < (net c).nMat T := by
  have hM := M_le (c := c) T
  have hv : ((Fintype.equivFin (Vec d) (vecOf (w.val - 1))).val) < d + 1 :=
    (Fintype.equivFin (Vec d) (vecOf (w.val - 1))).isLt.trans_eq card_vec
  have h1 : (net c).nMat T = Fintype.card Unit + ((net c).K T) + 1 := rfl
  have h2 : (net c).K T = Fintype.card (Vec d) + (T + 1) * Fintype.card (Tag c.B) := rfl
  have := w.isLt
  unfold ιv
  split_ifs <;> omega

/-- The program's matrix w is the IR's array matrix ι w. -/
def ι (w : Fin (K c.B d T + 1)) : Fin ((net c).nMat T) := ⟨ιv (d := d) w.val, ιv_lt T w⟩

lemma ι_injective : Function.Injective (ι (c := c) T) := by
  intro w w' h
  have h := congrArg Fin.val h
  simp only [ι] at h
  have hv : ∀ x : ℕ, ((Fintype.equivFin (Vec d) (vecOf x)).val) < d + 1 := fun x =>
    (Fintype.equivFin (Vec d) (vecOf x)).isLt.trans_eq card_vec
  unfold ιv at h
  apply Fin.ext
  split_ifs at h with h1 h2 h3 h4 h5 h6 <;> first | omega | skip
  · have he : (Fintype.equivFin (Vec d) (vecOf (w.val - 1))) = (Fintype.equivFin (Vec d) (vecOf (w'.val - 1))) :=
      Fin.ext (by omega)
    have := vecOf_inj (by omega) (by omega) ((Fintype.equivFin _).injective he)
    omega
  all_goals (have := hv (w.val - 1); have := hv (w'.val - 1); omega)

lemma ι_zero : ι T (c := c) ⟨0, by omega⟩ = (net c).matIdx T () := by
  apply Fin.ext
  simp [ι, ιv, AdamNet.Net.matIdx]

lemma ι_fresh {k : ℕ} (hk : k ≤ d) (hk' : k + 1 < K c.B d T + 1) {v : Vec d} (hv : vecOf k = v) :
    ι T (c := c) ⟨k + 1, hk'⟩ = (net c).freshIdx T ((net c).vslot v) := by
  apply Fin.ext
  have := AdamNet.Net.vslot_lt_K (net := net c) T v
  simp only [ι, ιv, AdamNet.Net.freshIdx, Nat.add_sub_cancel, hv, Nat.succ_ne_zero, ite_false, show k + 1 ≤ d + 1 by omega,
    ite_true, min_eq_left this.le, Fintype.card_unit]
  rfl

end Index


section Res

variable (T : ℕ) {n : ℕ}

/-- The batch program's array read from the IR's array through ι. -/
def res (Ws : Idx ((net c).nMat T) n → ℝ) : Idx (K c.B d T + 1) n → ℝ := fun x => Ws (ι T x.1, x.2.1, x.2.2)

lemma blk_res (Ws : Idx ((net c).nMat T) n → ℝ) (w : Fin (K c.B d T + 1)) : blk (res T Ws) w = blk Ws (ι T w) := rfl

/-- The initial columns of the batch program's rows are the executed ops of the init matrices on the constant 1. -/
lemma aA_init (Ws : Idx (K c.B d T + 1) n → ℝ) {k : ℕ} (hk : k < d + 1) (i : Fin n) :
    aA c T Ws i k = Ops.linear (1 / Real.sqrt n) (blk Ws ⟨k + 1, by unfold K; omega⟩) (fun _ => 1) i := by
  have hK : k < K c.B d T := by unfold K; omega
  rw [aA_col c T Ws hK i]
  have hT : aTr d k = false := by unfold aTr; simp; omega
  have hM : aMat c.B d T k = ⟨k + 1, by unfold K; omega⟩ := Fin.ext (aMat_val_init hk)
  have hP : ∀ j : Fin n, phiRow c k (aA c T Ws j) (aZ c T Ws j) = 1 := fun j => by
    unfold phiRow
    simp only [show ¬(d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 0) by omega, show ¬(d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 2) by omega, ite_false]
  simp only [hT, hM, hP, Bool.false_eq_true, ite_false]

lemma init_res (Ws : Idx ((net c).nMat T) n → ℝ) : AdamBatch.init c T (res T Ws) = initB T Ws := by
  have hU : ∀ (j : Fin d) (i : Fin n), aA c T (res T Ws) i j = (net c).g0 T Ws (some j) i := fun j i => by
    rw [aA_init T _ (by omega : (j : ℕ) < d + 1), blk_res, ι_fresh T (c := c) j.is_lt.le (by unfold K; omega)
      (v := some j) (by simp [vecOf])]
    rfl
  have hv : ∀ i : Fin n, aA c T (res T Ws) i d = (net c).g0 T Ws none i := fun i => by
    rw [aA_init T _ (by omega : d < d + 1), blk_res, ι_fresh T (c := c) le_rfl (by unfold K; omega) (v := none)
      (by simp [vecOf])]
    rfl
  have hW : blk (res T Ws) 0 = (net c).W0 T Ws () := by
    rw [blk_res]
    exact congrArg (blk Ws) (ι_zero T)
  show (⟨_, _, _, _, _, _, _, _, _⟩ : AdamBatch.Net n d) = _
  simp only [initB, hW]
  congr 1
  · funext i j
    exact hU j i
  · funext i
    exact hv i

end Res


/-! ### Transport of convergence in probability along an injective matrix re-indexing -/

section Transport

variable {M₁ M₂ : ℕ} (ι₀ : Fin M₁ → Fin M₂) {n : ℕ}

/-- Read an M₁-family from an M₂-family through ι₀. -/
def resI (Ws : Idx M₂ n → ℝ) : Idx M₁ n → ℝ := fun x => Ws (ι₀ x.1, x.2.1, x.2.2)

lemma map_resI (hι : Function.Injective ι₀) : (matsLaw M₂ n).map (resI ι₀) = matsLaw M₁ n := by
  classical
  set j : Idx M₁ n → Idx M₂ n := fun x => (ι₀ x.1, x.2.1, x.2.2) with hj
  have hjinj : Function.Injective j := by
    intro x y h
    simp only [hj, Prod.mk.injEq] at h
    exact Prod.ext (hι h.1) (Prod.ext h.2.1 h.2.2)
  have hind : iIndepFun (fun (k : Idx M₂ n) (Ws : Idx M₂ n → ℝ) => Ws k) (matsLaw M₂ n) :=
    iIndepFun_pi (X := fun _ => id) (fun _ => aemeasurable_id)
  have hind' := hind.precomp hjinj
  have hmeas : ∀ i : Idx M₁ n, Measurable fun Ws : Idx M₂ n → ℝ => Ws (j i) := fun i => measurable_pi_apply _
  show (matsLaw M₂ n).map (fun (Ws : Idx M₂ n → ℝ) (x : Idx M₁ n) => Ws (j x)) = _
  rw [(iIndepFun_iff_map_fun_eq_pi_map (fun i => (hmeas i).aemeasurable)).1 hind']
  unfold matsLaw
  congr 1
  funext i
  exact (measurePreserving_eval (fun _ : Idx M₂ n => gaussianReal 0 1) (j i)).map_eq

lemma measurable_resI : Measurable (resI (n := n) ι₀) := Measurable.of_eval fun _ => measurable_pi_apply _

/-- A random variable of the M₁-family that reads the array through ι₀ has the limit of its M₂-family version. -/
lemma toConst_transport (hι : Function.Injective ι₀) {X₁ : InProb.RV M₁} {X₂ : InProb.RV M₂} {L : ℝ}
    (Ext : (n : ℕ) → (Idx M₁ n → ℝ) → Idx M₂ n → ℝ) (hExt : ∀ n, Measurable (Ext n))
    (hre : ∀ n Ws, resI ι₀ (Ext n Ws) = Ws) (hres : ∀ n (Ws : Idx M₂ n → ℝ), X₁ n (resI ι₀ Ws) = X₂ n Ws)
    (hX₂ : ∀ n, Measurable (X₂ n)) (h : InProb.ToConst X₂ L) : InProb.ToConst X₁ L := by
  have hX₁ : ∀ n Ws, X₁ n Ws = X₂ n (Ext n Ws) := fun n Ws => by rw [← hres, hre]
  have hm₁ : ∀ n, Measurable (X₁ n) := fun n => by
    have : X₁ n = fun Ws => X₂ n (Ext n Ws) := funext (hX₁ n)
    rw [this]
    exact (hX₂ n).comp (hExt n)
  intro ε hε
  refine (h ε hε).congr' (Eventually.of_forall fun n => ?_)
  have hS : MeasurableSet {Ws : Idx M₁ n → ℝ | ε ≤ |X₁ n Ws - L|} :=
    measurableSet_le measurable_const (((hm₁ n).sub measurable_const).abs)
  show matsLaw M₂ n {Ws | ε ≤ |X₂ n Ws - L|} = matsLaw M₁ n {Ws | ε ≤ |X₁ n Ws - L|}
  rw [← map_resI ι₀ hι, Measure.map_apply (measurable_resI ι₀) hS]
  congr 1
  ext Ws
  simp only [Set.mem_preimage, Set.mem_ofPred_eq, hres]

/-- A measurable section of the re-indexing: extend an M₁-family by 0 outside the image of ι₀. -/
lemma exists_ext (hι : Function.Injective ι₀) :
    ∃ Ext : (n : ℕ) → (Idx M₁ n → ℝ) → Idx M₂ n → ℝ, (∀ n, Measurable (Ext n)) ∧
      ∀ n Ws, resI ι₀ (Ext n Ws) = Ws := by
  classical
  refine ⟨fun n Ws x => if h : ∃ w, ι₀ w = x.1 then Ws (h.choose, x.2.1, x.2.2) else 0, fun n => ?_, fun n Ws => ?_⟩
  · refine measurable_pi_iff.2 fun x => ?_
    by_cases h : ∃ w, ι₀ w = x.1
    · simp only [h, dite_true]
      exact measurable_pi_apply _
    · simp only [h, dite_false]
      exact measurable_const
  · funext x
    have h : ∃ w, ι₀ w = ι₀ x.1 := ⟨x.1, rfl⟩
    simp only [resI, h, dite_true, hι h.choose_spec]

end Transport

section Final

variable {T : ℕ}

/-- **The executed output of the batch MLP after t ≤ T Adam steps converges in probability**, derived from
    `AdamNet.Net.mom_limit` applied to the encoding `net c`, to the IR's limit moment of the output instruction.
    Same executed sequence as `Programs.AdamBatch.Reg.adam_out_limit`. -/
theorem adam_out_limit_via_net (hc : Reg c) (hβ₁ : 0 ≤ c.β₁ ∧ c.β₁ < 1) {t b : ℕ} (ht : t ≤ T) (hb : b < c.B)
    (hmeas : ∀ n, Measurable fun Ws : Idx ((net c).nMat T) n → ℝ =>
      (net c).momW ((net c).exRun T Ws t).W ((net c).exRun T Ws t).w (.o ⟨b, hb⟩)) :
    InProb.ToConst (M := K c.B d T + 1) (fun _ Ws => BatchLimit.netOut c.act (run c (init c T Ws) t).W
        (run c (init c T Ws) t).U (run c (init c T Ws) t).v (c.xs b))
      ((net c).momR ((net c).mStar T ((net c).Ostar T)) t (.o ⟨b, hb⟩)) := by
  obtain ⟨Ext, hExt, hre⟩ := exists_ext (ι T (c := c)) (ι_injective T)
  refine toConst_transport (ι T (c := c)) (ι_injective T) Ext hExt hre (fun n Ws => ?_) hmeas
    (AdamNet.Net.mom_limit (net_reg hc hβ₁) net_wf ht (.o ⟨b, hb⟩))
  show BatchLimit.netOut c.act (run c (init c T (res T Ws)) t).W (run c (init c T (res T Ws)) t).U
    (run c (init c T (res T Ws)) t).v (c.xs b) = _
  rw [init_res]
  exact netOut_run T Ws t ⟨b, hb⟩

end Final

end TensorEngine.Programs.AdamBatch.AsNet
