/- Real semantics at a physical batch, position and growing coordinate.
   Use Valued.eval and vjpInput unmodified except on the two patterns
   which Valued.evaluable explicitly excludes. -/
import TensorEngine.Proofs.Core.AdamLinkTemplate
import TensorEngine.Proofs.Core.TermEval

noncomputable section

namespace TensorEngine.Core.AdamCompile.Link

open Term
open Programs.AdamNet.LocalHead (Template)

namespace Extra

/- The two missing instructions, only used after exact checking:
   • pow on a closed expression. No adjoint to either argument is needed
     (they depend only on coordinates, sizes and literal constants).
   • exp(where(mask,x,-∞) - stop(shift)). Use real zero placeholders
     for the holes and suppress both exp and its pullback there. The
     detached shift can then differ from the masked max, harmless by
     cancellation. We prove that cancellation, including in reverse. -/
def mask (t : Valued) (j : ℕ) : Option ℕ := do
  let .co _ "exp" [a] := t.nd j | none
  let .co _ "sub" [b,_] := t.nd a | none
  let .co _ "where" [p,_,m] := t.nd b | none
  let .masked := t.nd m | none
  return p

def restrict (t : Valued) (v : ℕ → Tensor ℝ) (j : ℕ) (f : Tensor ℝ) : Tensor ℝ :=
  match mask t j with
  | none => f
  | some p => fun c => if nonzero (v p c) then f c else 0

def step (t : Valued) (E : Env ℝ) (v : ℕ → Tensor ℝ) (j : ℕ) : Tensor ℝ :=
  match t.nd j with
  | .co _ "pow" [a,b] => fun c => v a c ^ v b c
  | _ => restrict t v j (t.step E v j)

def values (t : Valued) (E : Env ℝ) : ℕ → Tensor ℝ :=
  (List.range t.term.nodes.size).foldl
    (fun vs j k => if k = j then step t E vs j else vs k) (fun _ _ => 0)

def vjpInput (t : Valued) (E : Env ℝ) (dy : Tensor ℝ) (i : ℕ) (xs : List ℕ) : ℝ :=
  let v := values t E
  let seed := fun j => if j = t.term.root then dy else fun _ => 0
  let cs := (List.range t.term.nodes.size).foldr (fun j cs k =>
    (t.send E v j (restrict t v j (cs j))).foldl
      (fun g (a,f) => if a = k then fun c => g c + f c else g) (cs k)) seed
  (List.range t.term.nodes.size).foldl (fun acc n => match t.nd n with
    | .input j ls => if j = i then acc + cs n (Coord.put (fun _ => 0) ls xs) else acc
    | _ => acc) 0

end Extra

/-- All input entries and all cotangents, independently arbitrary. -/
structure Data where
  input : ℕ → List ℕ → ℝ
  dy : List ℕ → ℝ

/-- One growing row in the tensor, not just row zero of one example. -/
structure At (S : ℕ) where
  batches : ℕ
  rows : ℕ
  b : Fin batches
  i : Fin rows
  t : Fin S

variable {S : ℕ} (p : At S) (X : Data) (k : Kernel)

/-- Physical coordinate of a channel; score panels have layout B,Q,K,H. -/
def index (s : Shape) (t a : ℕ) : List ℕ :=
  match s with
  | .heads h d => [p.b,t,p.i.val*h+a/d,a%d]
  | .stream d => [p.b,t,p.i.val*d+a]
  | .scores h => [p.b,t,a/h,p.i.val*h+a%h]
  | .fixed _ => []

def slice (z : Slot) : ℝ :=
  let xs := index p (k.shape z.1) z.2.1 z.2.2
  match z.1 with
  | none => X.dy xs
  | some g => X.input g.toNat xs

/-- Includes the auxiliary copy and frequency labels, not declared features. -/
def ext : ℕ → ℕ :=
  let B := p.batches
  let n := p.rows
  let dims := match k with
    | .split h d => [B,S,n*(h*d),n*h,d]
    | .join h d => [B,S,n*h,d,n*(h*d)]
    | .expand h d g => [B,S,n*h,d,g,n*(h*g)]
    | .norm h d => [B,S,n*h,d]
    | .turn h m .. => [B,S,n*h,m+m,m]
    | .score h d => [B,S,n*h,d,S]
    | .causal h => [S,S,B,n*h]
    | .attend h d => [B,S,S,n*h,d]
  fun l => dims.getD l 0

/-- Each checked SSA has at most one nonliteral scalar leaf. -/
def env (ε τ : ℝ) : Env ℝ :=
  ⟨ext p k, X.input, fun _ _ => match k with | .score .. => τ | _ => ε, fun _ _ => 0⟩

def Kernel.extra : Kernel → Bool
  | .turn .. | .causal .. => true
  | _ => false

/-- The selected output or input VJP of the *parsed term*. -/
def run (ε τ : ℝ) (v : Valued) (e : Option Bool) (a : ℕ) : ℝ :=
  let E := env p X k ε τ
  let ls := v.labelsOf v.term.root
  let dy := fun c => X.dy (ls.map c)
  let xs := index p (k.shape e) p.t a
  match e with
  | none =>
    let c := Coord.put (fun _ => 0) ls xs
    if k.extra then Extra.values v E v.term.root c else v.eval E c
  | some g =>
    if k.extra then Extra.vjpInput v E dy g.toNat xs else v.vjpInput E dy g.toNat xs

def Agrees (name : ℕ → String) {ε : ℝ} (he : 0 < ε) (τ : ℝ) : Prop :=
  ∀ (e : Option Bool) (a : ℕ), a < (k.shape e).channels S →
    run p X k ε τ (k.wire name) e a = (k.form he τ e p.t a).value (slice p X k)

lemma oneSum (f : ℕ → ℝ) (n : ℕ) :
    (List.range n).foldl (fun s i => s + f i) 0 = ∑ j : Fin n, f j.val := by
  rw [foldl_add_range, zero_add, Fin.sum_univ_eq_sum_range]

lemma div_addr {d : ℕ} (hd : 0 < d) (i : ℕ) (c : Fin d) : (i*d+c.val)/d = i := by
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hd, Nat.div_eq_of_lt c.isLt, zero_add]

lemma mod_addr (i : ℕ) {d : ℕ} (c : Fin d) : (i*d+c.val)%d = c.val := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt c.isLt]

lemma pack_lt {i h a d : ℕ} (hi : i < h) (ha : a < d) : i*d+a < h*d := by
  calc
    _ < i*d+d := by omega
    _ = (i+1)*d := (Nat.succ_mul ..).symm
    _ ≤ _ := Nat.mul_le_mul_right _ hi

end TensorEngine.Core.AdamCompile.Link
