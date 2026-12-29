/- The single-input rule chain from the loss. A failed edge cuts off only rows
   further upstream; other readers have no rule term (Tie.live). -/
import TensorEngine.Core.NetsorTermCompile

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

/-- Op `j`'s backward call's fields (`fieldsOf`), op and context parse, and a linear op has a factor. -/
def readsAt (c : Cert) (j : Nat) : Bool :=
  match fieldsOf c 0 ⟨j, "backward", [("channel", "shared")]⟩ with
  | .ok (g, f, _) => (Protocol.opInfo f).isOk && (Protocol.context f).isOk &&
      (Protocol.str g.fields "kind" "" != "linear" || g.factor.isSome)
  | .error _ => false

/-- The selected backward rule parses. For a matrix step, its gauge and sizes
    must also be readable on this axis. -/
def readsFrom (c : Cert) (j : Nat) (g : GOp) : Bool :=
  readsAt c j && (Protocol.str g.fields "kind" "" != "linear" || g.param.any fun q =>
    (gauge c g q).isOk && (size c g "pin").isOk && (size c g "pout").isOk)

/-- Reader `y`'s gradient row `d` into its input is its contribution from its output's row `dx`: an activation's VJP,
    a bias's pass-through or a square layer's transposed instruction. -/
def Prog.passes (p : Prog) (y : GOp) (d dx : Expr) : Bool :=
  let kind := Protocol.str y.fields "kind" ""
  kind == "act" && (Kernel.ofName (Protocol.str y.fields "fn" "")).isSome &&
      (match d with | .vjp _ dy _ => decide (dy = dx) | _ => false) ||
    kind == "bias" && decide (d = dx) ||
    kind == "linear" && (match y.param, d with
      | some q, .g j => p.params.contains q &&
          decide (p.instrs[j]? = some (Instr.mk (p.mats.idxOf q) true (p.params.idxOf q) dx false))
      | _, _ => false)

/-- The readout or its bias is the loss input. Verify the seed's scale in the
    original program, before zero-start columns are masked. -/
def Prog.tieAt (p : Prog) (c : Cert) (loss : GOp × Nat) (g : GOp) (d : Expr) : Bool :=
  (loss.1.out == g.out || loss.1.ins == [g.out] &&
    Protocol.str loss.1.fields "kind" "" == "bias" && readsAt c loss.2) &&
  Protocol.str g.fields "kind" "" == "linear" &&
  g.param.any (fun q => p.params.contains q && p.scale == p.params.idxOf q) &&
  decide (d = .mul (.c p.scale) .seed)

def Row.matches (name : String) (bw : Bool) (r : Row) : Bool := r.tensor == name && r.backward == bw

@[macro_inline] def Prog.findRow (p : Prog) : String → Bool → Option Row :=
  let n := p.rows.length
  let a := buckets Row.tensor n p.rows
  fun name bw => (a[bucket n name]?.getD []).find? (fun r => Row.matches name bw r)

/-- Extend only at the frontier of the already checked suffix. Since compilation
    orders producers before readers, a failed extension cannot be retried. -/
def Prog.tieStep (p : Prog) (c : Cert) (loss : GOp × Nat) (row : String → Option Expr)
    (op : GOp × Nat) (ts : List String) : List String :=
  let (g, j) := op
  match g.ins with
  | [t] =>
    let ok := (row t).any fun d =>
      match ts with
      | [] => p.tieAt c loss g d
      | u :: _ => u == g.out && (row u).any (p.passes g d)
    if ok && readsFrom c j g then t :: ts else ts
  | _ => ts

/-- All tensors reached by matched rules from the unique loss, in one reverse pass. -/
def Prog.tie (p : Prog) (c : Cert) : List String :=
  let ops := c.ops.zipIdx
  let rows := p.findRow
  if c.axis.toList.head? == some '$' then [] else
    match ops.find? (·.1.loss) with
    | none => []
    | some loss => ops.foldr (p.tieStep c loss (fun t => (rows t true).map Row.expr)) []

end TensorEngine.Core.Netsor
