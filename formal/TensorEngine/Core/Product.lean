/- The contraction forward product law at init (`assumptions.CONTRACT_FORWARD_PRODUCT_LAW`), decided from the bound
   graph: no operand is read at a grown size, and every op reached from exactly one operand (its producer closure,
   never through a stream's carry; ops reached from both are the common input) whose parameter is unknown at init uses
   a draw that is fresh for its input (`Dependence.Analysis.fresh`) and that the other operand does not read.
   Trusted: the bound graph and the per-op `unknown` flag, "this op's parameter value is known" being `unknown = false`
   (a zero or constant parameter has no draw to be independent of); skipping such an op is safe because
   `Analysis.draws` requires every use of a draw to be a nonzero draw. A two-input, parameter-free, summing op is
   recognised by shape: the statement is generic over two operands, so any such op may be decided.
   Soundness: Proofs/Core/Product.lean. Lean core only. -/
import TensorEngine.Core.Dependence

namespace TensorEngine.Core.Product

open Dependence

structure Op where
  node : Node
  unknown : Bool                -- its parameter's value is unknown at init: a draw, a traced law or a pretrained value

/-- The tensors `t` is computed from: `t`, and the inputs of the op producing any of them. None where the sweep has not
    settled (never a partial set). -/
def producers (ns : List Node) (t : String) : Option (List String) :=
  let rec sweep : Nat → List String → List String
    | 0, ts => ts
    | fuel + 1, ts =>
      let next := ns.foldl (fun acc n => if acc.contains n.out then n.ins.foldl (·.insert ·) acc else acc) ts
      if next.length == ts.length then ts else sweep fuel next
  let ts := sweep (ns.length + 1) [t]
  if ts.contains t && ns.all fun n => !ts.contains n.out || n.ins.all ts.contains then some ts else none

/-- `u` reads `other` as well as its input: its draw must leave both unchanged. -/
def reading (u : Node) (other : String) : Node := { u with ins := u.ins ++ [other] }

/-- `o` is no op of unknown parameter reached from `mine` alone, or its draw is fresh and `other` is clear of it. -/
def sideOk (a : Analysis) (mine theirs : List String) (other : String) (o : Op) : Bool :=
  !o.unknown || o.node.param.isNone || !mine.contains o.node.out || theirs.contains o.node.out ||
    o.node.param.any fun p => a.fresh (reading o.node other) p

/-- Op `j` reads its two operands' product law. -/
def decideAt (ops : List Op) (a : Analysis) (j : Nat) : Bool :=
  (ops[j]?).any fun o => match o.node.ins with
    | [x, y] =>
      a.valid && o.node.param.isNone && !o.node.sums.isEmpty && a.grown.any (fun ts => !ts.contains x && !ts.contains y) &&
        match producers (ops.map (·.node)) x, producers (ops.map (·.node)) y with
        | some px, some py => ops.all fun m => sideOk a px py y m && sideOk a py px x m
        | _, _ => false
    | _ => false

/-- Per op, whether the core decides its product law. -/
def decide (ops : List Op) (cs : List Carry) : List Bool :=
  let a := analyse (ops.map (·.node)) cs
  (List.range ops.length).map (decideAt ops a)

/-- A stronger test for an unconditional product moment: one cone uses only fixed graph inputs, fresh
    parameters and its own noise. Exclude carries (the producer sweep stops at the block boundary), shared
    ops (possibly random) and either operand grown from zero. -/
def isolated (ops : List Op) (cs : List Carry) (fixed : List String) (x y : String) : Bool :=
  let ns := ops.map (·.node)
  let a := analyse ns cs
  match producers ns x, producers ns y with
  | some px, some py =>
    a.grown.any (fun ts => !ts.contains x && !ts.contains y) &&
    cs.all (fun c => !px.contains c.start && !py.contains c.start) &&
    px.all (fun t => fixed.contains t || ns.any (·.out == t)) &&
    ops.all fun m => !px.contains m.node.out ||
      (!py.contains m.node.out && sideOk a px py y m &&
        ops.all fun n => !py.contains n.node.out || m.node.param.isNone || m.node.param != n.node.param)
  | _, _ => false

end TensorEngine.Core.Product
