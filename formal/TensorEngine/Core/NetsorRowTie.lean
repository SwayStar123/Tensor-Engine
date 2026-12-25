/- The row tie's syntactic premises (O34), decided: `Prog.tie` (one readout the chain gradient rows sum through) and
   `readsFrom` (every backward call downstream of a tensor reads its fields). `Proofs/Core/NetsorRowTie.lean` proves
   that under both a chain row's rule form is its base constants' gauge forms (`bwdForm_eval`). -/
import TensorEngine.Core.NetsorTermCompile

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

/-- Op `j`'s backward call's fields (`fieldsOf`), op and context parse, and a linear op has a factor. -/
def readsAt (c : Cert) (j : Nat) : Bool :=
  match fieldsOf c 0 ⟨j, "backward", [("channel", "shared")]⟩ with
  | .ok (g, f, _) => (Protocol.opInfo f).isOk && (Protocol.context f).isOk &&
      (Protocol.str g.fields "kind" "" != "linear" ||
        g.factor.isSome && ((Protocol.opInfo f).toOption.bind (·.cotangentRms)).isNone)
  | .error _ => false

/-- The tensors one pass over the ops reaches from `t`: `t` and each op's output once it reads one of them. -/
def downFrom (c : Cert) (t : String) : List String :=
  c.ops.foldl (fun s g => if g.ins.any s.contains then s ++ [g.out] else s) [t]

/-- The axis is no unknown `$i` (the LP's rows read that key as the axis), and every op reading a tensor `downFrom`
    reaches reads (`readsAt`) and has its output reached (the set is closed under the ops, so it holds every tensor
    downstream of `t`). -/
def readsFrom (c : Cert) (t : String) : Bool :=
  let s := downFrom c t
  c.axis.toList.head? != some '$' && (List.range c.ops.length).all fun j =>
    (c.ops[j]?).all fun g => !g.ins.any s.contains || s.contains g.out && readsAt c j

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

/-- No op before `r` but op `k` reading `t` has a gradient row. -/
def Prog.alone (c : Cert) (p : Prog) (r k : Nat) (t : String) : Bool :=
  (List.range r).all fun j => j == k || c.ops[j]?.all fun z => z.ins != [t] || (p.rowOf z.out true).isNone

/-- Tensor `t`'s gradient row `d` (op `r` the readout, reading `t0`) is a sum, the readout's seed, or one reader's
    contribution (`Prog.passes`) with no other reader before the readout having a gradient row. -/
def Prog.synAt (c : Cert) (p : Prog) (r : Nat) (t0 t : String) (d : Expr) : Bool :=
  match d with
  | .add _ _ => true
  | _ => t == t0 && decide (d = .mul (.c p.scale) .seed) && p.alone c r r t ||
      t != t0 && (List.range r).any fun k => c.ops[k]?.any fun y => y.ins == [t] &&
        (p.rowOf y.out true).any (p.passes y d) && p.alone c r k t

/-- The row tie's premises at readout op `r`: it reads one row with a gradient row, through a linear layer whose base
    constant is the program's scale; the loss is it or a bias on it, and only biases without rows read it; each
    gradient row's tensor is an earlier op's output with a forward row (`Prog.synAt`); a single-input op with a gradient
    row passes one to a produced input; ops read earlier outputs; a linear op on a produced tensor has a gauge and both
    sizes. -/
def Prog.tieAt (c : Cert) (p : Prog) (r : Nat) : Bool :=
  match c.ops[r]? with
  | some g₀ => match g₀.ins, g₀.param with
    | [t0], some q₀ =>
      let kind := fun (g : GOp) => Protocol.str g.fields "kind" ""
      let layer := fun (g : GOp) (q : String) => (gauge c g q).isOk && (size c g "pin").isOk && (size c g "pout").isOk
      kind g₀ == "linear" && layer g₀ q₀ && p.params.contains q₀ && p.scale == p.params.idxOf q₀ &&
        (c.ops.filter (·.loss)).all (fun l => l.out == g₀.out || l.ins == [g₀.out]) &&
        (p.rowOf g₀.out false).isNone && (p.rowOf t0 false).isSome && (p.rowOf t0 true).isSome &&
        c.ops.all (fun x => x.ins != [g₀.out] || (p.rowOf x.out false).isNone && kind x == "bias") &&
        p.rows.all (fun row => !row.backward || (c.ops.take r).any (·.out == row.tensor) &&
          (p.rowOf row.tensor false).isSome && p.synAt c r t0 row.tensor row.expr) &&
        c.ops.all (fun y => match y.ins with
          | [t] => !produced c t || (p.rowOf y.out true).isNone || (p.rowOf t true).isSome
          | _ => true) &&
        c.ops.zipIdx.all (fun (gj : GOp × Nat) =>
          gj.1.ins.all fun u => !produced c u || (c.ops.take gj.2).any (·.out == u)) &&
        c.ops.all (fun y => kind y != "linear" || (match y.ins with | [t] => !produced c t | _ => true) ||
          y.param.any (layer y))
    | _, _ => false
  | none => false

/-- Some op is a readout `Prog.tieAt` holds at. -/
def Prog.tie (c : Cert) (p : Prog) : Bool := (List.range c.ops.length).any (p.tieAt c)

end TensorEngine.Core.Netsor
