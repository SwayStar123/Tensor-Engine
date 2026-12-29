/- Run from formal with `lake env lean ../tools/netsor_dag.lean`. -/
import TensorEngine.Core.NetsorLimit

open TensorEngine.Core.Netsor

-- Build and replay the shared prefixes of 48 successive RMS scalings.
private def stack {m : Type → Type} [Monad m] (e : Entries m) : m (List Row × List Nat) := do
  let base := Expr.mul (.c 0) (.v 0)
  let (_, rows, ids) ← (List.range 48).foldlM (fun (x, rows, ids) k => do
    let j ← e.emit (.moment (x.mul x))
    let y := x.mul (.map (.rsqrt 1 (by decide)) (.mom j))
    pure (y, Row.mk (toString k) false y :: rows, j :: ids)) (base, [], [])
  -- A newly allocated copy must still resolve to the first occurrence.
  let first ← e.emit (.moment ((base.mul base).init (fun _ => false)))
  pure (rows, first :: ids.reverse)

#guard
  match (stack Entries.build).run Draft.start with
  | .error _ => false
  | .ok ((rows, ids), d) =>
    let p : Prog := {instrs := d.ins.toList, rows}
    match (stack (Intern.replay p)).run d.token with
    | .error _ => false
    | .ok ((rs, js), t) =>
      ids == 0 :: List.range 48 && js == ids && d.ins.size == 48 &&
        Intern.equalRows t rs rows && !Intern.equalRows t rs rows.reverse &&
        !(Intern.contains t ⟨0,false,0,.mul (.mul (.c 0) (.v 0)) (.mul (.c 0) (.v 0)),false⟩)

-- Shared descendants below distinct parents must not expand into a tree.
#guard
  let e := (List.range 64).foldl (fun x _ => Expr.mul (.mul (.lit 2) x) (.mul (.lit 3) x)) (.v 0)
  let p : Prog := {vecs := ["v"]}
  let a := e.init p.zeroVec
  e.within 0 1 false && e.vjpFree && !e.fixed && e.homog 0 && (p.support 0 a).ae && decide (a = e)

-- Repeated use doubles the coefficient, not the size of the form.
#guard
  let p : Prog :=
    { params := ["v", "W"]
      instrs := (List.range 80).map fun i => ⟨i, false, 1, if i = 0 then .c 0 else .mul (.g (i-1)) (.g (i-1)), false⟩
      readout := .g 79 }
  let count := p.multiplicities
  count 0 == 2^79 + 1 && count 1 == 2^80 - 1 && count 2 == 0

-- A non-Gaussian VJP argument does not invalidate a rule-form chain.
#guard
  let d := Expr.vjp .relu (.mul (.c 0) .seed) (.act .tanh (.v 0))
  let p : Prog := {params := ["s"], vecs := ["v"], instrs := [⟨0,true,0,d,false⟩]}
  !p.bwdOk 0 && p.spine 0 && !p.homRow d
