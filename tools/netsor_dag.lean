/- Run from formal with `lake env lean ../tools/netsor_dag.lean`. -/
import TensorEngine.Core.NetsorLimit

open TensorEngine.Core.Netsor

-- Build and replay the shared prefixes of 48 successive RMS scalings.
private def stack {m : Type → Type} [Monad m] (e : Entries m) : m (List Row × List Nat × Bool) := do
  let base := Expr.mul (.c 0) (.v 0)
  let (_, rows, ids, ok) ← (List.range 48).foldlM (fun (x, rows, ids, ok) k => do
    let j ← e.emit (.moment (x.mul x))
    let pos ← e.positive (.mom j)
    let y := x.mul (.map (.rsqrt 1 (by decide)) (.mom j))
    pure (y, Row.mk (toString k) false y :: rows, j :: ids, ok && pos)) (base, [], [], true)
  -- A newly allocated copy must still resolve to the first occurrence.
  let first ← e.emit (.moment ((base.mul base).init (fun _ => false)))
  -- Pointwise inverse roots read successively longer row expressions, not moment leaves.
  let (_, good) ← (List.range 96).foldlM (fun (x, good) _ => do
    let sq := Expr.mul x x
    let pos ← e.positive sq
    let bad ← e.positive (.mul x (.lit 3))
    pure (x.mul (.map (.rsqrt 1 (by decide)) sq), good && pos && !bad)) (base, ok)
  pure (rows, first :: ids.reverse, good)

#guard
  match (stack Entries.build).run Draft.start with
  | .error _ => false
  | .ok ((rows, ids, ok), d) =>
    let p : Prog := {instrs := d.ins.toList, rows}
    match (stack (Intern.replay p)).run d.token with
    | .error _ => false
    | .ok ((rs, js, good), t) =>
      ok && good && ids == 0 :: List.range 48 && js == ids && d.ins.size == 48 &&
        Intern.equalRows t rs rows && !Intern.equalRows t rs rows.reverse &&
        !(Intern.contains t ⟨0,false,0,.mul (.mul (.c 0) (.v 0)) (.mul (.c 0) (.v 0)),false⟩)

-- A failed reference check must not survive the append that brings it into scope.
#guard
  let (v, s) := Intern.positive Intern.empty (.mom 0)
  let t := Intern.push s (.moment (.lit 1)) rfl
  !v.val && (Intern.positive t (.mom 0)).1.val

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

-- Every unary map exposes a longer shared prefix at the next finite port.
#guard
  let (_, ws) := (List.range 512).foldl (fun (es, ws) i =>
    let ys := es.map (Ctx.Point.sigmoid.apply)
    (ys, (toString i, Port.band ys) :: ws)) (#[Expr.mom 0, .mom 1], [])
  scalarPorts ws && !scalarPorts (("bad", .band #[.v 0]) :: ws)

open TensorEngine.Rules TensorEngine.Core

-- The actual two sweeps and replay, with a chain of finite activations in one valued term.
private def finiteChain (m : Nat) : Except String Bool := do
  -- Label, unprojected size binding, projected size.
  let row := ("f 0 2 d n", "n~width:1~None~width:1~None", "width:1")
  let band := ("f 2 1 i 2", "1", "1")
  let endpoint := fun (d : String) => (s!"f 0 1 d {d}", s!"{d}~1~None~1~None", "1")
  let projection := fun (i : Nat) (u v : String) (a b : String × String × String) (extra : String) =>
    let (src, x, r) := a
    let (dst, y, s) := b
    let vt := s!"term 2 {src} {dst} 0 3 in 0 1 0 leaf 2 1 0 ein 1 1 2 0 1 2 1 1 x 0 1 y 1 3 _ p _"
    s!"op {i} in={u} out={v} pname={v} law=gaussian factorBase=1 vp=- vd={x};{y} vt={Protocol.pctEncode vt} " ++
      s!"pin={r} pout={s} outsize={s} insizes={r} infeat={r} vs={x}|{y}|{y}|-|{x}|{x} {extra}"
  let maps := String.intercalate " " ((List.range m).map fun i => s!"co 1 0 tanh 1 {i}")
  let vals := String.intercalate " " (List.replicate (m+1) "_")
  let vt := s!"term 1 {band.1} 0 {m+1} in 0 1 0 {maps} {m} 1 1 k 0 1 k 0 {m+1} {vals}"
  let text := String.intercalate "\n" [
    "axis width", "counts 1 1 1 1 0", "point 0 -1 0 -1",
    "var 0 sigma a", "var 1 sigma b", "var 2 sigma d", "var 3 sigma e",
    projection 0 "x" "a" (endpoint "x") row "enc=one_hot",
    projection 1 "a" "b" row band "",
    s!"op 2 in=b out=c factorBase=1 vp=- vd=1 vs=-|-|1|-|1|1 insizes=1 infeat=1 outsize=1 vt={Protocol.pctEncode vt}",
    projection 3 "c" "d" band row "",
    projection 4 "d" "e" row (endpoint "y") "loss=1 lossLaw=value lossDim=1"]
  let c ← Cert.parse text
  -- The sequence has no projection on the op counts, only on the physical graph extent.
  let ray := (text.replace "axis width" "axis ray seq:1,width:1").replace "=width:1" "=ray:1"
  let mixed ← Cert.parse (ray.replace "counts 1 1" "counts 1 seq:1")
  let p ← compile c
  let .error why := compile mixed | return false
  pure (why.startsWith "sequence" &&
    p.forward == 2 && p.instrs.length == 4 && p.instrs.all Instr.mom && (p.rowOf "a" true).isSome)

#guard (finiteChain 128).toOption == some true

-- Many disjoint vector blocks, also replayed in reverse order.
private def blockChain {m : Type → Type} [Monad m] (e : Entries m) (ids : List Nat) : m (List Nat) :=
  ids.mapM fun i => e.block (toString i) "" 3

#guard
  let ids := List.range 256
  match (blockChain Entries.build ids).run Draft.start with
  | .error _ => false
  | .ok (slots, d) =>
    let p := d.finish 0 .seed []
    match (blockChain (Intern.replay p) ids.reverse).run d.token with
    | .error _ => false
    | .ok (back, _) => back == slots.reverse && slots == ids.map (3 * ·) &&
      (((Entries.build.block "0" "" 4).run d).toOption.isNone) &&
      ((Entries.lookup p).block "0" "" 4).toOption.isNone

-- Distinct roots reuse the same sum. Each fresh column is valid, while
-- repeating one from the shared subtree must still reject the gate.
#guard
  let col := fun i => Expr.mul (.c 0) (.v i)
  let x := (List.range 256).foldl (fun x i => .add x (col i)) (.g 0)
  let gate := fun i => Expr.vjp .tanh (.mul (.c 0) .seed) (.add x (col i))
  let rows := (List.range 512).map fun i => (Row.mk (toString i) true (gate i), Support.unknown)
  let flags := (CotScan.annotate 1 512 1 (fun _ => false) rows).map Prod.snd
  flags == List.replicate 256 false ++ List.replicate 256 true
