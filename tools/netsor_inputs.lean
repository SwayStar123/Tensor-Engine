/- Float boundary probe for tests/test_derivation_certificate.py. Run the fixed vector terms,
   the projected column and the first square instruction of the checked init program.
   Stdin: target, positions, input dimension, width, input, table and square draw (PrimCheck bits), input name,
   followed on the next line by the certificate. -/
import PrimCheck.Parse
import TensorEngine.Core.NetsorTermCompile

open TensorEngine TensorEngine.Core TensorEngine.Core.Netsor TensorEngine.Core.Term PrimCheck

-- Physical count two at the stationary position, width at the feature.
private def labs : Array Label :=
  #[{sort := .position, base := 2, scale := 1, extent := .lit 2},
    {sort := .feature, base := 0, scale := 2, extent := .dim "d"}]

private def reduce (ls over : List Nat) : Valued :=
  ⟨⟨labs, #[.input 0 [0,1], .co [0,1] "sq" [0], .red ls over 1 false], 2, []⟩,
    #[.none, .none, .how .mean]⟩

#guard (reduce [] [0,1]).evaluable && !localReductions (reduce [] [0,1])
#guard (reduce [0] [1]).evaluable && localReductions (reduce [0] [1])

-- The free factor's normalization is additional to its scalar.
#guard
  let check := fun fs =>
    (Cert.gop (["out=x", "zero=0", "factor=free"] ++ fs)).toOption.any representedFactor
  check ["factorBase=1", "factorNorm=0"] && !check ["factorBase=1", "factorNorm=1"] &&
    !check ["factorNorm=0"]

-- Either a shared draw or an emitted fixed row violates separation, even on its own.
#guard
  match Cert.parse "", Cert.gop ["out=x", "zero=0", "pname=U"] with
  | .ok c, .ok g =>
    let cut : Cut := ⟨[g], c, none⟩
    cut.separate {params := ["Z"]} && !cut.separate {vecs := ["U"]} &&
      !cut.separate {rows := [⟨"x", false, .lit 0⟩]}
  | _, _ => false

private def run (text target : String) : Parser (List Float) := do
  let c ← liftM (Cert.parse text)
  let p ← liftM (compile c)
  let some (.g j) := p.atInit.rowOf target false | throw "no forward G-var"
  let some instr := p.atInit.instrs[j]? | throw "missing instruction"
  let .mul (.c k) (.v v) := instr.input | throw "expected a scaled column"
  let some q := p.vecs[v]? | throw "missing vector"
  let cut := inputCut c
  let some op := cut.body.ops.find? (·.param == some q) | throw "missing projection"
  unless projected cut.body p op && p.params[k]? == some q && j < p.forward &&
      !instr.tr && !instr.mom && p.mats == [target] && instr.mat == 0 &&
      p.params[instr.scale]? == some target do throw "unexpected tape"
  let positions ← nat
  let d ← nat
  let n ← nat
  let raw ← matrix positions d
  let table ← matrix n d
  let square ← matrix n n
  let domains := domainTable c
  let mut x := raw
  let mut name ← token
  for g in cut.fixed do
    let some t := termOf g | throw "missing term"
    let ax := roles c g ((widthAxis c).getD "") t
    let some l := oneOf ax .fixed (t.labelsOf t.term.root) | throw "expected a fixed vector"
    unless g.param.isNone && g.ins == [name] do throw "expected an unparameterized chain"
    let some a := (List.range t.term.nodes.size).find? (fun r =>
      match t.nd r with | .input .. => true | _ => false) | throw "missing input"
    let some f := oneOf ax .fixed (t.labelsOf a) | throw "expected a fixed feature"
    let some r := (t.labelsOf a).find? (fun i => (labelOf t.term i).sort == .position) |
      throw "missing position"
    let some len := positionSize domains.read g t r | throw "unchecked position band"
    unless len == positions do throw "unexpected position band"
    let prior := x
    let env : Core.Term.Env Float := {
      ext := fun i => if i = r then len else if ax i == some .fixed then d else 1
      input := fun _ xs =>
        let u := xs.getD ((t.labelsOf a).idxOf r) 0
        let v := xs.getD ((t.labelsOf a).idxOf f) 0
        if h : u < positions ∧ v < d then prior ⟨u,h.1⟩ ⟨v,h.2⟩ else 0/0
      leaf := fun i _ => if t.val i == .factor then 1 else 0/0
      draw := fun _ _ => 0 }
    name := g.out
    let y := t.eval env
    x := fun u i => y (fun m => if m = l then i else if m = r then u else 0)
  unless source cut.body op == some name do throw "wrong input direction"
  let z := fun u =>
    let norm := Float.sqrt (Ops.dot d (x u) (x u))
    Ops.linear norm (fun i r => table i r / norm) (x u)
  let h := fun u => Ops.linear (1 / Float.sqrt (Float.ofNat n)) square (z u)
  return flatten x ++ flatten z ++ flatten h

def main : IO Unit := do
  let stdin ← IO.getStdin
  let bits := (← stdin.getLine).trimAsciiEnd.toString
  let text := (← stdin.readToEnd).trimAsciiEnd.toString
  IO.println (evalLine (run text) bits)
