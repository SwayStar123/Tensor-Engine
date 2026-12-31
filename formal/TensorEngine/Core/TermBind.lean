/- Each op's term checked against its executed kernel by a differential the core runs (`tensor_engine/term_witness.py`
   writes the certificate's `wit` lines; `vtBinding`, `progBinding`).

   Soundness statement. An op's valued term (`vt`) is bound when, at its witness: every label holds extent ≥ 2, a
   label on a dim the dim's one extent (distinct dims distinct extents) and a fixed label its literal; `Valued.eval`
   (`Core/TermEval`, Float) equals the executed output and `Valued.vjp` at the witnessed cotangent equals each input's
   and the parameter's witnessed gradient (one with no autograd path: exactly zero), each entry within
   `tol · max(m, tiny)`, `m` the largest witnessed magnitude of that tensor; the output, cotangent, every gradient
   with a path and every input and parameter the term reads are nonzero and not constant; each factor leaf equals the
   op line's fused literal (`adUse`, `adFactor`). Its scalar program (`prog`, read as a valued term by `ofProgram`)
   is bound under the same comparison, its extents (checked as the term's) and context leaves those of the `vt` nodes
   it shares (`pm`), its input floors holding of the witnessed inputs, and no max (whose key visibility is no value).
   This is a finite differential at one point (class 2): not a proof that the term is the kernel. Free witness data
   the core does not tie: the values of buffer and table leaves and of draws (a term reading one is bound relative to
   those values), and `prog`'s labelling. Residual: the witnessed values are Python's torch run (trace faithfulness),
   compared in floats. `tol` = 10⁻¹²: float64 round-off at these extents is ~10⁻¹⁶ of the scale (largest seen on
   llama-dense and the model zoo: 6·10⁻¹⁶). -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.TermBind

open Cert Term

def tol : Float := 1e-12
def tiny : Float := 2.2250738585072014e-308     -- the least positive normal double

/-- One op's witness: each tensor flat, row-major over its node's labels in wire order. -/
structure Witness where
  ve : List Nat                       -- each `vt` label's extent
  vl : List (Nat × Array Float)       -- (node, value) of `vt` context leaves
  pe : List Nat                       -- each `prog` label's extent
  pm : List (Option Nat)              -- per `prog` node, the `vt` node of the same term node
  xs : List (Option (Array Float))    -- each input (none: no term node reads it)
  w : Option (Array Float)
  y : Array Float
  dy : Array Float
  dxs : List (Array Float)
  dw : Option (Array Float)
  du : List Bool                      -- per input, then the parameter: no autograd path to it

/-- A float as its IEEE-754 binary64 bit pattern, 16 upper-case hex digits. -/
def hexFloat (s : String) : Except String Float := do
  if s.length != 16 then throw s!"a float of {s.length} hex digits"
  match Core.Protocol.hexNat s.toUTF8 0 16 with
  | some n => pure (Float.ofBits (UInt64.ofNat n))
  | none => throw s!"a malformed float {s}"

def tensor (s : String) : Except String (Array Float) :=
  if s == "-" then pure #[] else (·.toArray) <$> (s.splitOn ",").mapM hexFloat

def items (s : String) : List String := if s == "-" then [] else s.splitOn ";"

def optTensor (s : String) : Except String (Option (Array Float)) :=
  if s == "_" then pure none else some <$> tensor s

def natOf (s : String) : Except String Nat := Core.Protocol.nat.run' [s]

/-- A `wit` line's fields (`term_witness.line`), every one required. -/
def Witness.parse (fields : List String) : Except String Witness := do
  let f := Rules.Protocol.parseFields fields
  let get := fun k => match f.lookup k with
    | some v => pure v
    | none => throw s!"no {k} field"
  pure { ve := ← (items (← get "ve")).mapM natOf,
         vl := ← (items (← get "vl")).mapM fun p => match p.splitOn ":" with
           | [n, v] => do pure (← natOf n, ← tensor v)
           | _ => throw "a malformed leaf",
         pe := ← (items (← get "pe")).mapM natOf,
         pm := ← (items (← get "pm")).mapM fun n => if n == "_" then pure none else some <$> natOf n,
         xs := ← (items (← get "x")).mapM optTensor, w := ← optTensor (← get "w"), y := ← tensor (← get "y"),
         dy := ← tensor (← get "dy"), dxs := ← (items (← get "dx")).mapM tensor, dw := ← optTensor (← get "dw"),
         du := ← (items (← get "du")).mapM fun b => match b with
           | "0" => pure false
           | "1" => pure true
           | _ => throw "a malformed du flag" }

/-- A `wit` line's witness, or the emitter's reason it has none (`why`). -/
def Witness.read (fields : List String) : Except String Witness :=
  match (Rules.Protocol.parseFields fields).lookup "why" with
  | some why => .error s!"no witness: {(Rules.Protocol.pctDecode why).toOption.getD why}"
  | none => (Witness.parse fields).mapError (s!"a malformed witness: {·}")

/-- Whether the witness has the shape the op line gives: an input and a gradient per input, a parameter and its
    gradient exactly where the op has one, a path flag per source. -/
def Witness.fits (w : Witness) (g : GOp) : Bool :=
  w.xs.length == g.encs.length && w.dxs.length == w.xs.length && w.w.isSome == g.param.isSome &&
    w.dw.isSome == g.param.isSome && w.du.length == w.xs.length + (if g.param.isSome then 1 else 0)

/-- Each entry of `got` within `tol · max(m, tiny)` of `want`'s (NaN never is). -/
def close (got want : Array Float) : Bool :=
  let m := want.foldl (fun m v => if v.abs > m then v.abs else m) tiny
  got.size == want.size && (got.zip want).all fun (g, v) => (g - v).abs ≤ tol * m

def anyNonzero (a : Array Float) : Bool := a.any (· != 0)

/-- Two entries differ. -/
def varies (a : Array Float) : Bool := (a[0]?).any fun v => a.any (· != v)

/-- Why the extents break the labels' own: a label on a dim at another extent than another label on it, or at the
    extent of another dim's label, or a fixed label at another extent than its literal. -/
def extentFault (t : Valued) (ext : Nat → Nat) : Option String := Id.run do
  let ls := List.range t.term.labels.size
  for l in ls do
    match (t.term.labels.getD l default).extent with
    | .lit n => if (ext l : Int) != n then return some s!"a fixed label of extent {n} witnessed at {ext l}"
    | .dim d =>
      for m in ls do
        match (t.term.labels.getD m default).extent with
        | .dim e => if (d == e) != (ext l == ext m) then return some "its extents do not tell its dims apart"
        | _ => pure ()
    | _ => pure ()
  return none

/-- A fraction `a` or `a/b`. -/
def ratOf (s : String) : Option Rat :=
  match s.splitOn "/" with
  | [a] => a.toInt?.map fun n => (n : Rat)
  | [a, b] => do let n ← a.toInt?; let d ← b.toNat?; if d == 0 then none else some (mkRat n d)
  | _ => none

/-- Why a factor leaf of `t` is not the op line's fused literal (`adUse` with a parameter, else `adFactor`). -/
def factorFault (g : GOp) (t : Valued) (leaf : Nat → Option (Array Float)) : Option String :=
  let key := if g.param.isSome then "adUse" else "adFactor"
  let factors := t.suppliedNodes.filter fun n => t.val n matches .factor
  if factors.isEmpty then none
  else match ratOf (Rules.Protocol.str g.fields key "-") with
    | none => some "a factor leaf the certificate does not bind"
    | some q => if factors.all fun n => (leaf n).any fun v => close v #[(ofRat q : Float)] then none
      else some "a factor leaf not the op's fused literal"

/-- What one projection's evaluation reads of a witness: its label extents and context leaves by node. -/
structure Point where
  ext : List Nat
  leaf : Nat → Option (Array Float)

/-- Why `t` at the witness differs from the kernel, none where every value is `close` and none is degenerate. -/
def mismatch (t : Valued) (w : Witness) (p : Point) : Option String := Id.run do
  if !t.evaluable then return some t.refusal
  if p.ext.length != t.term.labels.size then return some "an extent per label"
  let ext := fun l => p.ext.getD l 0
  let nodes := List.range t.term.nodes.size
  if nodes.any fun n => (t.labelsOf n).any (ext · < 2) then return some "a label of extent below 2"
  let size := fun n => (box ext (t.labelsOf n)).length
  let data := fun n => match t.nd n, t.val n with
    | .input i _, _ => w.xs.getD i none
    | _, .param => w.w
    | _, _ => p.leaf n
  if (t.inputNodes ++ t.suppliedNodes ++ t.drawNodes).any fun n => (data n).all (·.size != size n) then
    return some "a witnessed tensor not over its node's box"
  if w.y.size != size t.term.root || w.dy.size != w.y.size then return some "a witnessed output not over its box"
  if t.inputNodes.any fun n => match t.nd n with
      | .input i _ => w.xs.length ≤ i
      | _ => false then
    return some "an input node of no op input"
  let params := nodes.filter fun n => t.val n matches .param
  if !anyNonzero w.y || !anyNonzero w.dy || (t.inputNodes ++ params).any (fun n => !(data n).any varies) then
    return some "a degenerate witness"
  let read := fun n xs => ((data n).getD #[]).getD (flat ext (t.labelsOf n) xs) 0
  let inputNode := fun i => t.inputNodes.find? fun n => match t.nd n with
    | .input j _ => j == i
    | _ => false
  let env : Env Float := ⟨ext, fun i => (inputNode i).elim (fun _ => 0) read, read, read⟩
  let store := t.tabulate ext
  let load := t.lookup ext
  let vs := t.valuesWith env #[] store load
  if !close (vs.getD t.term.root #[]) w.y then return some "its output differs from its kernel's"
  let cs := t.cotangentsWith env #[] store load (load t.term.root w.dy)
  let table := fun n => store n (load n (cs.getD n #[]))
  -- a source with an autograd path has a nonzero gradient; one without, exactly zero
  let gradient := fun (k : Nat) (got want : Array Float) =>
    if w.du.getD k true then want.all (· == 0) && got.all (· == 0) else anyNonzero want && close got want
  for (dx, i) in w.dxs.zipIdx do
    if !gradient i ((inputNode i).elim (dx.map fun _ => 0) table) dx then
      return some s!"its input {i}'s gradient differs from its kernel's"
  match w.dw with
  | some dw =>
    if params.any (size · != dw.size) then return some "a parameter leaf not over the parameter's box"
    let got := params.foldl (fun acc n => (acc.zip (table n)).map fun (a, b) => a + b) (dw.map fun _ => 0)
    if !gradient w.dxs.length got dw then return some "its parameter's gradient differs from its kernel's"
  | none => if !params.isEmpty then return some "a parameter leaf with no witnessed parameter"
  return none

/-- A scalar program as a valued term over `count` labels: its covered instructions, each the `Term` node it computes
    (`ScalarTerm.Op`), its root its last node; the instruction it does not cover otherwise. -/
def ofProgram (p : Scalar.Program) (count : Nat) : Except String Valued := do
  let label : Label := { sort := .feature, base := 0, scale := 0, extent := .lit 0 }
  let nodes : List (Node × Val) ← p.nodes.zipIdx.mapM fun (nd, i) => do
    let ls := p.labels.getD i []
    let a := nd.args.headD 0
    match nd.op with
    | .input k _ => pure (.input k ls, .none)
    | .param .. => pure (.leaf ls, .param)
    | .const q => pure (.leaf ls, .lit q)
    | .epsilon => pure (.leaf ls, .lit (1 / 2 ^ 52))     -- float64's: the witness runs in float64
    | .leaf .. => pure (.leaf ls, .buffer)
    | .draw => pure (.draw ls, .none)
    | .co fn => pure (.co ls fn nd.args, .none)
    | .sharedMul => pure (.co ls "mul" nd.args, .none)
    | .ein => pure (.ein ls nd.args, .none)
    | .stop => pure (.stop ls a, .none)
    | .red how axes _ _ 1 _ => match how with
      | "sum" => pure (.red ls axes a true, .how .sum)
      | "mean" => pure (.red ls axes a false, .how .mean)
      | "max" => pure (.red ls axes a false, .how .max)
      | _ => throw s!"not evaluable: red {how}"
    | .relation op i j 0 0 => match op with
      | "=" => pure (.pred ls .other, .pred (.bin .eq (.coord i) (.coord j)))
      | "<=" => pure (.pred ls .other, .pred (.bin .le (.coord i) (.coord j)))
      | _ => throw s!"not evaluable: rel {op}"
    | _ => throw "not evaluable: an instruction with no value data"
  if nodes.isEmpty then throw "not evaluable: no node"
  pure ⟨⟨Array.replicate count label, (nodes.map (·.1)).toArray, nodes.length - 1, []⟩, (nodes.map (·.2)).toArray⟩

/-- Whether input value `v` is within range `r` (a floor, a ceiling, integer bounds). -/
def within (r : Scalar.Range) (v : Float) : Bool :=
  (!r.sign.pos || v > 0) && (!r.sign.nn || v ≥ 0) && (!r.sign.np || v ≤ 0) &&
    r.bounds.all fun (a, b) => Float.ofInt a ≤ v && v ≤ Float.ofInt b

/-- Why its program's floors or key visibility are not bound by the witness, none where they are. -/
def unboundFacts (p : Scalar.Program) (w : Witness) : Option String :=
  if p.nodes.any fun nd => nd.op matches .red "max" .. then some "its key visibility (a max) is no value"
  else if p.nodes.any fun nd => match nd.op with
      | .input k r => !((w.xs.getD k none).getD #[]).all (within r)
      | _ => false then some "an input floor the witnessed input breaks"
  else none

/-- Each op's witness by index (`wit` lines among the bound ones; `emit` puts them in a derivation's first solve), or
    why it has none. -/
def witnesses (c : Cert) : Array (Except String Witness) :=
  c.graph.foldl (fun acc l => match (l.splitOn " ").filter (!·.isEmpty) with
    | "wit" :: i :: fs => match i.toNat? with
      | some k => match acc[k]? with
        | some (.error "no witness") => acc.set! k (Witness.read fs)
        | some _ => acc.set! k (.error "two witnesses")
        | none => acc
      | none => acc
    | _ => acc) (Array.replicate c.ops.length (.error "no witness"))

/-- Its valued term (`vt`), none without one. -/
def vtTerm (g : GOp) : Option (Except String Valued) :=
  match Rules.Protocol.str g.fields "vt" "-" with
  | "-" => none
  | s => some do
    match Core.Protocol.tokens (← Rules.Protocol.pctDecode s) with
    | "term" :: ts => match Valued.parseDims.run ts with
      | .ok ((t, _), []) => pure t
      | _ => throw "a malformed valued term"
    | _ => throw "a malformed valued term"

/-- The witness of op `i` with a term, fitting its op line, and its term. -/
def witnessed (g : GOp) (i : Nat) (ws : Array (Except String Witness)) : Except String (Valued × Witness) := do
  let t ← (vtTerm g).getD (.error "no valued term")
  let w ← ws.getD i (.error "no witness")
  if !w.fits g then throw "a witness not of its op's inputs and parameter"
  pure (t, w)

/-- The `vt` context leaf of node `n`. -/
def vtLeaf (w : Witness) (n : Nat) : Option (Array Float) := (w.vl.find? (·.1 == n)).map (·.2)

/-- Per op with a valued term (`vt`): none where its witness binds it, else why not. -/
def vtBinding (c : Cert) : List (Nat × Option String) :=
  let ws := witnesses c
  c.ops.zipIdx.filterMap fun (g, i) => (vtTerm g).map fun _ => (i, match witnessed g i ws with
    | .error e => some e
    | .ok (t, w) => (extentFault t (w.ve.getD · 0)).orElse fun _ =>
      (factorFault g t (vtLeaf w)).orElse fun _ => mismatch t w ⟨w.ve, vtLeaf w⟩)

/-- Why the program's extents are not those of the `vt` nodes it shares (`pm`): the same labels' extents, or the same
    box where one holds a packed label. -/
def sharedFault (p : Scalar.Program) (t : Valued) (w : Witness) : Option String :=
  if w.pm.length != p.nodes.length then some "not a shared node per program node"
  else if (w.pm.zipIdx.all fun (m, n) => m.all fun m =>
      let a := (p.labels.getD n []).map (w.pe.getD · 0)
      let b := (t.labelsOf m).map (w.ve.getD · 0)
      if a.length == b.length then a == b else a.foldl (· * ·) 1 == b.foldl (· * ·) 1) then none
  else some "its program's extents are not its term's"

/-- Per op with a scalar program (`prog`): none where its witness binds it, else why not. -/
def progBinding (c : Cert) : List (Nat × Option String) :=
  let ws := witnesses c
  c.ops.zipIdx.filterMap fun (g, i) => g.program.map fun (p, _) => (i, match witnessed g i ws with
    | .error e => some e
    | .ok (t, w) => (unboundFacts p w).orElse fun _ => (extentFault t (w.ve.getD · 0)).orElse fun _ =>
      (sharedFault p t w).orElse fun _ =>
      let leaf := fun n => (w.pm.getD n none).bind (vtLeaf w)
      match ofProgram p w.pe.length with
      | .error e => some e
      | .ok q => (factorFault g t (vtLeaf w)).orElse fun _ => mismatch q w ⟨w.pe, leaf⟩)

/-- What a witness binds of an op: its output, inputs and their encodings, kind and the term and program it checks. -/
def bindKey (g : GOp) : String × List String × List String × String × Option String × String :=
  (g.out, g.ins, g.encs, Rules.Protocol.str g.fields "kind" "", g.prog, Rules.Protocol.str g.fields "vt" "-")

/-- `c` reading `first`'s witnesses where it has none of its own and the same ops as far as a witness binds them
    (`bindKey`; the solves of one derivation differ in their axis's sizes only): a derivation's witnesses are emitted
    once, in its first solve. A shared witness ties each term to its kernel at the witness's extents only; nothing of
    the later solve's sizes (`vd`, its axis's fields), which no witness reads. -/
def sharing (c : Cert) (first : Option Cert) : Cert :=
  let wits := fun (d : Cert) => d.graph.filter (·.startsWith "wit ")
  match first with
  | some d => if wits c == [] && c.ops.map bindKey == d.ops.map bindKey then { c with graph := c.graph ++ wits d }
    else c
  | none => c

/-- The `term-bind` request's reply for its last solve (solves separated as in `Chain.answer`, the first's witnesses
    shared: `sharing`): a line per bound projection, `vt|prog <op> ok` or its reason. -/
def answer (text : String) : Except String String := do
  let blocks := text.splitOn "\nsolve\n"
  let c ← Cert.parse (blocks.getLastD "")
  let first ← if blocks.length > 1 then some <$> Cert.parse (blocks.headD "") else pure none
  let c := sharing c first
  let line := fun (key : String) ((i, r) : Nat × Option String) => s!"{key} {i} {r.getD "ok"}"
  pure ("\n".intercalate ((vtBinding c).map (line "vt") ++ (progBinding c).map (line "prog")))

end TensorEngine.Core.TermBind
