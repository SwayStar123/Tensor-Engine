/- Each op's term bound to its executed kernel by a differential the core runs (`tensor_engine/term_witness.py` writes
   the certificate's `wit` lines). Per op with a term, a witness holds its kernel's inputs, parameter, output and
   gradients (forward and `torch.autograd.grad` at a seeded cotangent, float64) at one seeded point at small extents,
   with each projection's label extents and context leaves (factor, buffers, tables, draws). The core evaluates the
   op's valued term (`vt`) and its scalar program (`prog`, read as a valued term by `ofProgram`) with `Core/TermEval`
   on Float there and compares every value.

   What `bound` means: every label a node holds has extent ≥ 2; `Valued.eval` of the wire term at the witness equals
   the witnessed output and `Valued.vjp` at the witnessed cotangent equals each input's witnessed gradient (an input no
   node reads: zero) and the parameter's (the sum over its leaves), each entry within `tol · (1 + m)`, `m` the largest
   witnessed magnitude of that tensor; for `prog` also each input floor holds of the witnessed input and it has no max
   (whose key visibility is no value).
   What it does not mean: a finite differential at one point and small extents (class 2, "bound by a differential"),
   not a proof that the term is the kernel: a term may agree there and differ elsewhere or at the model's own extents.
   `prog`'s labelling (feature labels, per-input axes) is not a value and is not bound. Residual: the witnessed values
   are what Python's torch run produced (trace faithfulness: the run executes the op's kernel), and floats, not reals.
   `tol` = 10⁻¹²: float64 round-off of a different summation order at these extents is ~10⁻¹⁶ of the scale (the largest
   seen on llama-dense and the model zoo: 6·10⁻¹⁶), so a changed constant or a swapped input, an O(1) relative change,
   is far outside it. -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.TermBind

open Cert Term

def tol : Float := 1e-12

/-- One op's witness: each tensor flat, row-major over its node's labels in wire order. -/
structure Witness where
  ve : List Nat                       -- each `vt` label's extent
  vl : List (Nat × Array Float)       -- (node, value) of `vt` context leaves
  pe : List Nat                       -- each `prog` label's extent
  pl : List (Nat × Array Float)       -- (node, value) of `prog` context leaves
  xs : List (Option (Array Float))    -- each input (none: no term node reads it)
  w : Option (Array Float)
  y : Array Float
  dy : Array Float
  dxs : List (Array Float)
  dw : Option (Array Float)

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

def pairs (s : String) : Except String (List (Nat × Array Float)) :=
  (items s).mapM fun p => match p.splitOn ":" with
    | [n, v] => do pure (← Core.Protocol.nat.run' [n], ← tensor v)
    | _ => throw "a malformed leaf"

def extents (s : String) : Except String (List Nat) := (items s).mapM fun n => Core.Protocol.nat.run' [n]

/-- A `wit` line's fields (`term_witness.line`). -/
def Witness.parse (fields : List String) : Except String Witness := do
  let f := Rules.Protocol.parseFields fields
  let get := fun k => Rules.Protocol.str f k "-"
  pure { ve := ← extents (get "ve"), vl := ← pairs (get "vl"), pe := ← extents (get "pe"), pl := ← pairs (get "pl"),
         xs := ← (items (get "x")).mapM optTensor, w := ← optTensor (get "w"), y := ← tensor (get "y"),
         dy := ← tensor (get "dy"), dxs := ← (items (get "dx")).mapM tensor, dw := ← optTensor (get "dw") }

/-- A `wit` line's witness, or the emitter's reason it has none (`why`). -/
def Witness.read (fields : List String) : Except String Witness :=
  match (Rules.Protocol.parseFields fields).lookup "why" with
  | some why => .error s!"no witness: {(Rules.Protocol.pctDecode why).toOption.getD why}"
  | none => (Witness.parse fields).mapError (s!"a malformed witness: {·}")

/-- Each entry of `got` within `tol · (1 + m)` of `want`'s (NaN never is). -/
def close (got want : Array Float) : Bool :=
  let m := want.foldl (fun m v => if v.abs > m then v.abs else m) 0
  got.size == want.size && (got.zip want).all fun (g, v) => (g - v).abs ≤ tol * (1 + m)

/-- What one projection's evaluation reads of a witness: its label extents and context leaves. -/
structure Point where
  ext : List Nat
  leaves : List (Nat × Array Float)

/-- Why `t` at the witness differs from the kernel, none where every value is `close`. -/
def mismatch (t : Valued) (w : Witness) (p : Point) : Option String := Id.run do
  if !t.evaluable then return some t.refusal
  if p.ext.length != t.term.labels.size then return some "an extent per label"
  let ext := fun l => p.ext.getD l 0
  let nodes := List.range t.term.nodes.size
  if nodes.any fun n => (t.labelsOf n).any (ext · < 2) then return some "a label of extent below 2"
  let size := fun n => (box ext (t.labelsOf n)).length
  let leaf := fun n => match t.val n with
    | .param => w.w
    | _ => (p.leaves.find? (·.1 == n)).map (·.2)
  let inputOf := fun n => match t.nd n with
    | .input i _ => (w.xs.getD i none)
    | _ => none
  let data := fun n => if (t.nd n) matches .input .. then inputOf n else leaf n
  if (t.inputNodes ++ t.suppliedNodes ++ t.drawNodes).any fun n => (data n).all (·.size != size n) then
    return some "a witnessed tensor not over its node's box"
  if w.y.size != size t.term.root || w.dy.size != w.y.size then return some "a witnessed output not over its box"
  if w.dxs.length != w.xs.length || t.inputNodes.any fun n => match t.nd n with
      | .input i _ => w.xs.length ≤ i
      | _ => false then
    return some "not a gradient per input"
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
  for (dx, i) in w.dxs.zipIdx do
    let got := (inputNode i).elim (dx.map fun _ => 0) table
    if !close got dx then return some s!"its input {i}'s gradient differs from its kernel's"
  let params := nodes.filter fun n => t.val n matches .param
  match w.dw with
  | some dw =>
    if params.any (size · != dw.size) then return some "a parameter leaf not over the parameter's box"
    let got := params.foldl (fun acc n => (acc.zip (table n)).map fun (a, b) => a + b) (dw.map fun _ => 0)
    if !close got dw then return some "its parameter's gradient differs from its kernel's"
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

/-- Each op's witness by index (`wit` lines among the bound ones), or why it has none. -/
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

/-- Per op with a valued term (`vt`): none where its witness binds it, else why not. -/
def vtBinding (c : Cert) : List (Nat × Option String) :=
  let ws := witnesses c
  c.ops.zipIdx.filterMap fun (g, i) => (vtTerm g).map fun t => (i, match t, ws.getD i (.error "no witness") with
    | .error e, _ | _, .error e => some e
    | .ok t, .ok w => mismatch t w ⟨w.ve, w.vl⟩)

/-- Per op with a scalar program (`prog`): none where its witness binds it, else why not. -/
def progBinding (c : Cert) : List (Nat × Option String) :=
  let ws := witnesses c
  c.ops.zipIdx.filterMap fun (g, i) => g.program.map fun (p, _) => (i, match ws.getD i (.error "no witness") with
    | .error e => some e
    | .ok w => match ofProgram p w.pe.length with
      | .error e => some e
      | .ok t => (unboundFacts p w).orElse fun _ => mismatch t w ⟨w.pe, w.pl⟩)

/-- The `term-bind` request's reply: a line per bound projection, `vt|prog <op> ok` or its reason. -/
def answer (text : String) : Except String String := do
  let c ← Cert.parse text
  let line := fun (key : String) ((i, r) : Nat × Option String) => s!"{key} {i} {r.getD "ok"}"
  pure ("\n".intercalate ((vtBinding c).map (line "vt") ++ (progBinding c).map (line "prog")))

end TensorEngine.Core.TermBind
