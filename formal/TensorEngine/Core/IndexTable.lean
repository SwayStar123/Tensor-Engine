/- The index-table certificate (`index.table`, `tensor_engine/aten_lowering.py`'s reader of index-only ops): a valued
   term built only of op inputs and one-operand moves reads, at every output entry, the operand entry a table names
   (`Proofs/Core/IndexTable.lean`: `check_sound`); its labels are the output's, each on one torch axis. The table is
   torch's op evaluated on an injective encoding of its operands; the torch axes of the output and of each operand
   name their wire label (`_`: a singleton).

   Request: the valued term (`TermEvalApi`), then each wire label's extent, the output's torch axes, each op input's
   torch axes (`<k> (<label>|_ <size>)*`), and per output entry in row-major order `-` (a zero) or `<input> <offset>`
   (a row-major offset into that operand). Reply `1` (certified) or `0`. -/
import TensorEngine.Core.TermEvalApi

namespace TensorEngine.Core.IndexTable

open TensorEngine.Core.Term TensorEngine.Core.Protocol

/-- A tensor's torch axes: each one's wire label (`none`: a singleton) and size. -/
abbrev Axes := List (Option Nat × Nat)

def sizes (axes : Axes) : List Nat := axes.map (·.2)

def count (axes : Axes) : Nat := (sizes axes).foldl (· * ·) 1

/-- Row-major digits of offset `o` over `ss`. -/
def unflat (ss : List Nat) (o : Nat) : List Nat :=
  (ss.foldr (fun s (acc, r) => ((r % s) :: acc, r / s)) ([], o)).1

/-- The coordinate torch digits `xs` give each label (0 for a label no axis names). -/
def coordOf (axes : Axes) (xs : List Nat) : Coord := fun l =>
  (((axes.zip xs).find? fun (a, _) => a.1 == some l).map (·.2)).getD 0

/-- The labels of a tensor's non-singleton axes, in torch order. -/
def labelsOf (axes : Axes) : List Nat := axes.filterMap (·.1)

/-- A labelled axis spans its label's extent, a singleton one entry. -/
def fits (ext : Nat → Nat) (axes : Axes) : Bool := axes.all fun (a, s) => match a with
  | some l => ext l == s
  | none => s == 1

/-- Only op inputs and one-operand moves. -/
def indexOnly (t : Valued) : Bool := (List.range t.term.nodes.size).all fun n => match t.nd n with
  | .input .. | .move _ [_] => true
  | _ => false

/-- The input node and coordinate node `n` reads at `c` (`none`: a zero), descending at most `fuel` nodes. -/
def source (t : Valued) (ext : Nat → Nat) : Nat → Nat → Coord → Option (Nat × Coord)
  | 0, _, _ => none
  | fuel + 1, n, c => match t.nd n with
    | .input .. => some (n, c)
    | .move _ [(a, axes, act)] => (t.pull ext n a axes act c).bind (source t ext fuel a)
    | _ => none

/-- What entry `e` of the table reads on the inputs `ins`: the term reads, at output digits `xs`, the input node and
    coordinate `e` names, or a zero for `-`. -/
def entryOk (t : Valued) (ext : Nat → Nat) (out : Axes) (ins : List Axes) (xs : List Nat) :
    Option (Nat × Nat) → Bool
  | e => match source t ext (t.term.root + 1) t.term.root (coordOf out xs), e with
    | none, none => true
    | some (m, c), some (i, off) => match t.nd m with
      | .input j ls => j == i && ls == labelsOf (ins.getD i []) &&
          ls.map c == ls.map (coordOf (ins.getD i []) (unflat (sizes (ins.getD i [])) off))
      | _ => false
    | _, _ => false

/-- The term is index-only, its root's labels are the output's distinct labels, and at each label's extent `ext` it
    reads at every output entry what `table` names. -/
def check (t : Valued) (ext : Nat → Nat) (out : Axes) (ins : List Axes) (table : List (Option (Nat × Nat))) : Bool :=
  t.evaluable && indexOnly t && (labelsOf out).Nodup && (t.labelsOf t.term.root).isPerm (labelsOf out) &&
    fits ext out && ins.all (fits ext) && table.length == count out &&
    (List.range table.length).all fun o => entryOk t ext out ins (unflat (sizes out) o) (table.getD o none)

def axes : Parser Axes := do
  repeatP (do
    let a ← match ← token with
      | "_" => pure none
      | s => match s.toNat? with
        | some l => pure (some l)
        | none => throw s!"expected a label or _, got '{s}'"
    pure (a, ← nat)) (← nat)

def entry : Parser (Option (Nat × Nat)) := do
  match ← token with
  | "-" => pure none
  | s => match s.toNat? with
    | some i => pure (some (i, ← nat))
    | none => throw s!"expected an input or -, got '{s}'"

def run : Parser String := do
  let t ← Valued.parse
  let ext ← repeatP nat (← nat)
  let out ← axes
  let ins ← repeatP axes (← nat)
  let table ← repeatP entry (← nat)
  if !(← get).isEmpty then throw "trailing input"
  return if check t (fun l => ext.getD l 0) out ins table then "1" else "0"

end TensorEngine.Core.IndexTable
