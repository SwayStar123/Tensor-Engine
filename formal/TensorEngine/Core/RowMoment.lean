/- Row moments at init (`tensor_engine/row_moment.py`). A row is a tensor's entries over trailing feature dims at one
   position, m its mean square, K = E m² / (E m)² over the init draws. `bounds` gives each row a rational q with
   K ≤ q², from which a floored divisor's attenuation is attained: E[m / (m + eps)] ≥ min(1, E m / eps) / (q² + 1).
   Trusted: each row's kind is its op's law (as the node lines are the model's), and the kinds' moment laws
   (`Proofs/Core/RowMoment.lean`, `Laws`). Decided here: which draws are fresh and what a flip leaves fixed.
   Soundness: `Proofs/Core/RowMoment.lean`, `sound`. Lean core only. -/
import TensorEngine.Core.Dependence
import TensorEngine.Core.Protocol
import TensorEngine.Rules.Fields

namespace TensorEngine.Core.RowMoment

open Dependence

/-- How a row arises from earlier rows (indices into the row list). -/
inductive Kind where
  | zero                      -- exactly zero at init
  | draw                      -- the op's own Gaussian draw, iid over the row
  | linear (x : Nat)          -- a Gaussian draw, iid over the row, contracted with row `x`
  | radial (x : Nat)          -- row `x` times g(m) > 0 with m g(m)² nondecreasing and g nonincreasing
  | sum (terms : List Nat)    -- the sum of rows

structure Row where
  tensor : String
  kind : Kind

/-- `q` bounds (E m²)^½ / E m; flipping the draw `flip` negates the row. -/
structure Bound where
  q : Rat
  flip : Option String

/-- √3 ≤ 7/4: an iid Gaussian row of any size has K = 1 + 2/n ≤ 3. -/
def gauss : Rat := 7 / 4

def boundAt (done : List (Option Bound)) (i : Nat) : Option Bound := (done[i]?).join

def tensorAt (rows : List Row) (i : Nat) : Option String := (rows[i]?).map (·.tensor)

def isZero (zeros : List String) (rows : List Row) (i : Nat) : Bool :=
  (rows[i]?).any fun r => (match r.kind with | .zero => true | _ => false) && zeros.contains r.tensor

/-- Term `t` is odd in a draw that no other term depends on. -/
def write (a : Analysis) (rows : List Row) (done : List (Option Bound)) (terms : List Nat) (t : Nat) : Bool :=
  ((boundAt done t).bind (·.flip)).any fun p => a.draws.any fun (q, ts) => p == q &&
    terms.all fun u => u == t || (tensorAt rows u).any (!ts.contains ·)

/-- A node's own draw, fresh at this use. -/
def freshDraw (a : Analysis) (n : Node) : Option String :=
  n.param.filter fun p => n.draw && !n.zero && a.fresh n p

def step (ns : List Node) (a : Analysis) (zeros : List String) (rows : List Row) (done : List (Option Bound))
    (r : Row) : Option Bound := do
  let n ← ns.find? (·.out == r.tensor)
  if n.stream.isSome then none
  match r.kind with
  | .zero => none
  | .draw => (freshDraw a n).map fun p => ⟨gauss, some p⟩
  | .linear x =>
    let b ← boundAt done x
    let p ← freshDraw a n
    if (tensorAt rows x).any n.ins.contains then some ⟨gauss * b.q, some p⟩ else none
  | .radial x =>
    let b ← boundAt done x
    if (tensorAt rows x).any n.ins.contains then some b else none
  | .sum terms =>
    let live := terms.filter (!isZero zeros rows ·)
    if !(live.eraseDups.length == live.length && terms.all fun t => (tensorAt rows t).any n.ins.contains) then none
    let c ← live.find? fun c => live.all fun t => t == c || write a rows done live t
    let b ← boundAt done c
    let qs ← (live.filter (· != c)).mapM fun t => (boundAt done t).map (3 * ·.q)
    some ⟨qs.foldl max b.q, none⟩

/-- Each row's bound; a row reads only earlier rows. -/
def bounds (ns : List Node) (cs : List Carry) (zeros : List String) (rows : List Row) : List (Option Bound) :=
  let a := analyse ns cs
  rows.foldl (fun done r => done ++ [step ns a zeros rows done r]) []

open Protocol

def kind : Parser Kind := do
  match ← token with
  | "zero" => pure .zero
  | "draw" => pure .draw
  | "linear" => .linear <$> nat
  | "radial" => .radial <$> nat
  | "sum" => .sum <$> boundedList nat
  | t => throw s!"unknown row kind {t}"

/-- `moment-row <tensor> <kind>` and `moment-ask <row>` lines; the answer is one `<num> <den>` or `_` per `ask`. -/
def answer (ns : List Node) (cs : List Carry) (zeros : List String) (lines : List String) : Except String String := do
  let (rows, asks) ← lines.foldlM (fun (rows, asks) l => do
    match tokens l with
    | "moment-row" :: t :: rest =>
      let (k, left) ← kind.run rest
      if !left.isEmpty then throw "trailing input in a row"
      pure (rows ++ [Row.mk (← Rules.Protocol.pctDecode t) k], asks)
    | ["moment-ask", i] => match i.toNat? with
      | some i => pure (rows, asks ++ [i])
      | none => throw "moment-ask: expected a row index"
    | _ => throw s!"unknown row-moment line {l}") (([] : List Row), ([] : List Nat))
  let done := bounds ns cs zeros rows
  pure ("\n".intercalate (asks.map fun i => match boundAt done i with
    | some b => s!"{b.q.num} {b.q.den}"
    | none => "_"))

end TensorEngine.Core.RowMoment
