/- A derivation's solver data and its checker: the `solver` request carries what `tensor_engine/claims/solver_certificates.py`
   serialises and `answer` runs every checker of `Core/Solver.lean` on it. Soundness: `Proofs/Core/Solver.lean`.

   Lines (forms `i:q,i:q`, `-` empty; rationals `n` or `n/d`; a row is a bound then a form). A `solve` block holds one
   lexicographic solve: its certificate (`row`, `base`, `pin`, `frozen`, `loss`, `point`, `step <target> <dual>`,
   `infeasible`), `union <rows>`, its desiderata (`disj <row>*`), its uniqueness data (`lex` / `bound <form> <extra>
   <proof>`, a proof in prefix order `L <dual>`, `E <dual>`, `S <disjunction> <cases> <proof>*`; `pivots`,
   `gauge <pivot> <direction>`, `tradeoff <pivot> <partner> <point>`, `face <form> <dual>`) and its pruning (`before` /
   `after <row>*`, one line per desideratum, `prune duplicate|alternative|always|desideratum ...`) and its verdict data
   (`replaced <variables>`, `exact <row>*`, `completed <q>*`, `second <order> <point>` then its `slex <bound>` lines,
   `pinned <variable> <upper row> <lower row>`, `tie <variable> <other> <upper row> <lower row>`). A `search` block:
   its `row`s, `pin <i> <q>`, `obj`, `disj`, `result none|<q>*`, `tree` (prefix order, `L` or `S <group> <cases>`), then a
   `leaf` block of certificate lines per `L`. An `envelope min|max` block: `piece <q>*`, `sample <solve> <variable> <q>*`.
   A `fixed` block: `row`, `split`, `bounds`, `min <variable> <substituted> <row>*`, `solved <row index|-> <row>`,
   `ssplit`, a row being four forms. -/
import TensorEngine.Core.Verdicts
import TensorEngine.Rules.Parse

namespace TensorEngine.Core.SolverData

open TensorEngine.Solver TensorEngine.Rules

/-! ### Data -/

/-- One lexicographic solve of a derivation: its certificate (`lp`: its first `baseRowCount` rows the LP's, the pruning's
base; its first `unionRows` the union's base rows, the uniqueness data's; the rest the chosen alternatives of the union),
and the desiderata pruning. -/
structure Solve where
  lp : Certificate
  unionRows : Nat
  disjunctions : List (List Row)
  lex : List Bnd
  pivots : List Nat
  bounds : List Bnd
  gauge : List Gauge
  tradeoffs : List Tradeoff
  face : List Bound
  before : List PruningDesideratum
  after : List PruningDesideratum
  steps : List PruningStep
  verdicts : Verdicts

/-- Uniqueness is about the union's base rows of the certificate. -/
def Solve.unique (s : Solve) : Uniqueness :=
  { lp := { s.lp with rows := s.lp.rows.take s.unionRows }, disjunctions := s.disjunctions, lex := s.lex,
    pivots := s.pivots, bounds := s.bounds, gauge := s.gauge, tradeoffs := s.tradeoffs, face := s.face }

def Solve.trace (s : Solve) : PruningTrace := ⟨s.before, s.after, s.steps⟩

structure Bundle where
  solves : List Solve
  searches : List SearchCertificate
  envelopes : List EnvelopeRule
  fixed : Option FixedPoint

/-! ### Checking -/

/-- The rows the pruning trace is about. -/
def Solve.base (s : Solve) : List Row := s.lp.rows.take s.lp.baseRowCount

def Solve.accepts (s : Solve) : Bool :=
  decide (s.lp.baseRowCount ≤ s.unionRows) && decide (s.unionRows ≤ s.lp.rows.length) &&
    check s.lp && uniqueOk s.unique && pruningCheck s.base s.lp s.trace && verdictsOk s.unique s.verdicts

def Bundle.accepts (b : Bundle) : Bool :=
  b.solves.all Solve.accepts && b.searches.all searchCheck &&
    b.envelopes.all (envelopeOk (b.solves.map (·.unique.lp))) && b.fixed.all fixedPointCheck

/-- The first item a rejected bundle fails (documentary: `answer` replies it only where `accepts` is false). -/
def Bundle.diagnosis (b : Bundle) : String :=
  let solve := b.solves.zipIdx.findSome? fun (s, i) =>
    if !(decide (s.lp.baseRowCount ≤ s.unionRows) && decide (s.unionRows ≤ s.lp.rows.length)) then
      some s!"solve {i}: the base and union row counts are out of order"
    else if !check s.lp then some s!"solve {i}: the LP certificate is rejected"
    else if !uniqueOk s.unique then some s!"solve {i}: the uniqueness data is rejected"
    else if !pruningCheck s.base s.lp s.trace then some s!"solve {i}: the pruning trace is rejected"
    else if !verdictsOk s.unique s.verdicts then some s!"solve {i}: the verdict data is rejected"
    else none
  let search := b.searches.zipIdx.findSome? fun (s, i) =>
    if !searchCheck s then some s!"search {i} is rejected" else none
  let envelope := b.envelopes.zipIdx.findSome? fun (e, i) =>
    if !envelopeOk (b.solves.map (·.unique.lp)) e then some s!"envelope {i} is rejected" else none
  let fixed := b.fixed.bind fun f => if fixedPointCheck f then none else some "the fixed point is rejected"
  ((solve.orElse fun _ => search).orElse fun _ => envelope.orElse fun _ => fixed).getD "rejected"

/-- The counts, then each solve's verdicts (one per objective, in its order; solves separated by `;`). -/
def Bundle.counts (b : Bundle) : String :=
  let verdicts := ";".intercalate (b.solves.map fun s => ",".intercalate ((kinds s.unique s.verdicts).map (·.name)))
  s!"solves={b.solves.length} searches={b.searches.length} envelopes={b.envelopes.length} fixed={b.fixed.isSome.toNat} kinds={verdicts}"

/-! ### Parsing -/

abbrev TokenParser := StateT (List String) (Except String)

def rat (s : String) : Except String Rat :=
  (parseRat s).elim (throw s!"bad rational '{s}'") pure

def nat (s : String) : Except String Nat :=
  (parseNatChars s.toList).elim (throw s!"bad index '{s}'") pure

/-- `i:q,i:q` (`-`: empty). -/
def pairs (s : String) : Except String (List (Nat × Rat)) :=
  if s == "-" then pure [] else (s.splitOn ",").mapM fun item => match item.splitOn ":" with
    | [i, q] => do pure (← nat i, ← rat q)
    | _ => throw s!"bad entry '{item}'"

def nats (s : String) : Except String (List Nat) := if s == "-" then pure [] else (s.splitOn ",").mapM nat

/-- A bound and a form per row. -/
def rowsOf : List String → Except String (List Row)
  | [] => pure []
  | b :: f :: rest => do pure (⟨← pairs f, ← rat b⟩ :: (← rowsOf rest))
  | _ => throw "a row is a bound and a form"

/-- Four forms per row of the fixed point. -/
def frowsOf : List String → Except String (List FRow)
  | [] => pure []
  | f :: b :: r :: k :: rest => do pure (⟨← pairs f, ← pairs b, ← pairs r, ← pairs k⟩ :: (← frowsOf rest))
  | _ => throw "a fixed-point row is four forms"

/-- A 0/1 flag. -/
def flag (s : String) : Except String Bool :=
  if s == "0" then pure false else if s == "1" then pure true else throw s!"bad flag '{s}'"

/-- No line of `body` starts with a tag of `singles` twice (each is a value, not a list). -/
def distinct (singles : List String) (body : List (List String)) : Except String Unit :=
  let tags := (body.filterMap (·.head?)).filter singles.contains
  if tags.eraseDups.length == tags.length then pure () else throw "a repeated line that sets one value"

def tok : TokenParser String := do
  match ← get with
  | [] => throw "unexpected end of line"
  | t :: ts => set ts; pure t

def times {m : Type → Type} [Monad m] {α : Type} (p : m α) : Nat → m (List α)
  | 0 => pure []
  | k + 1 => do pure ((← p) :: (← times p k))

/-- A proof in prefix order; the fuel is the line's token count. -/
def proof : Nat → TokenParser Proof
  | 0 => throw "a proof deeper than its line"
  | fuel + 1 => do
    match ← tok with
    | "L" => pure (.leaf (← pairs (← tok)))
    | "E" => pure (.empty (← pairs (← tok)))
    | "S" => do
      let d ← nat (← tok)
      pure (.split d (← times (proof fuel) (← nat (← tok))))
    | t => throw s!"bad proof tag '{t}'"

/-- `<form> <extra> <proof>`; the fuel is the line's token count. -/
def bndP (fuel : Nat) : TokenParser Bnd := do
  let form ← pairs (← tok)
  let extra ← nats (← tok)
  pure ⟨form, extra, ← proof fuel⟩

def bnd (ts : List String) : Except String Bnd := do
  let (b, rest) ← (bndP (ts.length + 1)).run ts
  if !rest.isEmpty then throw "trailing tokens after a proof"
  pure b

/-- One certificate line, or `none` where the line is not one. -/
def certLine (c : Certificate) : List String → Except String (Option Certificate)
  | "row" :: ts => do pure (some { c with rows := c.rows ++ (← rowsOf ts) })
  | ["base", n] => do pure (some { c with baseRowCount := ← nat n })
  | ["pin", i] => do pure (some { c with pins := c.pins ++ [← nat i] })
  | ["frozen", is] => do pure (some { c with frozen := ← nats is })
  | ["loss", is] => do pure (some { c with loss := ← nats is })
  | "point" :: qs => do pure (some { c with point := ← qs.mapM rat })
  | ["step", t, d] => do pure (some { c with steps := c.steps ++ [⟨← nat t, ← pairs d⟩] })
  | ["infeasible", d] => do pure (some { c with infeasible := ← pairs d })
  | _ => pure none

def emptyLp : Certificate := ⟨[], [], 0, [], [], [], [], [], []⟩

def emptySolve : Solve := ⟨emptyLp, 0, [], [], [], [], [], [], [], [], [], [], {}⟩

/-- A pruning step's tokens. -/
def pruneStep : List String → Except String PruningStep
  | ["duplicate", p, r, k] => do pure (.duplicate (← nat p) (← nat r) (← nat k))
  | ["alternative", p, s, t, d] => do pure (.alternative (← nat p) (← nat s) (← nat t) (← pairs d))
  | ["always", p, t, d] => do pure (.always (← nat p) (← nat t) (← pairs d))
  | ["desideratum", p, s, ts, ds] => do
    pure (.desideratum (← nat p) (← nat s) (← nats ts) (← (ds.splitOn ";").mapM pairs))
  | _ => throw "bad pruning step"

def solveSingles : List String := ["base", "union", "frozen", "loss", "point", "infeasible", "pivots", "completed"]

def solveLine (s : Solve) (l : List String) : Except String Solve := do
  if let some lp ← certLine s.lp l then return { s with lp }
  match l with
  | ["union", n] => do pure { s with unionRows := ← nat n }
  | "disj" :: ts => do pure { s with disjunctions := s.disjunctions ++ [← rowsOf ts] }
  | "lex" :: ts => do pure { s with lex := s.lex ++ [← bnd ts] }
  | "bound" :: ts => do pure { s with bounds := s.bounds ++ [← bnd ts] }
  | ["pivots", ps] => do pure { s with pivots := ← nats ps }
  | ["gauge", p, d] => do
    let entries ← pairs d
    pure { s with gauge := s.gauge ++ [⟨← nat p, dense (entries.foldl (fun n e => max n (e.1 + 1)) 0) entries⟩] }
  | ["tradeoff", p, q, d] => do
    let entries ← pairs d
    pure { s with tradeoffs := s.tradeoffs ++ [⟨← nat p, ← nat q,
      dense (entries.foldl (fun n e => max n (e.1 + 1)) 0) entries⟩] }
  | ["face", f, d] => do pure { s with face := s.face ++ [⟨← pairs f, ← pairs d⟩] }
  | "before" :: ts => do pure { s with before := s.before ++ [← rowsOf ts] }
  | "after" :: ts => do pure { s with after := s.after ++ [← rowsOf ts] }
  | "prune" :: ts => do pure { s with steps := s.steps ++ [← pruneStep ts] }
  | ["replaced", vs] => do pure { s with verdicts.replaced := s.verdicts.replaced ++ [← nats vs] }
  | "exact" :: ts => do pure { s with verdicts.exact := s.verdicts.exact ++ [← rowsOf ts] }
  | "completed" :: qs => do pure { s with verdicts.completed := ← qs.mapM rat }
  | ["second", o, p] => do
    let entries ← pairs p
    pure { s with verdicts.seconds := s.verdicts.seconds ++
      [⟨← nats o, dense (entries.foldl (fun n e => max n (e.1 + 1)) 0) entries, []⟩] }
  | "slex" :: ts => do
    let some last := s.verdicts.seconds.getLast? | throw "a second-order bound before its order"
    let b ← bnd ts
    pure { s with verdicts.seconds := s.verdicts.seconds.dropLast ++ [{ last with lex := last.lex ++ [b] }] }
  | ["pinned", t, a, c] => do pure { s with verdicts.pinned := s.verdicts.pinned ++ [⟨← nat t, ← nat a, ← nat c⟩] }
  | ["tie", t, w, a, c] => do
    pure { s with verdicts.ties := s.verdicts.ties ++ [⟨← nat t, ← nat w, ← nat a, ← nat c⟩] }
  | t => throw s!"bad solve line {t.take 2}"

/-- A search under construction: the search's own fields, the prefix-order tree and the leaves so far. -/
structure SearchBuild where
  rows : List Row := []
  pinValues : List (Nat × Rat) := []
  objectives : List Nat := []
  disjunctions : List (List Row) := []
  result : Option (List Rat) := none
  tree : List String := []
  leaves : List Certificate := []

def leafTree : Nat → StateT (List String × List Certificate) (Except String) SearchTree
  | 0 => throw "a search tree deeper than its line"
  | fuel + 1 => do
    match ← get with
    | ("L" :: ts, c :: cs) => set (ts, cs); pure (.leaf c)
    | ("L" :: _, []) => throw "a leaf without its certificate"
    | ("S" :: g :: k :: ts, cs) =>
      set (ts, cs)
      pure (.split (← nats g) (← times (leafTree fuel) (← nat k)))
    | _ => throw "bad search tree"

def searchLine (b : SearchBuild) (l : List String) : Except String SearchBuild := do
  match l with
  | ["leaf"] => pure { b with leaves := b.leaves ++ [emptyLp] }
  | _ =>
    if let some c := b.leaves.getLast? then
      if let some c' ← certLine c l then return { b with leaves := b.leaves.dropLast ++ [c'] }
    match l with
    | "row" :: ts => do pure { b with rows := b.rows ++ (← rowsOf ts) }
    | ["pin", i, q] => do pure { b with pinValues := b.pinValues ++ [(← nat i, ← rat q)] }
    | ["obj", is] => do pure { b with objectives := ← nats is }
    | "disj" :: ts => do pure { b with disjunctions := b.disjunctions ++ [← rowsOf ts] }
    | ["result", "none"] => pure b
    | "result" :: qs => do pure { b with result := some (← qs.mapM rat) }
    | "tree" :: ts => pure { b with tree := ts }
    | t => throw s!"bad search line {t.take 2}"

/-- The lines after each `leaf` line, up to the next. -/
def leafBlocks (ls : List (List String)) : List (List (List String)) :=
  ls.foldl (fun acc l => if l == ["leaf"] then acc ++ [[]] else
    match acc.getLast? with | some g => acc.dropLast ++ [g ++ [l]] | none => acc) []

/-- A search block (its header line first): `result none` and an absent result both read as none. -/
def search (ls : List (List String)) : Except String SearchCertificate := do
  distinct ["obj", "result", "tree"] ls
  for leaf in leafBlocks ls do distinct solveSingles leaf
  let b ← ls.foldlM searchLine {}
  let (tree, left) ← (leafTree (b.tree.length + 1)).run (b.tree, b.leaves)
  if !left.1.isEmpty || !left.2.isEmpty then throw "a search tree that does not use its tokens and leaves exactly"
  pure ⟨b.rows, b.pinValues.map (·.1), b.pinValues, b.objectives, b.disjunctions, tree, b.result⟩

def envelopeLine (e : EnvelopeRule) (l : List String) : Except String EnvelopeRule := do
  match l with
  | "piece" :: qs => do pure { e with pieces := e.pieces ++ [← qs.mapM rat] }
  | "sample" :: c :: i :: qs => do pure { e with samples := e.samples ++ [(← nat c, ← nat i, ← qs.mapM rat)] }
  | t => throw s!"bad envelope line {t.take 2}"

def fixedSingles : List String := ["bounds"]

def fixedLine (c : FixedPoint) (l : List String) : Except String FixedPoint := do
  match l with
  | "row" :: ts => do pure { c with rows := c.rows ++ (← frowsOf ts) }
  | "split" :: ts => do pure { c with splits := c.splits ++ [← frowsOf ts] }
  | ["bounds", is] => do pure { c with bounds := ← nats is }
  | "min" :: v :: s :: ts => do pure { c with minima := c.minima ++ [⟨← nat v, ← frowsOf ts, ← flag s⟩] }
  | "solved" :: k :: ts => do
    let k ← if k == "-" then pure none else some <$> nat k
    match ← frowsOf ts with
    | [r] => pure { c with solvedRows := c.solvedRows ++ [(r, k)] }
    | _ => throw "a solved row is one row"
  | "ssplit" :: ts => do pure { c with solvedSplits := c.solvedSplits ++ [← frowsOf ts] }
  | t => throw s!"bad fixed-point line {t.take 2}"

def headers : List String := ["solve", "search", "envelope", "fixed"]

/-- The blocks of a request: each header line and the lines after it. -/
def blocks (ls : List (List String)) : Except String (List (List String × List (List String))) :=
  ls.foldlM (init := []) fun acc l =>
    if headers.contains (l.headD "") then pure (acc ++ [(l, [])])
    else match acc.getLast? with
      | some (h, body) => pure (acc.dropLast ++ [(h, body ++ [l])])
      | none => throw "a line before any block header"

def parse (text : String) : Except String Bundle := do
  let ls := ((text.splitOn "\n").map fun l => (l.splitOn " ").filter (!·.isEmpty)).filter (!·.isEmpty)
  let mut b : Bundle := ⟨[], [], [], none⟩
  for (header, body) in ← blocks ls do
    match header with
    | ["solve"] =>
      distinct solveSingles body
      b := { b with solves := b.solves ++ [← body.foldlM solveLine emptySolve] }
    | ["search"] => b := { b with searches := b.searches ++ [← search body] }
    | ["envelope", kind] =>
      if kind != "min" && kind != "max" then throw s!"bad envelope kind '{kind}'"
      b := { b with envelopes := b.envelopes ++ [← body.foldlM envelopeLine ⟨kind == "min", [], []⟩] }
    | ["fixed"] =>
      if b.fixed.isSome then throw "two fixed points"
      distinct fixedSingles body
      b := { b with fixed := some (← body.foldlM fixedLine ⟨[], [], [], [], [], [], []⟩) }
    | h => throw s!"bad block header {h}"
  pure b

/-- Every checker on every part of the derivation's data: `ok` and the counts, or the first rejected item. -/
def answer (text : String) : Except String String := do
  let b ← parse text
  if b.accepts then pure b.counts else throw b.diagnosis

end TensorEngine.Core.SolverData
