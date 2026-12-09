/- A derivation certificate's checker (`tensor_engine/certificate.py` emits it;
   `docs/research/derivation_certificates.md`).

   A certificate is one lexicographic LP solve of a derivation (`Core/Lp.lean`'s `Certificate`), the rule calls its rows
   came from (in the rulecheck protocol's fields, `Rules/Fields.lean`, with the LP's unknowns as `$i` keys next to the
   solve's axis), one justification per row, the stated premises and, per claim, the premises its reading rests on.

   A row is justified when its justification checks: a term in the bounded variable's channel (own or emitted) or a
   `require_le` of one of the named calls, replayed through the rule model (`Rules/Model.lean`) under the linearity
   guard (`Core/Linear.lean`, on the branches the call takes), equals it, and every premise of every claim those
   branches read is stated; a recipe bound `x ≤ 0`; a declared desideratum; a stated premise. Unjustified rows are
   masked (replaced by `0 ≤ 0`). Coefficient `k` (the target of step `k`) is certified when `check` accepts the
   masked LP restricted to step `k` and the steps it depends on (its duals' fixed coefficients, transitively):
   `lp_certificate_identity_holds` then makes `x*` lexicographically maximal over rows that are each justified.
   Otherwise the report names the first unjustified row of those steps' duals, or the LP's failure. Lean core only. -/
import TensorEngine.Core.Linear
import TensorEngine.Core.Lp
import TensorEngine.Rules.Fields
import TensorEngine.Rules.Model

namespace TensorEngine.Core.Cert

open TensorEngine.Rules TensorEngine.Solver

/-- How the certificate justifies one row. -/
inductive Why
  | rule (var : Nat) (calls : List Nat)   -- a term of a call's replay minus the variable `var` bounding it
  | require (calls : List Nat)            -- a call's `require_le(e, b)`: `e - b ≤ 0`
  | bound (var : Nat)                     -- the recipe's Θ(1) bound `var ≤ 0`
  | desideratum (name : String)           -- a desideratum the derivation declares
  | premise (name : String)               -- a stated premise
  | none (reason : String)                -- the certificate holds no justification (the reason the emitter gives)

structure Call where
  fn : String
  fields : Protocol.Fields

structure Cert where
  graph : String                          -- the graph's content hash (`certificate.graph_digest`), reported back
  axis : String
  kinds : List (Nat × String)             -- each variable's kind (`solve.Var.kind`: `F`, `Dshared`, `sigma`, ...)
  lp : Certificate
  calls : List Call
  whys : List Why
  stated : List String
  rests : List (String × String)          -- (claim, premise): the claim's reading rests on the premise
  decided : List (String × String)        -- (premise, how): decided by the engine's Python, not stated
  desiderata : List String

/-- A replayed call: the channel of its terms (`forward` for a forward call), its terms and effects, and the claims
    its rule sets read; or why it was refused. -/
abbrev Replay := Except String (String × List Exp × Effects × List String)

def replay (c : Call) : Replay := do
  let f := c.fields
  let op ← Protocol.opInfo f
  let ctx ← Protocol.context f
  let xs ← Protocol.list f "xs"
  let p ← Protocol.params f
  let missing := s!"no {c.fn} rule for {op.kind}"
  -- what runs: the rule set's expression in its environment (a pretrained weight's forward runs its grown part's delta
  -- rule too, `Rules/Model.lean`)
  let (run, runs) : RuleM (List Exp) × List (Env × Expr) ← match c.fn with
    | "forward" => do
      let rs ← (Gen.forwardRules op.kind).elim (throw missing) pure
      let grown := match p, Gen.deltaRules op.kind with
        | some ⟨some σ, none, some g⟩, some ds =>
          let live : ParamScales := ⟨some σ, some g, Option.none⟩
          let shared : Ctx := { ctx with channel := "shared" }
          let env : Env := ⟨op, xs, xs.map (fun _ => Option.none), Option.none, some live, shared, [], Option.none⟩
          [(env, ds.delta)]
        | _, _ => []
      pure (forward op xs p ctx, (({ op, xs, p, ctx } : Env), rs.forward) :: grown)
    | "delta" => do
      let rs ← (Gen.deltaRules op.kind).elim (throw missing) pure
      let dxs ← Protocol.optList f "dxs"
      pure (delta op xs dxs p ctx, [(({ op, xs, dxs, p, ctx } : Env), rs.delta)])
    | fn => throw s!"unknown rule call '{fn}'"
  let taken : List Expr ← (runs.mapM fun (r : Env × Expr) => r.2.specialize r.1 []).run' {}
  if !taken.all (·.linear []) then throw s!"the {c.fn} rule of {op.kind} compares an unknown (a symbolic branch)"
  match run.run {} with
  | .ok (ts, eff) => pure (if c.fn == "forward" then "forward" else ctx.channel, ts, eff, taken.flatMap Expr.claims)
  | .error e => throw s!"the rule model refused the call: {e}"

/-- `t` along `axis` as the row `t + sub ≤ 0` (`none`: `t` has a key that is neither the axis nor an unknown). -/
def termRow (axis : String) (t : Exp) (sub : Form) : Option Row :=
  t.foldlM (init := ({ form := sub, bound := 0 } : Row)) fun r (k, q) =>
    if k == axis then some { r with bound := r.bound - q }
    else match k.toList with
      | '$' :: ds => (parseNatChars ds).map fun i => { r with form := (i, q) :: r.form }
      | _ => Option.none

def sameRow (r s : Row) : Bool :=
  r.bound == s.bound && (clean (r.form ++ s.form.map fun e => (e.1, -e.2))).isEmpty

/-- Why the premises a replay rests on are not all stated (`none`: they are). A premise the engine's Python decided is
    not stated: the core has no checker for that decision yet. -/
def unstated (c : Cert) (claims : List String) : Option String :=
  let missing := c.rests.find? fun (claim, premise) => claims.contains claim && !c.stated.contains premise
  missing.map fun (claim, premise) =>
    match c.decided.lookup premise with
    | some how => s!"{claim} rests on {premise}, decided by the engine ({how}): no core fact checker"
    | Option.none => s!"{claim} rests on {premise}, not stated"

/-- The channel whose terms a variable of this kind bounds: `F` a forward scale, `D<c>` / `A<c>` a change in `c`. -/
def channelOf (kind : String) : Option String :=
  match kind.toList with
  | ['F'] => some "forward"
  | 'D' :: c | 'A' :: c => some (String.ofList c)
  | _ => Option.none

/-- Row `r` against its justification: `none` if it checks, else why not. -/
def rowError (c : Cert) (replays : List Replay) (r : Row) : Why → Option String
  | .rule var calls => match (c.kinds.lookup var).bind channelOf with
    | some ch => matching calls fun (own, ts, eff, _) =>
        let terms := (if own == ch then ts else []) ++ (eff.emits.filter (·.1 == ch)).map (·.2)
        terms.map (termRow c.axis · [(var, -1)])
    | Option.none => some s!"variable {var} bounds no channel's terms"
  | .require calls => matching calls fun (_, _, eff, _) => eff.requires.map fun (e, b) => termRow c.axis (e.sub b) []
  | .bound var => if r.bound == 0 && sameRow r ⟨[(var, 1)], 0⟩ then Option.none else some "not a bound `x ≤ 0`"
  | .desideratum name => if c.desiderata.contains name then Option.none else some s!"undeclared desideratum {name}"
  | .premise name => if c.stated.contains name then Option.none else some s!"premise not stated: {name}"
  | .none reason => some reason
where
  matching (calls : List Nat) (rows : String × List Exp × Effects × List String → List (Option Row)) :
      Option String :=
    let tried := calls.map fun k => (k, replays.getD k (.error s!"no call {k}"))
    match tried.find? fun (_, out) => match out with
        | .ok v => (rows v).any fun row => row.any (sameRow r)
        | .error _ => false with
    | some (k, .ok (_, _, _, claims)) => (unstated c claims).map (s!"call {k}: " ++ ·)
    | _ => some (match tried.findSome? fun (k, out) => match out with
        | .error e => some s!"call {k}: {e}"
        | .ok _ => Option.none with
      | some e => e
      | Option.none => s!"no replayed term of calls {calls} equals the row")

/-- The steps whose targets step `j`'s duals read (a nonzero coefficient on a fixed variable). -/
def reads (lp : Certificate) (j : Nat) : List Nat :=
  match lp.steps[j]? with
  | some s => ((normalize (combine lp.rows s.dual)).filter fun e => e.2 != 0 && e.1 != s.target).filterMap
      fun e => lp.order.idxOf? e.1
  | Option.none => []

partial def reach (lp : Certificate) (todo seen : List Nat) : List Nat :=
  match todo with
  | [] => seen
  | j :: rest => if seen.contains j then reach lp rest seen else reach lp (reads lp j ++ rest) (j :: seen)

/-- Step `k` and the steps it reads, transitively (their indices, ascending). -/
def closure (lp : Certificate) (k : Nat) : List Nat := (reach lp [k] []).mergeSort (· ≤ ·)

/-- Each row's rejection (`none`: justified). -/
def errors (c : Cert) : List (Option String) :=
  let replays := c.calls.map replay
  (c.lp.rows.zip c.whys).map fun (r, w) => rowError c replays r w

/-- The rows with each rejected one replaced by `0 ≤ 0`. -/
def masked (rows : List Row) (errors : List (Option String)) : List Row :=
  (rows.zip errors).map fun (r, e) => if e.isSome then ⟨[], 0⟩ else r

/-- Coefficient `k`'s LP: the masked rows, step `k` and the steps it reads. -/
def sub (c : Cert) (rows : List Row) (k : Nat) : Certificate :=
  { c.lp with rows, steps := (closure c.lp k).filterMap (c.lp.steps[·]?) }

/-- Why coefficient `k` is not certified (`none`: it is): the first rejected row its LP's duals read, or the LP. -/
def verdict (c : Cert) (errors : List (Option String)) (k : Nat) : Option String :=
  let lp := sub c (masked c.lp.rows errors) k
  if check lp then none
  else match (lp.steps.flatMap (·.dual.map (·.1))).mergeSort (· ≤ ·) |>.find? (errors.getD · none |>.isSome) with
    | some i => some s!"row {i}: {(errors.getD i none).getD ""}"
    | none => some "the LP certificate does not check"

/-- `rows <justified> <total> graph <hash>`, then one line per coefficient: `<step> <target> certified`, or
    `uncertified` and the `verdict`. -/
def report (c : Cert) : List String :=
  let errs := errors c
  let head := s!"rows {(errs.filter Option.isNone).length} {errs.length} graph {c.graph}"
  head :: (List.range c.lp.steps.length).map fun k =>
    let target := (c.lp.steps[k]?.map (·.target)).getD 0
    match verdict c errs k with
    | none => s!"{k} {target} certified"
    | some why => s!"{k} {target} uncertified: {why}"

/-! ### Parsing (`tensor_engine/certificate.py` writes it) -/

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

def why : List String → Except String Why
  | ["rule", v, ks] => do pure (.rule (← nat v) (← nats ks))
  | ["require", ks] => do pure (.require (← nats ks))
  | ["bound", v] => do pure (.bound (← nat v))
  | ["desideratum", n] => do pure (.desideratum (← Protocol.pctDecode n))
  | ["premise", n] => do pure (.premise (← Protocol.pctDecode n))
  | ["none", n] => do pure (.none (← Protocol.pctDecode n))
  | ts => throw s!"bad justification {ts}"

def line (c : Cert) (l : String) : Except String Cert := do
  match (l.splitOn " ").filter (!·.isEmpty) with
  | [] => pure c
  | ["graph", h] => pure { c with graph := h }
  | ["axis", a] => pure { c with axis := a }
  | ["var", i, k] => pure { c with kinds := c.kinds ++ [(← nat i, k)] }
  | ["row", b, f] => pure { c with lp.rows := c.lp.rows ++ [⟨← pairs f, ← rat b⟩] }
  | ["pin", i] => pure { c with lp.pins := c.lp.pins ++ [← nat i] }
  | "point" :: qs => pure { c with lp.point := ← qs.mapM rat }
  | ["step", t, d] => pure { c with lp.steps := c.lp.steps ++ [⟨← nat t, ← pairs d⟩] }
  | "call" :: fn :: fs => pure { c with calls := c.calls ++ [⟨fn, Protocol.parseFields fs⟩] }
  | "why" :: w => pure { c with whys := c.whys ++ [← why w] }
  | ["stated", n] => pure { c with stated := c.stated ++ [← Protocol.pctDecode n] }
  | ["rests", claim, n] => pure { c with rests := c.rests ++ [(claim, ← Protocol.pctDecode n)] }
  | ["decided", n, how] =>
    pure { c with decided := c.decided ++ [(← Protocol.pctDecode n, ← Protocol.pctDecode how)] }
  | ["desideratum", n] => pure { c with desiderata := c.desiderata ++ [← Protocol.pctDecode n] }
  | ts => throw s!"bad certificate line {ts.take 3}"

def parse (text : String) : Except String Cert := do
  let empty : Cert := ⟨"", "", [], ⟨[], [], 0, [], [], [], [], [], []⟩, [], [], [], [], [], []⟩
  let c ← (text.splitOn "\n").foldlM line empty
  if c.whys.length != c.lp.rows.length then throw s!"{c.whys.length} justifications for {c.lp.rows.length} rows"
  pure { c with lp.baseRowCount := c.lp.rows.length }

/-- The reply to a `cert` request: its `report`'s lines. -/
def answer (text : String) : Except String String := do
  return "\n".intercalate (report (← parse text))

end TensorEngine.Core.Cert
