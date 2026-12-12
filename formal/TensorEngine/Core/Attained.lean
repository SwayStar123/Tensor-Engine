/- Which claims a replay's results rest on (`usedExpr`, as the engine logs them) and whether each is attained
   (`attainedAt`; `Core/Cert.lean`'s `replay` reads both), and the nodes of the update-attainment decision
   (`gradNode`, `Core/Gradient.lean`).

   Direct forward terms need an attained passthrough row for their role (`directPremises`).
   A claim reading is attained unless `Claim.unattained` is the op's decision, or an UPPER claim has a term
   without a witness in `positivity.ATTAINS`. A witness matches the kind, direction, variant and result slot,
   names only the operands and is attained (exact, lower or conditional with no structural gate, on a stated
   premise) or shares an attained row's role (`Generated/Readings.lean`; trusted: role and slot fix the value).
   Every variant must attain it: the engine decides the variant. -/
import TensorEngine.Core.CertData
import TensorEngine.Core.Gradient
import TensorEngine.Rules.Gen
import TensorEngine.Generated.Readings

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

/-- The claims gain helper `e` (`rules.gain_helper`) reads in `env` (`Rules/Gains.lean`; `none`: its arguments do not
    evaluate). -/
def helperClaims (env : Env) : Expr → Option (List String)
  | .sumGains .. | .effectiveCount .. => some [Claims.EQUICORRELATED_SUM.name]
  | .updateGains _ _ how _ _ _ => ((env.str how).run' {}).toOption.map fun s => [match s with
    | "flat" => Claims.FLAT_UPDATE_ACTION.name
    | "aligned" => Claims.ALIGNED_UPDATE_ACTION.name
    | "sign" => Claims.SIGN_UPDATE_COHERENCE.name
    | "independent" => Claims.INDEPENDENT_UPDATE_ACTION.name
    | _ => Claims.EQUICORRELATED_SUM.name]
  | .propagationGain _ _ share _ => ((eval env share).run' {}).toOption.map fun ts =>
    [if ts.isEmpty then Claims.LINEAR_INIT_FORWARD.name else Claims.PROPAGATION_SPLIT.name]
  | _ => Option.none

/-- Row justification counts every evaluated reading, including helpers inside requirements. -/
def replayClaims (reads : List (Env × ClaimRead)) : Option (List String) :=
  reads.flatMapM fun
    | (_, .named name) => some [name]
    | (env, .helper e) => helperClaims env e

/-- What an expression reads as the engine logs its claims (`rulelang.semantics`): the claims (`none`: a gain helper
    whose arguments do not evaluate), whether its terms are surely absent, and the claims of what it emits or reads as a
    regime (`kept`: evaluated, so counted, even where its own terms are dropped). -/
structure Used where
  claims : Option (List String)
  absent : Bool
  kept : Option (List String) := some []

def Used.keep (a b : Option (List String)) : Option (List String) := do pure ((← a) ++ (← b))

def Used.join (a b : Used) (absent : Bool) : Used :=
  ⟨Used.keep a.claims b.claims, absent, Used.keep a.kept b.kept⟩

def Used.reading (cs : List String) (u : Used) : Used := { u with claims := u.claims.map (cs ++ ·) }

/-- What `u` writes elsewhere, kept with its own terms dropped. -/
def Used.dropped (u : Used) : Used := ⟨some [], true, u.kept⟩

/-- All of `u` kept: its terms leave for another channel or the regime reads. -/
def Used.sent (u : Used) : Used := ⟨some [], true, Used.keep u.claims u.kept⟩

/-- Every claim `u` counts. -/
def Used.all (u : Used) : Option (List String) := Used.keep u.claims u.kept

/-- Gain helper `e`'s reading: its claims in `env` added to its arguments' (`args`). -/
def helperUsed (env : Env) (e : Expr) (args : Used) : Used :=
  { args with claims := Used.keep (helperClaims env e) args.claims, absent := false }

mutual
/-- The claims `e` reads in `env`, a superset of those the engine logs: an absent sum or difference logs none, a
    binding's only where a reference uses it (`lets`), a requirement's none; what is emitted or read as a regime always
    counts, as does a branch left after specialization. -/
def usedExpr (env : Env) (lets : List (String × Used)) : Expr → Used
  | .none => ⟨some [], true, some []⟩
  | .change i => ⟨some [], env.dxs[i]? == some Option.none, some []⟩
  | .sum a b =>
    let x := usedExpr env lets a
    let y := usedExpr env lets b
    if x.absent || y.absent then (x.join y true).dropped else x.join y false
  | .sub a b =>
    let x := usedExpr env lets a
    let y := usedExpr env lets b
    if x.absent then (x.join y true).dropped else x.join y false
  | .letE n v body =>
    let x := usedExpr env lets v
    let y := usedExpr env ((n, { x with kept := some [] }) :: lets) body
    { y with kept := Used.keep x.kept y.kept }
  | .ref n => (lets.lookup n).getD ⟨some [], false, some []⟩
  | .require e b =>
    let y := usedExpr env lets b
    { y with absent := true, kept := Used.keep (usedExpr env lets e).kept y.kept }
  | .regime a b _ _ => ((usedExpr env lets a).join (usedExpr env lets b) true).sent
  | .emit _ b => (usedExpr env lets b).sent
  | .seq a b => (usedExpr env lets a).join (usedExpr env lets b) false
  | .claim c args _ | .actingClaim c args _ _ _ => { (usedArgs env lets args).reading [c.name] with absent := false }
  | .scale c _ _ b => (usedExpr env lets b).reading [c.name]
  | e@(.updateGains fi fo _ pos rank _) => helperUsed env e
      (((usedExpr env lets fi).join (usedExpr env lets fo) false).join
        ((usedExpr env lets pos).join (usedExpr env lets rank) false) false)
  | e@(.propagationGain fi fo share _) => helperUsed env e
      (((usedExpr env lets fi).join (usedExpr env lets fo) false).join (usedExpr env lets share) false)
  | e@(.sumGains b _) | e@(.effectiveCount b _) => helperUsed env e (usedExpr env lets b)
  | .ite c a b => ((usedCond env lets c).join (usedExpr env lets a) false).join (usedExpr env lets b) false
  | .case _ cs => usedCases env lets cs
  | .acting parts _ _ _ => usedParts env lets parts
  | .cat a b | .orElse a b | .saturate a b => (usedExpr env lets a).join (usedExpr env lets b) false
  | .each _ b | .times b _ | .maxOf b | .prune b | .term b _ _ | .need b _ | .deviation _ _ b =>
    { usedExpr env lets b with absent := false }
  | .input _ | .var _ | .item _ _ | .attr _ | .unit | .fail _ => ⟨some [], false, some []⟩

def usedArgs (env : Env) (lets : List (String × Used)) : Args → Used
  | .nil => ⟨some [], false, some []⟩
  | .cons _ e rest => (usedExpr env lets e).join (usedArgs env lets rest) false

def usedParts (env : Env) (lets : List (String × Used)) : Parts → Used
  | .nil => ⟨some [], false, some []⟩
  | .cons e rest => (usedExpr env lets e).join (usedParts env lets rest) false

def usedCases (env : Env) (lets : List (String × Used)) : Cases → Used
  | .nil => ⟨some [], false, some []⟩
  | .cons _ e rest => (usedExpr env lets e).join (usedCases env lets rest) false

def usedCond (env : Env) (lets : List (String × Used)) : Cond → Used
  | .absent e => usedExpr env lets e
  | .le a b => (usedExpr env lets a).join (usedExpr env lets b) false
  | .not c => usedCond env lets c
  | .and a b | .or a b => (usedCond env lets a).join (usedCond env lets b) false
  | _ => ⟨some [], false, some []⟩
end

/-- The names the attainment table's roles give op `g`'s operands (`attainment.operand_names`): its inputs by slot,
    else by position, then the operands past them by position. -/
def operandNames (g : GOp) : List String :=
  let inputs := match Protocol.str g.fields "slots" "-" with
    | "-" => (List.range g.encs.length).map toString
    | s => (s.splitOn "|").map ("_" ++ ·)
  inputs ++ ((List.range g.ins.length).drop inputs.length).map toString

/-- The table variants op `g` may read under: those of its `fn` for a kind with variants, else `""`. -/
def variants (g : GOp) : List String :=
  let kind := Protocol.str g.fields "kind" "_"
  if Generated.variantKinds.contains kind then
    let fn := Protocol.str g.fields "fn" "_"
    ((Generated.readings.filter fun r => r.kind == kind && (r.variant.splitOn " (").head? == some fn).map
      (·.variant)).eraseDups
  else [""]

/-- The table's rows of `claim` read by op `g` in `direction` under `variant` at result slot `slot` (`none`: any). -/
def readingRows (g : GOp) (direction claim variant : String) (slot : Option Nat) : List Generated.Reading :=
  Generated.readings.filter fun r => r.kind == Protocol.str g.fields "kind" "_" && r.direction == direction &&
    r.claim == claim && r.variant == variant && r.operands.all (operandNames g).contains &&
    slot.all fun i => r.slot == toString i || "_" ++ r.slot == (operandNames g).getD i ""

/-- The roles of direct terms returned by the specialized rule. A claim's arguments, a discarded
    effect and an unused binding do not by themselves route terms to the output. -/
def directRoutes (g : GOp) (lets : List (String × List String)) : Expr → List String
  | .input i => ["x" ++ (operandNames g).getD i (toString i)]
  | .unit => ["1"]
  | .var .grown | .var .mu => ["grown"]  -- the extra delta of a forward call uses mu = grown
  | .var .sigma => ["sigma"]
  | .cat a b | .ite _ a b => directRoutes g lets a ++ directRoutes g lets b
  | .seq _ b | .need b _ | .prune b | .maxOf b | .term b _ _ => directRoutes g lets b
  | .letE n a b => directRoutes g ((n, directRoutes g lets a) :: lets) b
  | .ref n => (lets.lookup n).getD ["?"]
  | .sum a b => (directRoutes g lets a).flatMap fun x => (directRoutes g lets b).map fun y =>
    if x == "1" then y else if y == "1" then x else x ++ "+" ++ y
  | .none => []
  | e => if e.claims.isEmpty then ["?"] else []

def readingAttained (c : Cert) (r : Generated.Reading) : Bool :=
  r.attained && (r.premise.isEmpty || c.stated.contains r.premise && (c.decided.lookup r.premise).isNone)

/-- A passthrough has no claim to check. Each taken role needs its own attained row in every
    applicable variant. Return its premises; `none` needs explicit divisor attainment. -/
def directPremises (c : Cert) (g : GOp) (taken : List Expr) : Option (List String) := do
  let roles := (taken.flatMap (directRoutes g [])).eraseDups
  if roles.isEmpty then return []
  let vs := variants g
  guard (!vs.isEmpty)
  let used ← vs.flatMapM fun v =>
    let rows := readingRows g "forward" "passthrough" v Option.none
    roles.mapM fun role => rows.find? fun r => r.role == role && readingAttained c r
  pure ((used.map (·.premise)).filter (!·.isEmpty))

/-- `claim`'s reading by op `g` in `direction` (at result slot `slot`) is attained under every variant the op may take,
    on stated premises: each term has rows, each attained or of the same role (the same value) as an attained row, so
    the claim's max reaches it. -/
def attainedAt (c : Cert) (g : GOp) (direction claim : String) (slot : Option Nat := Option.none) :
    Option (List String) := do
  guard (!Generated.unattainedClaims.contains claim)
  let some n := Generated.upperClaims.lookup claim | return []
  let vs := variants g
  guard (!vs.isEmpty)
  let used ← vs.flatMapM fun v => do
    let rows := readingRows g direction claim v slot
    let reached := rows.filter (readingAttained c)
    (List.range n).flatMapM fun t => do
      let own := rows.filter (·.term == t)
      guard (!own.isEmpty)
      own.mapM fun r => reached.find? (·.role == r.role)
  pure ((used.map (·.premise)).filter (!·.isEmpty))

/-- The selected witnesses' premises, or none if a result reading lacks a witness. -/
def witnesses (c : Cert) (g : GOp) (direction : String) (taken : List Expr) (used : List String) :
    Option (List String) := do
  let direct ← if direction == "forward" then directPremises c g taken else some []
  let claims ← used.eraseDups.flatMapM (fun claim => attainedAt c g direction claim)
  pure (direct ++ claims).eraseDups

/-- `e` gives a value in `env` (at the branches the bound fields pick, a decided fact's the engine's) and every claim
    it reads there is attained in `direction` at `slot`: the claims of its branches taken as `replay` takes them
    (`Expr.specialize`), or, where a decided fact picks a branch, of every branch (`usedExpr` of `e`). -/
def attainedRun (c : Cert) (j : Nat) (g : GOp) (own : Own) (direction : String) (slot : Option Nat)
    (env : Env) (e : Expr) : Option (List String) := do
  let .ok (.ok (taken, chosen, condClaims)) := ((e.specialize env own []).run ([], [])).run.run' {} | none
  guard (taken.linear [] && ((eval env taken).run' {}).toOption.any fun ts => !ts.isEmpty)
  let claims ← if (chosen ++ taken.decided env own false).all (c.acceptsDecided <| label ·) then
      (usedExpr env [] taken).all.map (branchClaims condClaims ++ ·)
    else (usedExpr env [] e).all
  -- `read_under` states a sum's premise only for a growing count. An unknown count still needs it.
  let rests := (restsOn c j claims).filter fun (claim, premise) =>
    match Generated.gradientCounts.lookup (env.op.kind, direction, claim, premise) with
    | none => true
    | some count => ((eval env count).run' {}).toOption != some [Exp.one]
  guard (unstated c rests).isNone
  let ps ← claims.eraseDups.flatMapM fun claim => attainedAt c g direction claim slot
  pure (ps ++ rests.map (·.2)).eraseDups

/-- What the update-attainment decision reads of op `j` (`Gradient.Node`): its gradient edges and parameter use at unit
    scales, its parameter zero at init without a `sigma` variable. An edge is attained where the op sends a gradient
    there outside a bounded copy sum and its backward rule gives one there on attained claims (`attainedRun`); its use
    where it passes its parameter a gradient outside a bounded copy sum and its `param_activation` rule does. What does
    not evaluate is not attained. -/
def gradNode (c : Cert) (j : Nat) (g : GOp) : Gradient.Node :=
  let base : Gradient.Node :=
    { ins := g.ins, out := g.out, loss := g.loss, pass := [], attains := none,
      param := g.param }
  let built : Except String Gradient.Node := do
    let (_, f, own) ← (fieldsOf c 0 ⟨j, "backward", [("channel", "shared")]⟩).mapError Rejection.text
    let op ← Protocol.opInfo f
    let ctx ← Protocol.context f
    let a := c.withRanks (c.withStructures ctx.assumptions)
    let xs := op.inputSizes.map fun _ => Exp.one
    let p : Option ParamScales := g.param.map fun pname =>
      let unit := fun (kind : String) => (slot c kind pname).map fun _ => Exp.one
      { sigma := unit "sigma", mu := unit "mu" }
    let factor := g.factor.map fun _ => Exp.one
    let env : Env := { op, xs, g := some Exp.one, p, ctx := { assumptions := a, factor } }
    let edge := fun (i : Nat) => do
      guard (i < xs.length && !g.csum && g.sends.getD i false)
      let rs ← Gen.backwardRules op.kind
      match rs.backward with
      | .each e => attainedRun c j g own "backward" (some i) { env with item := some i } e
      | .inputs es => attainedRun c j g own "backward" (some i) env (← es[i]?)
    let use := do
      guard (g.live && !g.osum)
      let rs ← Gen.paramActivationRules op.kind
      attainedRun c j g own "param_activation" Option.none
        { op, xs, p := Option.none, ctx := { assumptions := a, factor := some (factor.getD Exp.one) } }
        (← rs.paramActivation)
    pure { base with pass := (List.range g.ins.length).map edge, attains := use }
  built.toOption.getD base

/-- The parameters whose update the core shows attained (`Gradient.updateAttained`). -/
def attainedUpdates (c : Cert) : List (String × List String) :=
  let ns := (List.range c.ops.length).zipWith (gradNode c) c.ops
  (ns.filterMap (·.param)).eraseDups.filterMap fun p => (Gradient.updateAttained ns p).map (p, ·)

end TensorEngine.Core.Cert
