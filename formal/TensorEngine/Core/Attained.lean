/- Which claims a replay's results rest on (`usedExpr`, as the engine logs them) and whether each is attained
   (`attainedAt`; `Core/Cert.lean`'s `replay` reads both), and the nodes of the update-attainment decision
   (`gradNode`, `Core/Gradient.lean`).

   Every direct term needs an attained passthrough row for its direction, role and result slot (`directPremises`; a kind
   without such rows has none to give: refused); an acting rule's parts are routed as `actOn` routes them, and a part
   reading the change of an operand with none is absent. Every claim a replay reads is checked, exact ones too.
   Every classified role needs an attainment witness, even for an exact claim, but the roles a lower change replay
   drops (`Cert.replay`'s `lowered`: `skip`). A witness matches the kind, direction, variant and result slot, names
   only the operands and meets its structural conditions on the premises they name (`Generated/Readings.lean`,
   `Core/NormGroup.lean`; trusted: role and slot fix the value). One row the table cannot grant is decided at the call
   (`oneHotUpdate`), in place of the row's own premises: a sign update on a lookup's one-hot input. Trusted: the claim
   `sign_update_coherence` is the engine's Adam / sign update model (`dW = rho * sign(G)`), the row's `mu` is this op's
   parameter, and `G_iJ != 0` (the gradient path, `ownPaths`); `Proofs/Core/Lookup.lean` proves the one-term identity
   only. -/
import TensorEngine.Core.NormGroup
import TensorEngine.Core.Spectral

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
  | .under ps over initOnly _ => some ((underPremises env ps over initOnly).map statedReading)
  | .testedUse how fanIn positions routed _ => some ((testedUsePremises env how fanIn positions routed).map statedReading)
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
    counts. A string fixed by the graph or assumptions selects only its arm, even under a decided condition. -/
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
    { y with absent := true, kept := Used.keep (usedExpr env lets e).all y.kept }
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
  | e@(.under _ _ _ b) | e@(.testedUse _ _ _ _ b) =>
    let u := usedExpr env lets b
    { u with claims := Used.keep (helperClaims env e) u.claims }
  | .ite (.strIn s choices) a b =>
    -- A surrounding choice (e.g. broadcast mean) does not make the op's kind unknown. An each slot may vary.
    let fixed := if (s.decided env {}).isEmpty then (({ env with item := none }.str s).run' {}).toOption else none
    match fixed with
    | some v => if choices.contains v then usedExpr env lets a else usedExpr env lets b
    | none => (usedExpr env lets a).join (usedExpr env lets b) false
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

def claimRows (g : GOp) (direction claim : String) : List Generated.Reading :=
  let kind := Protocol.str g.fields "kind" "_"
  Generated.readings.filter fun r => r.kind == kind && r.direction == direction && r.claim == claim

/-- Where the replay's change of each operand is absent, a role reading it (`dx<operand>`, after an `emit <channel>: `
    prefix) names a term that is not there. -/
def readsChange (g : GOp) (unchanged : List Nat) (role : String) : Bool :=
  let names := operandNames g
  (((role.splitOn ": ").getLast?.getD role).splitOn "+").any fun f =>
    unchanged.any fun i => (names[i]?).any fun n => f == "dx" ++ n

/-- Only roles naming the op's operands and, for an input gradient, its result slot. -/
def readingRows (g : GOp) (rows : List Generated.Reading) (variant : String) (slot : Option Nat) :
    List Generated.Reading :=
  let names := operandNames g
  rows.filter fun r => r.variant == variant && r.operands.all names.contains &&
    slot.all fun i => names[i]? == some r.slot

/-- What the routes need to know: the op, the call's channel and the operands whose change is absent. -/
structure Routing where
  g : GOp
  channel : String
  unchanged : List Nat := []
  /-- Roles as the attainment table names them (`directRoutes`): a gain helper is the factor `gain`, a claim none. -/
  gains : Bool := false
  /-- With `some`, a claim read with arguments has only roles that are part of one of its listed roles (the attained
      rows', which add the factors it is multiplied by): any other is `?`. -/
  attained : Option (List (String × List String)) := Option.none

/-- A product's role: the factors of both, sorted, without the unit. -/
def joinRoles (x y : String) : String :=
  let atoms := ((x.splitOn "+") ++ (y.splitOn "+")).filter (· != "1")
  if atoms.isEmpty then "1" else "+".intercalate (atoms.mergeSort fun a b => !(b < a))

/-- The atoms of role `r` are among those of `whole`, each as often (a product role is a sorted `+` of atoms). -/
def roleWithin (r whole : String) : Bool :=
  let atoms := fun x : String => (x.splitOn "+").filter (· != "1")
  (atoms r).all fun a => ((atoms r).count a) ≤ ((atoms whole).count a)

/-- The present terms of a claim read with arguments whose roles are `args` (an argument with none is left out, as
    `Rules.combinations` leaves out one without terms), each with its index and roles: the product of its inputs'
    arguments' roles. A term of an absent argument is not there; one read without `present`, or with a coefficient
    other than 1, is unknown (`?`). -/
def claimSlots (c : Claim) (args : List (String × List String)) (present : Bool) : List (Nat × List String) :=
  c.terms.zipIdx.filterMap fun (term, i) =>
    let rs := term.map fun (n, _) => (args.find? (·.1 == n)).bind fun (_, r) => if r.isEmpty then none else some r
    if term.any (·.2 != 1) then some (i, ["?"])
    else if rs.any Option.isNone then (if present then none else some (i, ["?"]))
    else some (i, rs.filterMap id |>.foldl (fun acc r => acc.flatMap fun x => r.map (joinRoles x)) ["1"])

/-- The channel `actOn` sends part `i` of an acting rule to. -/
def partTarget (init grown : List Nat) (toInit toGrown : Option String) (i : Nat) : Option String :=
  if init.contains i then toInit else if grown.contains i then toGrown else Option.none

/-- A part's routes in the channel it is sent to. -/
def routeTo (to : Option String) (rs : List String) : List String := rs.map ((to.elim "" (s!"emit {·}: ")) ++ ·)

mutual
/-- Possible claim-free returns, an emission's or acting part's with the channel it reaches. Only a claim or gain at the
    root of a term covers that term: a claim buried in an unrecognised expression cannot rule out a direct route. A
    claim read with arguments is the sum of its present terms (`claimSlots`). The change of an operand with none is
    absent (no route). -/
def directRoutes (rt : Routing) (lets : List (String × List String)) : Expr → List String
  | .input i => ["x" ++ (operandNames rt.g).getD i (toString i)]
  | .change i => if rt.unchanged.contains i then [] else ["dx" ++ (operandNames rt.g).getD i (toString i)]
  | .unit => ["1"]
  | .var .grad => ["g"]
  | .var .factor => ["factor"]
  | .var .grown => ["grown"]
  | .var .mu => ["mu"]
  | .var .sigma => ["sigma"]
  | .cat a b | .ite _ a b | .orElse a b | .saturate a b => directRoutes rt lets a ++ directRoutes rt lets b
  -- `a`'s value is discarded: only its emissions reach a result
  | .seq a b => (directRoutes rt lets a).filter (·.startsWith "emit ") ++ directRoutes rt lets b
  | .need b _ | .prune b | .maxOf b | .term b _ _ | .under _ _ _ b | .testedUse _ _ _ _ b => directRoutes rt lets b
  | .letE n a b => directRoutes rt ((n, directRoutes rt lets a) :: lets) b
  | .ref n => (lets.lookup n).getD ["?"]
  | .emit ch b => (directRoutes rt lets b).map (s!"emit {ch}: " ++ ·)
  | .acting parts init grown decorrelates =>
    let (toInit, toGrown) := actingRoutes rt.channel decorrelates
    directParts rt lets init grown toInit toGrown 0 parts
  | .sum a b => (directRoutes rt lets a).flatMap fun x => (directRoutes rt lets b).map (joinRoles x)
  -- over the unit a quotient is its numerator; a claim-covered numerator covers it, as a factor covers a product; any
  -- other direct quotient has no role name
  | .sub a .unit => directRoutes rt lets a
  | .sub a _ => (directRoutes rt lets a).map fun _ => "?"
  | .none | .require .. | .regime .. => []
  | .scale _ _ _ b => if rt.gains then directRoutes rt lets b else []
  | .claim c args present => if !rt.gains then [] else match args with
    | .nil => ["1"]  -- a claim without arguments is the factor 1, whatever its terms
    | _ =>
      let rs := (claimSlots c (argRoutes rt lets args) present).flatMap (·.2)
      match rt.attained with
      | Option.none => rs
      | some t => rs.map fun r => if ((t.lookup c.name).getD []).any (roleWithin r) then r else "?"
  | .effectiveCount .. | .updateGains .. | .sumGains .. | .propagationGain .. => if rt.gains then ["gain"] else []
  | .actingClaim .. => if rt.gains then ["?"] else []
  | _ => ["?"]

/-- Each argument's routes. -/
def argRoutes (rt : Routing) (lets : List (String × List String)) : Args → List (String × List String)
  | .nil => []
  | .cons n e rest => (n, directRoutes rt lets e) :: argRoutes rt lets rest

/-- The routes of an acting rule's parts, from index `i`: each part's in the channel `actOn` sends it to. -/
def directParts (rt : Routing) (lets : List (String × List String)) (init grown : List Nat)
    (toInit toGrown : Option String) (i : Nat) : Parts → List String
  | .nil => []
  | .cons e rest =>
    routeTo (partTarget init grown toInit toGrown i) (directRoutes rt lets e) ++
      directParts rt lets init grown toInit toGrown (i + 1) rest
end

/-- A sign update acting on the one-hot input of a lookup, where the op's kind reads lookups: the row's role is the
    update's own action on that input (`mu`, the input, and the factors and gain the rule scales it by). `dW = rho
    sign(G)` on `x = e_J` gives `(dW x)_i = rho sign(G_iJ)`: one term of magnitude `rho` wherever the gradient is
    nonzero, nothing to cancel (`Proofs/Core/Lookup.lean`), so every term of the claim's bound is attained. -/
def oneHotUpdate (c : Cert) (g : GOp) (r : Generated.Reading) : Bool :=
  let factors := ((r.role.splitOn ": ").getLast?.getD r.role).splitOn "+"
  match (operandNames g).head? with
  | none => false
  | some name =>
  let input := "x" ++ name
  r.claim == Claims.SIGN_UPDATE_COHERENCE.name && r.direction == "delta" &&
    Lookup.selects (produced c) g.ins g.encs &&
    Generated.readings.any (fun s => s.kind == r.kind && s.claim == Claims.LINEAR_LOOKUP.name) &&
    factors.contains "mu" && factors.contains input && factors.all (["factor", "gain", "mu", input].contains)

/-- Row `r` is attained for op `g` on structural conditions it meets (`Core/NormGroup.lean`'s `structural`) and
    premises each shown by the core or read at it (`Cert.premised`). -/
def readingAttained (c : Cert) (g : GOp) (r : Generated.Reading) : Bool :=
  (r.attained && r.structural.all (structural c g · |>.isSome) &&
    r.premises.all fun p => g.shows p || c.premised g.out p) || oneHotUpdate c g r

/-- The premises row `r` rests on at op `g`: its own and its structural conditions'. -/
def readingPremises (c : Cert) (g : GOp) (r : Generated.Reading) : List String :=
  r.premises ++ r.structural.flatMap fun s => (structural c g s).getD []

/-- Every direct term needs an attained passthrough row in each variant, the role of an emission or acting part
    carrying the channel it reaches (`withEmits`); a role with no row, as in a kind without passthrough rows, is the
    error. -/
def directPremises (c : Cert) (rt : Routing) (direction : String) (slot : Option Nat) (taken : List Expr) :
    Except String (List String) := do
  let g := rt.g
  let roles := (taken.flatMap (directRoutes rt [])).eraseDups
  if roles.isEmpty then return []
  let vs := variants g
  if vs.isEmpty then throw "passthrough: no variant"
  let table := claimRows g direction "passthrough"
  let used ← vs.flatMapM fun v => do
    let rows := readingRows g table v slot
    roles.mapM fun role =>
      (rows.find? fun r =>
        let expected := if slot.isSome then s!"in{r.slot}: {role}" else role
        r.role == expected && readingAttained c g r).elim (throw s!"passthrough {role}") pure
  pure <| (used.flatMap (readingPremises c g)).filter (!g.shows ·)

/-- Claim `claim`'s attained rows at this use and the roles of its listed rows (those reading no absent change)
    that some variant has no attained row for (`none`: the use needs a decision this does not make). A claim the op
    decides (`Claim.unattained`) is read only where the structural conditions the op's decision comes to hold. An upper bound additionally needs a row for every term. Only where
    this use has no rows do we rely on an exact or lower claim alone: its bound already supplies the lower reading under
    the claim's premises, with no role-specific gate. -/
def attainment (c : Cert) (g : GOp) (direction claim : String) (slot : Option Nat) (unchanged : List Nat) :
    Option (List Generated.Reading × List String) := do
  guard ((Generated.unattainedClaims.lookup claim).all fun gates =>
    !gates.isEmpty && gates.all (structural c g · |>.isSome))
  let listed := claimRows g direction claim
  let table := listed.filter (!readsChange g unchanged ·.role)
  let required := (Generated.upperClaims.lookup claim).getD 0
  -- every listed role reads an absent change: the claim has no term here
  if table.isEmpty && (required == 0 || !listed.isEmpty) then return ([], [])
  let per ← (variants g).mapM fun v => do
    let rows := readingRows g table v slot
    -- the table lists every term of an upper bound, one whose roles all read an absent change included
    guard ((List.range required).all fun i => (readingRows g listed v slot).any (·.term == i))
    let reached := rows.filter (readingAttained c g)
    let roles := (rows.map (·.role)).eraseDups
    pure (roles.filterMap fun role => reached.find? (·.role == role), roles.filter fun role => !reached.any (·.role == role))
  let gaps := (per.flatMap (·.2)).eraseDups
  -- no row to read in any variant, with no gap to name: unattained
  guard (!(per.flatMap (·.1)).isEmpty || !gaps.isEmpty)
  pure (per.flatMap (·.1), gaps)

/-- Every possible role of the reading needs a witness of that role, in each applicable variant, but the roles in
    `skip` (the terms a lower replay drops, `Cert.replay`). -/
def attainedAt (c : Cert) (g : GOp) (direction claim : String) (slot : Option Nat := Option.none)
    (unchanged : List Nat := []) (skip : List String := []) : Option (List String) := do
  let (rows, gaps) ← attainment c g direction claim slot unchanged
  guard (gaps.all skip.contains)
  let used := rows.filter (!skip.contains ·.role)
  guard (!used.isEmpty || (rows.isEmpty && gaps.isEmpty))
  pure <| (used.flatMap (readingPremises c g)).filter (!g.shows ·)

/-- The roles of the claims in `used` no attained row covers (`attainment`). -/
def unattainedRoles (c : Cert) (g : GOp) (direction : String) (used : List String) (slot : Option Nat := Option.none)
    (unchanged : List Nat := []) : Option (List String) := do
  pure ((← used.eraseDups.mapM fun claim => attainment c g direction claim slot unchanged).flatMap (·.2)).eraseDups

/-- The selected witnesses' premises, or none if a result reading lacks a witness. -/
def witnesses (c : Cert) (rt : Routing) (direction : String) (taken : List Expr) (used : List String)
    (slot : Option Nat := Option.none) (skip : List String := []) : Option (List String) := do
  let direct ← (directPremises c rt direction slot taken).toOption
  let claims ← used.eraseDups.flatMapM
    (fun claim => attainedAt c rt.g direction claim slot rt.unchanged skip)
  pure (direct ++ claims).eraseDups

/-- The claims of `claims` an op of `kind` reads under a counted sum in `direction`, and `kind` itself where its rule sums
    a count with no claim (`Generated.termMoments`' `""`). -/
def countedReads (kind direction : String) (claims : List String) : List String :=
  (claims.filter fun cl => Generated.termMoments.contains (kind, direction, cl)).eraseDups ++
    if Generated.termMoments.contains (kind, direction, "") then [kind] else []

/-- Each counted read rests on its terms' moments, at every count (two terms of a fixed count can cancel); the engine
    states it on parameter uses. This early check is necessary only: momentChecks discharges the collected
    obligation once the consumer of a shared edge is known. -/
def termMomentRests (c : Cert) (kind direction : String) (claims : List String) :
    Except Rejection (List (String × String)) :=
  match countedReads kind direction claims with
  | [] => .ok []
  | read@(claim :: _) =>
    if c.statedAny Generated.sumTermMoments && (c.decided.lookup Generated.sumTermMoments).isNone then
      .ok (read.map (·, Generated.sumTermMoments))
    else .error ⟨"unstated premise", s!"{claim} rests on {Generated.sumTermMoments}, not stated or decided"⟩

/-- The (claim, premise) pairs `claims` rest on at op `j` in `pass` (`restsOn`), less a sum's premise where its count
    does not grow: `read_under` states it only for a growing count. An unknown count still needs it. Its terms'
    moments bind at every count (`termMomentRests`). Training adds its own random-product law
    on the claims before the step-zero substitution, not on the substituted list. -/
def gradientRests (c : Cert) (j : Nat) (pass : Pass) (direction : String) (env : Env)
    (claims read : List String) : List (String × String) :=
  let base := (restsOn c j pass read).filter fun (claim, premise) =>
    match Generated.gradientCounts.lookup (env.op.kind, direction, claim, premise) with
    | none => true
    | some count => ((eval env count).run' {}).toOption != some [Exp.one]
  base ++ Spectral.trainedRests (Protocol.str c.assume "gs" "training") pass claims

/-- `e` gives a value in `env` (at the branches the bound fields pick, a decided fact's the engine's) and every claim
    it reads there is attained in `direction` at `slot`: the claims of its branches taken as `replay` takes them
    (`Expr.specialize`), or, where a decided fact picks a branch, of every possible branch (`usedExpr` of `e`). -/
def attainedRun (c : Cert) (j : Nat) (g : GOp) (own : Own) (pass : Pass) (direction : String) (slot : Option Nat)
    (env : Env) (e : Expr) : Option (List Source) := do
  let .ok (.ok (taken, chosen, condClaims)) := ((e.specialize env own []).run ([], [])).run.run' {} | none
  guard (taken.linear [] && ((eval env taken).run' {}).toOption.any fun ts => !ts.isEmpty)
  let fixed := (chosen ++ taken.decided env own false).all (c.acceptsDecided <| label ·)
  let body := if fixed then taken else e
  let claims := (if fixed then branchClaims condClaims else []) ++ (← (usedExpr env [] body).all)
  let bands ← (Spectral.checkedReading c j pass claims).toOption
  let read := Spectral.tokenReading c j pass bands
  let rests := gradientRests c j pass direction env bands read
  guard (unstated c j rests).isNone
  let rests := rests ++ (← (termMomentRests c env.op.kind direction claims).toOption)
  let ps ← witnesses c { g, channel := env.ctx.channel } direction [body] claims slot
  pure ((ps.map fun premise => ({ premise } : Source)) ++ rests.map fun (claim, premise) => ({ premise, claim := some claim } : Source)).eraseDups

/-- Op `j`'s output gradient read as attained through the gradient route: where it marks the op (`c.limit.grad`) and
    `limitPremise` is stated, undecided, as at a forward row the route reads (`gradNode_route_sound`). -/
def routeGrad (c : Cert) (j : Nat) (g : GOp) : Option (List Source) :=
  if c.limit.grad.getD j false && c.statedFor g.out limitPremise && (c.decided.lookup limitPremise).isNone then
    some [{ premise := limitPremise, site := some (j, .gradient) }]
  else none

/-- A limit mark is only a candidate. The Gaussian premise must remain
    stated for the whole derivation, not discharged or stated at one site. -/
def Cert.gradRefusal (c : Cert) : Option String :=
  if !c.stated.contains limitPremise then some s!"{limitPremise} not stated for the whole derivation"
  else if (c.decided.lookup limitPremise).isSome then some s!"{limitPremise} listed as decided"
  else none

def Cert.routedGrad (c : Cert) : List Bool :=
  if c.gradRefusal.isSome then [] else c.limit.grad

/-- The mask printed by the report is exactly the op-output cotangent
    route selected at each gradient node. -/
theorem routedGrad_eq (c : Cert) (j : Nat) (g : GOp) :
    c.routedGrad.getD j false = (routeGrad c j g).isSome := by
  unfold Cert.routedGrad Cert.gradRefusal routeGrad Cert.statedFor
  cases c.stated.contains limitPremise <;> cases c.decided.lookup limitPremise <;>
    cases he : c.limit.grad.getD j false <;> simp [wholePremises] <;> simpa using he

/-- What the update-attainment decision reads of op `j` (`Gradient.Node`): its gradient edges and parameter use at unit
    scales, its parameter zero at init without a `sigma` variable, and its output gradient's `routeGrad`. An edge is
    attained where the op sends a gradient there outside a bounded copy sum and its backward rule gives one there on
    attained claims (`attainedRun`); its use where it passes its parameter a gradient outside a bounded copy sum and its
    `param_activation` rule does, neither reading a sum CLT where that is an upper bound only. What does not evaluate
    is not attained. Each premise carries this op, the pass that read it and the claim resting on it (`Source`). -/
def gradNode (c : Cert) (j : Nat) (g : GOp) : Gradient.Node Source :=
  let built : Except String (List (Option (List Source)) × Option (List Source)) := do
    let (_, f, own) ← (fieldsOf c 0 ⟨j, "backward", [("channel", "shared")]⟩).mapError Rejection.text
    -- attainment needs lower bounds: a CLT reading over blocks is an upper bound only (`replay` blocks its witnesses)
    let own := { own with coherent := own.coherent && !c.coreUpperOnly j,
                          -- an above-only average has no lower bound to attain through
                          fixedAverage := own.fixedAverage.filter (· == true) }
    let op ← Protocol.opInfo f
    let ctx ← Protocol.context f
    let a := c.withRanks (c.withStructures ctx.assumptions)
    let xs := op.inputSizes.map fun _ => Exp.one
    let p : Option ParamScales := g.param.map fun pname =>
      let unit := fun (kind : String) => (slot c kind pname).map fun _ => Exp.one
      { sigma := unit "sigma", mu := unit "mu" }
    let factor := g.factor.map fun _ => Exp.one
    let env : Env := { op, xs, g := some Exp.one, p, ctx := { assumptions := a, factor } }
    let tag := fun (pass : Pass) (ps : List Source) => ps.map fun s => { s with site := (j, pass) }
    let edge := fun (i : Nat) => tag .backward <$> do
      guard (i < xs.length && !g.csum && g.sends.getD i false)
      let rs ← Gen.backwardRules op.kind
      match rs.backward with
      | .each e => attainedRun c j g own .backward "backward" (some i) { env with item := some i } e
      | .inputs es => attainedRun c j g own .backward "backward" (some i) env (← es[i]?)
    let use := tag .change <$> do
      guard (g.live && !g.osum)
      let rs ← Gen.paramActivationRules op.kind
      attainedRun c j g own .change "param_activation" Option.none
        { op, xs, p := Option.none, ctx := { assumptions := a, factor := some (factor.getD Exp.one) } }
        (← rs.paramActivation)
    pure ((List.range g.ins.length).map edge, use)
  let (pass, attains) := built.toOption.getD ([], none)
  { ins := g.ins, out := g.out, param := g.param, loss := g.loss, grad := routeGrad c j g, pass, attains }

/-- The nodes of the update-attainment decision, one per op. -/
def gradNodes (c : Cert) : List (Gradient.Node Source) := c.ops.mapIdx (gradNode c)

/-- A counted path needs the statement globally or at every live use of its consumer.
    Index the uncovered parameters once per pass; termMomentRests already excludes decisions. -/
def momentChecks (c : Cert) : Overlap.ByName (List Source → Bool) :=
  let stated := Overlap.members ((c.statedAt.filter (·.1 == Generated.sumTermMoments)).map (·.2))
  let missing := Overlap.members ((c.ops.filter fun g => g.live && !stated g.out).filterMap (·.param))
  let whole := c.stated.contains Generated.sumTermMoments
  ⟨fun p ps => whole || !missing p || !(ps.any (·.premise == Generated.sumTermMoments))⟩

/-- The parameters whose update the core shows attained (`Gradient.updateAttained`). -/
def attainedUpdates (c : Cert) : List (String × List Source) :=
  let ns := gradNodes c
  let covers := momentChecks c
  (ns.filterMap (·.param)).eraseDups.filterMap fun p =>
    ((Gradient.updateAttained ns p).filter (covers p)).map (p, ·)

end TensorEngine.Core.Cert
