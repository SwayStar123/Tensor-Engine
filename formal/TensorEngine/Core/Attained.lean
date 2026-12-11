/- Which claims a replay's results rest on (`usedExpr`, as the engine logs them) and whether each is attained
   (`attainedAt`; `Core/Cert.lean`'s `replay` reads both).

   A claim reading at an op is attained (`claims.attainment.Unattained`: it reaches its terms as a lower bound) unless the
   claim's unattainment is the op's decision (`Claim.unattained`), or it is an UPPER claim one of whose terms has, among
   `positivity.ATTAINS`' rows of the op's kind, direction and variant naming only its operands, none or one that is not
   exact, lower or conditional with no structural gate, or whose premise is not stated (`Generated/Readings.lean`). The
   op's variant (an activation's subgaussian or nonpositive reading) is decided by the engine: every variant of its `fn`
   must attain the reading. -/
import TensorEngine.Core.CertData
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
  | _ => some []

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
    binding's only where a reference uses it (`lets`), a requirement's all (none reaches a term, their premises are
    still demanded); what is emitted or read as a regime always counts, as does a branch left after specialization. -/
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
  | .regime a b _ => ((usedExpr env lets a).join (usedExpr env lets b) true).sent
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

/-- The table's rows for term `t` of `claim` read by op `g` in `direction` under `variant`. -/
def readingRows (g : GOp) (direction claim variant : String) (t : Nat) : List Generated.Reading :=
  Generated.readings.filter fun r => r.kind == Protocol.str g.fields "kind" "_" && r.direction == direction &&
    r.claim == claim && r.variant == variant && r.term == t && r.operands.all (operandNames g).contains

/-- `claim`'s reading by op `g` in `direction` is attained under every variant the op may take, on stated premises. -/
def attainedAt (c : Cert) (g : GOp) (direction claim : String) : Bool :=
  let stated := fun (p : String) => p.isEmpty || c.statedFor g.out p && (c.decided.lookup p).isNone
  !Generated.unattainedClaims.contains claim && match Generated.upperClaims.lookup claim with
  | Option.none => true
  | some n => !(variants g).isEmpty && (variants g).all fun v => (List.range n).all fun t =>
      let rows := readingRows g direction claim v t
      !rows.isEmpty && rows.all fun r => r.attained && stated r.premise

end TensorEngine.Core.Cert
