/- Lower witnesses at the solved point. A change pair reads exact, unassisted forward scales
   and only updates shown live and attained. -/
import TensorEngine.Core.Attained
import TensorEngine.Core.Divisor

namespace TensorEngine.Core.Cert

open TensorEngine.Rules TensorEngine.Solver

def cancellationPremise : String := "attained change not cancelled"

def statedFact (c : Cert) (p : String) : Bool :=
  c.stated.contains p && (c.decided.lookup p).isNone

/-- All four recipe channels contribute to the count, including emissions before lower replay drops. -/
def changeCalls (c : Cert) (j : Nat) : List Nat :=
  (callChannels "D").flatMap fun ch => recipeCalls c ("D" ++ ch) j ch

def soleChange (c : Cert) (rs : List Replay) (j : Nat) : Bool :=
  let runs := (changeCalls c j).mapM fun k => (rs.getD k (.error "")).toOption
  (callChannels "D").all (fun ch => !(recipeCalls c ("D" ++ ch) j ch).isEmpty) &&
    runs.any fun rps => (rps.map fun rp => rp.terms.length + rp.effects.emits.length).sum == 1

/-- Delta readings, including direct routes, need attained roles even for a non-upper claim. -/
def deltaAttained (c : Cert) (g : GOp) (rp : Replayed) : Bool :=
  let claims := ("passthrough" :: rp.witnessClaims).eraseDups
  !(variants g).isEmpty && (variants g).all fun v =>
    let rows := claims.flatMap fun claim => readingRows g "delta" claim v Option.none
    !rows.isEmpty && rows.all fun r => rows.any fun a => a.claim == r.claim && a.role == r.role &&
      a.attained && (a.premise.isEmpty || statedFact c a.premise)

/-- Recipe changes eligible as lower witnesses, before checking their variable reads. -/
def changePairs (lower : Lower) (c : Cert) (rs : List Replay) (j : Nat) (g : GOp)
    (channels : List String) : List (Row × Row) :=
  if !statedFact c cancellationPremise && !soleChange c rs j then [] else
    (changeCalls c j).flatMap fun k =>
      match (c.calls[k]?).bind fun call => (lower k call).toOption with
      | none => []
      | some rp =>
        if liveUpdate c k || !rp.attained || !deltaAttained c g rp ||
            (unstated c (restsOn c j rp.witnessClaims)).isSome then []
        else (inChannels channels rp).filterMap (operandRows c [])

def pairForm (p : Row × Row) : Form := p.1.form ++ p.2.form

/-- A parameter scale or multiplier, with updates read only on attained gradient paths. -/
def parameterRead (c : Cert) (i : Nat) : Bool :=
  (c.vars[i]?).any fun (k, t) => free k && (k != "mu" || c.updated.contains t)

/-- Own terms with every forward variable substituted at its attained value. -/
def ownValues (lower : Lower) (c : Cert) (rs : List Replay) (ss : Scales) (j : Nat) (g : GOp) : List Rat :=
  (changePairs lower c rs j g ["shared", "local"]).filterMap fun p => do
    guard ((pairForm p).all fun (i, _) => parameterRead c i || (c.vars[i]?).any (·.1 == "F"))
    let _ ← (checkReads c ss (pairForm p)).toOption
    pure (valueAt (scalePoint c ss) p)

/-- A full or partial absorption mark disqualifies a change at this use. -/
def regimeChanges (lower : Lower) (c : Cert) (rs : List Replay) (ss : Scales) (g : GOp) (r : Regime) : List Rat :=
  match r.input with
  | none => (do
      let p ← (g.node c).param
      guard (c.updated.contains p)
      let v ← varOf c "mu" p
      pure (c.lp.at v) : Option Rat).toList
  | some i => if g.absorbed.getD i true then [] else
    (List.range c.ops.length).flatMap fun j => match c.ops[j]? with
      | some src => if g.ins[i]? == some src.out then ownValues lower c rs ss j src else []
      | none => []

end TensorEngine.Core.Cert
