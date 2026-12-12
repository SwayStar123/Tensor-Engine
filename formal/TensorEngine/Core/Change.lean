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

/-- A lower witness cannot use the divisor premise, even transitively. -/
def unassisted (c : Cert) : Cert := { c with stated := c.stated.filter (· != divisorPremise) }

def statedReplay (c : Cert) (r : Replay) : Replay := do
  let rp ← r
  if let some why := unstated c (restsOn c rp.op rp.witnessClaims) then throw why
  pure rp

def attainedScales (c : Cert) (rs : List Replay) : Scales :=
  scales (unassisted c) (rs.map (statedReplay c))

def grownPremise : String := "grown-map attainment"

/-- The moving starts and updates counted by `solve._accumulation_checked`, in graph order.
    A stream op is its named start or an update. -/
def singleSummand (c : Cert) (stream : String) : Bool :=
  let (_, n) := c.ops.foldl (init := (([] : List String), 0)) fun (moving, n) g =>
    let moves := !g.stream.isEmpty || g.trainable || (g.ins.take g.encs.length).any moving.contains
    let counts := g.stream == stream && (g.out != stream || g.ins.head?.any moving.contains)
    (if moves then g.out :: moving else moving, if counts then n + 1 else n)
  n ≤ 1

/-- An attained lower bound for a D or stream variable, with the streams its derivation used. -/
structure Change where
  index : Nat
  value : Rat
  streams : List String

def bestChange (known : List Change) (i : Nat) : Option Change := do
  let choices := known.filter (·.index == i)
  let q ← (choices.map (·.value)).max?
  choices.find? (·.value == q)

/-- A positive read can use a previous lower bound. Never feed a stream back to itself. -/
def changeRead (c : Cert) (known : List Change) (stream : String) (e : Nat × Rat) : Bool :=
  parameterRead c e.1 || (c.vars[e.1]?).any (·.1 == "F") ||
    (0 < e.2 && (bestChange known e.1).any fun b => !b.streams.contains stream)

def changePoint (c : Cert) (ss : Scales) (known : List Change) (i : Nat) : Rat :=
  if parameterRead c i || (c.vars[i]?).any (·.1 == "F") then scalePoint c ss i
  else ((bestChange known i).map (·.value)).getD 0

def changeSources (known : List Change) (stream : String) (f : Form) : List String :=
  let deps := f.flatMap fun (i, _) => ((bestChange known i).map (·.streams)).getD []
  (if stream.isEmpty then deps else stream :: deps).eraseDups

def changeOwner (c : Cert) (g : GOp) (i : Nat) : Bool :=
  ownedBy c g i && (c.vars[i]?).any fun (k, _) =>
    if g.stream.isEmpty then k.startsWith "D" else
      (k == "S" || k == "Sprop") && statedFact c grownPremise && singleSummand c g.stream

/-- Each change term reads both signs of F at attained scales. Other changes come only from earlier
    entries: neither a free LP bound nor a stream's direct or indirect self-read gives a witness. -/
def changeStep (lower : Lower) (c : Cert) (rs : List Replay) (ss : Scales) (known : List Change)
    (j : Nat) (g : GOp) : List Change :=
  (List.range c.vars.length).flatMap fun i =>
    if !changeOwner c g i then [] else
    let channels := channelsOf (c.vars.getD i ("", "")).1
    (changePairs lower c rs j g channels).filterMap fun p => do
      let f := pairForm p
      guard (f.all (changeRead c known g.stream))
      let _ ← (checkReads c ss f).toOption
      pure ⟨i, valueAt (changePoint c ss known) p, changeSources known g.stream f⟩

def changesAt (lower : Lower) (c : Cert) (rs : List Replay) : List Change :=
  let ss := attainedScales c rs
  (List.range c.ops.length).foldl (init := []) fun known j => match c.ops[j]? with
    | some g => known ++ changeStep lower c rs ss known j g
    | none => known

/-- Each forward term must be met by a witnessed inherited alternative, not a carried upper bound. -/
def inheritedMet (c : Cert) (bounds : List Change) (g : GOp) (fs : List Exp) : Bool :=
  fs.all fun f => (termRow c.axis (f.sub g.budget) []).any fun r =>
    ["prop", "prop_grown"].any fun ch => (varOf c ("D" ++ ch) g.out).any fun i =>
      (bestChange bounds i).any fun b => residual r c.lp.at ≤ b.value

end TensorEngine.Core.Cert
