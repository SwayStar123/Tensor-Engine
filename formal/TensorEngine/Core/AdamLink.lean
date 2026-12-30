/- A proof-carrying fixed-panel linker. A score leaf supplies a *scalar*
   in the valued environment, not the exponent stored in g.factor.
   Resolution is uniform in these scalars; binding them is a separate step. -/
import TensorEngine.Core.AdamLinkTerms
import TensorEngine.Core.AdamCompileRows

namespace TensorEngine.Core.AdamCompile
namespace Link

open Rules Term

private def candidates (s : Site) (t : Valued) : List Kernel :=
  match s.xs, s.y with
  | [.stream _], .heads h d => [.split h d]
  | [.heads h d], .stream _ => [.join h d]
  | [.heads h d], .heads j _ =>
    let ks := [Kernel.norm h d, .expand h d (j/h)]
    match t.val 2, t.val 4 with
    | .lit scale, .lit base => .turn h (d/2) scale base :: ks
    | _, _ => ks
  | [.heads h d, .heads ..], .scores _ => [.score h d]
  | [.scores h], .scores _ => [.causal h]
  | [.scores h, .heads _ d], .heads .. => [.attend h d]
  | _, _ => []

def Kernel.valid : Kernel → Bool
  | .turn h m _ b => 0 < h && 0 < m && 0 < b
  | .causal h => 0 < h
  | .expand h d g => 0 < h && 0 < d && 0 < g
  | .norm h d | .join h d | .split h d | .score h d | .attend h d => 0 < h && 0 < d

private def nameOf (t : Valued) (j : Nat) : String :=
  match (labelOf t.term j).extent with
  | .dim n => n
  | _ => ""

/-- Check the power on every label, not just the first feature of the output. -/
def powers (axis : String) (s : Site) (t : Valued) : Bool :=
  let sizes := (Rules.Protocol.str s.g.fields "vd").splitOn ";"
  sizes.length == t.term.labels.size && (sizes.zip t.term.labels.toList).all fun (v,l) =>
    match l.extent with
    | .dim x => !x.isEmpty && (Rules.Protocol.parseMono v).toOption == some [(axis,1)]
    | .lit _ => v == "1"
    | _ => v == "_"

def safe (axis : String) (s : Site) (floor : Rat) (k : Kernel) (t : Valued) : Bool :=
  k.valid && powers axis s t && 0 < floor &&
  ["vt","vd","adFloor"].all (fun f => (s.g.fields.filter (·.1 == f)).length ≤ 1) &&
  s.g.param.isNone && s.g.encs == List.replicate s.xs.length "_" &&
  match k with
  | .norm .. => (Cert.rat (Rules.Protocol.str s.g.fields "adFloor")).toOption == some floor &&
      s.g.factor.isNone
  | .score .. => s.g.factor == some (some [])
  | _ => s.g.factor.isNone

structure Match (axis : String) (s : Site) (floor : Rat) where
  kernel : Kernel
  name : Nat → String
  source : Netsor.termOf s.g = some (kernel.wire name)
  shape : (s.xs, s.y) = kernel.layout
  ok : safe axis s floor kernel (kernel.wire name)

def resolve (axis : String) (s : Site) (floor : Rat) : Option (Match axis s floor) :=
  match h : Netsor.termOf s.g with
  | none => none
  | some t =>
    let name := nameOf t
    (candidates s t).findSome? fun k =>
      if hl : (s.xs, s.y) = k.layout then
        if he : t = k.wire name then
          if hs : safe axis s floor k t then
            some ⟨k, name, by rw [h,he], hl, he ▸ hs⟩
          else none
        else none
      else none

/-- Extents to tile on the width ray. A head count itself must divide into
    whole bundles, including at the unexpanded input of a repeat. -/
def growing : Shape → List Nat
  | .fixed _ => []
  | .stream d | .heads d _ | .scores d => [d]

def extents (p : Plan) : List Nat :=
  p.layers.toList.flatMap fun l => (l.y :: l.xs).flatMap growing

def blockWidth (p : Plan) := (extents p).foldr Nat.gcd 0

def resolved (axis : String) (l : Layer) :=
  (headKind l).isSome && (resolve axis l.toSite l.floor).isSome

end Link

/-- Unlike Closed (the head-free fragment), Linked carries the actual
    checked local calls. No assumption of the existence of an external
    implementation. The factors in vt are universally quantified. -/
structure Linked (axis : String) where
  plan : Plan
  linked : missingWith plan (Link.resolved axis) = none
  batch : 0 < plan.run.seq ∧ plan.run.ids.size % plan.run.seq = 0

def link (axis : String) (p : Plan) : Except String (Linked axis) := do
  if hb : 0 < p.run.seq ∧ p.run.ids.size % p.run.seq = 0 then
    match h : missingWith p (Link.resolved axis) with
    | none => return ⟨p,h,hb⟩
    | some i => throw (atOp i p.layers[i].g "unmatched valued bundle or layout")
  else throw "bad batch layout"

def compileLinked (c : Cert.Cert) : Except String (Linked c.axis) :=
  (compileOpen c).bind (link c.axis)

def Linked.origin {c : Cert.Cert} {b : Linked c.axis} (ok : compileLinked c = .ok b) :
    b.plan.Origin c :=
  Plan.origin (by
    unfold compileLinked at ok
    cases hp : compileOpen c with
    | error => simp [hp, Except.bind] at ok
    | ok p =>
      rw [hp] at ok
      change link c.axis p = .ok b at ok
      unfold link at ok
      split at ok
      · split at ok <;> cases ok
        rfl
      · cases ok)

/-- For a concrete (not universally quantified) network, require the
    actual score multiplier. The monomial 1 is *not* this scalar.
    No extra field on sites that do not use a scalar factor leaf. -/
def Link.multiplier (l : Layer) : Option Rat := do
  if (headKind l).isSome && l.g.factor.isSome then
    let [(_,v)] := l.g.fields.filter (·.1 == "adFactor") | none
    (Cert.rat v).toOption
  else return 0

structure Bound (axis : String) extends Linked axis where
  supplied : ∀ i : plan.Key, (Link.multiplier (plan.layer i)).isSome

def Bound.scalar {axis : String} (b : Bound axis) (i : b.plan.Key) : Rat :=
  (Link.multiplier (b.plan.layer i)).get (b.supplied i)

def bindFactors {axis : String} (b : Linked axis) : Except String (Bound axis) :=
  match h : (List.finRange b.plan.layers.size).find? fun i =>
      (Link.multiplier (b.plan.layer i)).isNone with
  | none => .ok ⟨b,fun i => by
      have hh := List.find?_eq_none.mp h i (by simp)
      simpa [Option.isSome_iff_ne_none] using hh⟩
  | some i => .error (atOp i (b.plan.layer i).g "missing, duplicate or invalid bound adFactor")

def compileBound (c : Cert.Cert) := (compileLinked c).bind bindFactors

end TensorEngine.Core.AdamCompile
