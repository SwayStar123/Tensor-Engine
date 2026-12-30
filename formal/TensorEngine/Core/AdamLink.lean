/- Check a local Code derivation by dataflow. Metadata never selects a program. -/
import TensorEngine.Core.AdamLinkTerms
import TensorEngine.Core.AdamCompileRows

namespace TensorEngine.Core.AdamCompile
namespace Link
open Term
deriving instance DecidableEq for Term.Ix, Term.Val

variable (k : Kernel) (f : Floor) (t : Valued) (g : Nat → Grade) (j : Nat)

private def infer : (n : Node) → Option {d // Rule k f t g j n d}
  | .input 0 ls => if h : fits k (k.shape (some false)) ls then some ⟨_,.input h⟩ else none
  | .input 1 ls => if h : fits k (k.shape (some true)) ls then some ⟨_,.input h⟩ else none
  | .leaf [] =>
    match h : t.val j with
    | .lit _ => some ⟨_,.literal h⟩
    | .factor => some ⟨_,.factor h⟩
    | .buffer => if e : bufferOK f then some ⟨_,.buffer h e⟩ else none
    | _ => none
  | .pred _ _ =>
    match h : t.val j with
    | .pred ix => if e : fixedIx k ix then some ⟨_,.pred h e⟩ else none
    | _ => none
  | .masked => some ⟨_,.masked⟩
  | .stop _ a =>
    if h : (g a).reg || g a == .peak then some ⟨_,.stop h⟩ else none
  | .move _ [(a,axes,act)] =>
    if h : (g a).reg ∧ motion k axes act then some ⟨_,.move h.1 h.2⟩ else none
  | .ein ls args =>
    if h : (args.all fun a => (g a).reg) ∧ (t.summed ls args).all k.small then
      some ⟨_,.ein h.1 h.2⟩ else none
  | .red _ over a true =>
    if h : t.val j = .how .sum ∧ over.all k.small ∧ (g a).reg then some ⟨_,.sum h.1 h.2.1 h.2.2⟩
    else match over with
    | [l] => if h : t.val j = .how .sum ∧ k.small l ∧ g a = .mass then
        some ⟨_,.den h.1 h.2.1 h.2.2⟩ else none
    | _ => none
  | .red _ over a false =>
    if h : t.val j = .how .mean ∧ over.all k.small ∧ (g a).reg then some ⟨_,.mean h.1 h.2.1 h.2.2⟩
    else match over with
    | [l] => if h : t.val j = .how .max ∧ k.small l ∧ (g a).visible then
        some ⟨_,.max h.1 h.2.1 h.2.2⟩ else none
    | _ => none
  | .co _ "add" [a,b] =>
    if h : (g a).reg ∧ (g b).reg then some ⟨_,.add h.1 h.2⟩ else none
  | .co _ "mul" [a,b] =>
    if h : (g a).reg ∧ (g b).reg then some ⟨_,.mul h.1 h.2⟩ else none
  | .co _ "sub" [a,b] =>
    if h : (g a).visible ∧ (g b).reg then some ⟨_,.sub h.1 h.2⟩ else none
  | .co _ "neg" [a] => if h : (g a).reg then some ⟨_,.neg h⟩ else none
  | .co _ "sq" [a] => if h : (g a).reg then some ⟨_,.sq h⟩ else none
  | .co _ "rsqrt" [a] => if h : g a = .raised then some ⟨_,.rsqrt h⟩ else none
  | .co _ "sqrt" [a] => if h : g a = .raised then some ⟨_,.sqrt h⟩ else none
  | .co ls "div" [a,b] =>
    if h : (g a).reg ∧ (g b).fixed then some ⟨_,.div h.1 h.2⟩
    else if h : (g a).reg ∧ g b = .raisedRoot then some ⟨_,.inv h.1 h.2⟩
    else match hb : t.nd b with
    | .red _ [l] x true =>
      if h : g a = .mass ∧ x = a ∧ t.val b = .how .sum ∧ k.small l ∧ l ∈ ls then
        some ⟨_,.ratio h.1 (h.2.1 ▸ hb) h.2.2.1 h.2.2.2.1 h.2.2.2.2⟩ else none
    | _ => none
  | .co _ "pow" [a,b] =>
    if h : (g a).pos ∧ (g b).fixed then some ⟨_,.pow h.1 h.2⟩ else none
  | .co _ "sin" [a] => if h : (g a).fixed then some ⟨_,.sin h⟩ else none
  | .co _ "cos" [a] => if h : (g a).fixed then some ⟨_,.cos h⟩ else none
  | .co _ "where" [a,b,c] =>
    if h : (g a).fixed ∧ (g b).reg ∧ (g c).reg then some ⟨_,.select h.1 h.2.1 h.2.2⟩
    else if h : (g a).fixed ∧ (g b).reg ∧ g c = .hole then some ⟨_,.hide h.1 h.2.1 h.2.2⟩
    else none
  | .co _ "exp" [a] => if h : (g a).visible then some ⟨_,.exp h⟩ else none
  | .co _ "identity" [a] => if h : (g a).reg then some ⟨_,.id h⟩ else none
  | _ => none

def check (n : Node) : Bool :=
  n.operands.all (· < j) && n.labels.Nodup &&
    (match n with
    | .masked => true
    | .co ls _ args => args.all fun a => (t.labelsOf a).all ls.contains
    | _ => t.nodeOk j) &&
    (infer k f t g j n).any (·.val == g j)

structure Program where
  grade : Nat → Grade
  rules : ∀ i, i < t.term.nodes.size → check k f t grade i (t.nd i)
  root : t.term.root < t.term.nodes.size
  regular : (grade t.term.root).reg
  output : fits k k.layout.2 (t.labelsOf t.term.root)
  slots : ∀ b : Bool, (k.shape (some b) ≠ .fixed 0) →
    ∃ i < t.term.nodes.size, ∃ ls, t.nd i = .input b.toNat ls

def inputNode (b : Bool) : Node → Bool
  | .input a _ => a == b.toNat
  | _ => false

def compile : Except String (Program k f t) := do
  let mut gs : Array Grade := #[]
  for i in [:t.term.nodes.size] do
    let some r := infer k f t (fun j => gs.getD j .plain) i (t.nd i) |
      throw s!"no local rule at SSA {i}: {repr (t.nd i)} ({repr (t.val i)})"
    gs := gs.push r.val
  let G := fun j => gs.getD j .plain
  let ids := List.range t.term.nodes.size
  if h : ids.all (fun i => check k f t G i (t.nd i)) then
    if hr : t.term.root < t.term.nodes.size ∧ (G t.term.root).reg ∧
        fits k k.layout.2 (t.labelsOf t.term.root) then
      if hu : [false,true].all (fun b => k.shape (some b) == .fixed 0 ||
          ids.any (fun i => inputNode b (t.nd i))) then
        return ⟨G,fun i hi => List.all_eq_true.mp h i (List.mem_range.mpr hi),hr.1,hr.2.1,hr.2.2,by
          intro b hb
          have hh := List.all_eq_true.mp hu b (by cases b <;> simp)
          simp [hb,ids] at hh
          obtain ⟨i,hi,he⟩ := hh
          refine ⟨i,hi,?_⟩
          cases hn : t.nd i <;> simp [hn,inputNode] at he ⊢
          exact he⟩
      else throw "missing local input"
    else throw "unsupported output grade or panel"
  else throw "invalid local SSA references, label map or node"

theorem Program.rule (p : Program k f t) (hj : j < t.term.nodes.size) :
    Rule k f t p.grade j (t.nd j) (p.grade j) := by
  have hh := p.rules j hj
  simp only [check, Bool.and_eq_true, Option.any_eq_true, beq_iff_eq] at hh
  obtain ⟨r,_,e⟩ := hh.2
  exact e ▸ r.property

def scalarUsed (t : Valued) := (List.range t.term.nodes.size).any fun i =>
  (t.nd i matches .leaf _) && t.val i == .factor

/-- Distinguish literal and runtime contracts, including for a standalone
    site query that did not come through bindSite. -/
def floorBound (s : Site) (t : Valued) (floor : Floor) : Bool :=
  match s.g.fields.lookup "adFloor", floor with
  | some "runtime", .runtime => true
  | some v, .fixed q _ => (Cert.rat v).toOption == some q
  | none, _ => !(List.range t.term.nodes.size).any fun i => match t.nd i with
    | .co _ "rsqrt" _ | .co _ "sqrt" _ => true
    | .leaf _ => t.val i == .buffer
    | _ => false
  | _, _ => false

def layoutOf (axis : String) (s : Site) (t : Valued) : Except String Kernel := do
  let vs := ((Rules.Protocol.str s.g.fields "vd").splitOn ";").toArray
  unless vs.size == t.term.labels.size do throw "vd length"
  let ax ← vs.mapIdxM (axisOf s t axis)
  return ⟨fun i => ax.getD i (.fixed 0),s.xs,s.y⟩

structure Match (axis : String) (s : Site) (floor : Floor) where
  kernel : Kernel
  vt : Valued
  source : Netsor.termOf s.g = some vt
  layout : layoutOf axis s vt = .ok kernel
  shape : (s.xs,s.y) = kernel.layout
  factor : s.g.factor = if scalarUsed vt then some (some []) else none
  bound : floorBound s vt floor
  program : Program kernel floor vt

def resolve (axis : String) (s : Site) (floor : Floor) : Except String (Match axis s floor) := do
  match h : Netsor.termOf s.g with
  | none => throw "bad vt"
  | some t =>
    match hk : layoutOf axis s t with
    | .error msg => throw msg
    | .ok k =>
      unless t.vals.size == t.term.nodes.size && s.g.param.isNone &&
          s.g.encs == List.replicate s.xs.length "_" &&
          ["vt","vd","adFloor"].all (fun a => (s.g.fields.filter (·.1 == a)).length ≤ 1) do
        throw "local valuation, parameter or encoding"
      if hsh : (s.xs,s.y) = k.layout then
        if hf : s.g.factor = (if scalarUsed t then some (some []) else none) then
          if hb : floorBound s t floor then
            return ⟨k,t,h,hk,hsh,hf,hb,← compile k floor t⟩
          else throw "missing or conflicting adFloor"
        else throw "nonconstant or missing factor"
      else throw "inconsistent shape"

/-- Extents to tile on the width ray. A head count itself must divide into
    whole bundles, including at the unexpanded input of a repeat. -/
def growing : Shape → List Nat
  | .fixed _ => []
  | .stream d | .heads d _ | .scores d => [d]

def extents (p : Plan) : List Nat :=
  p.layers.toList.flatMap fun l => (l.y :: l.xs).flatMap growing

def blockWidth (p : Plan) := (extents p).foldr Nat.gcd 0

def resolved (axis : String) (l : Layer) :=
  (headKind l).isSome && (resolve axis l.toSite l.floor).toOption.isSome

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
    | some i =>
      let l := p.layers[i]
      let .error why := Link.resolve axis l.toSite l.floor | throw "internal: resolved"
      throw (atOp i l.g why)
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
      · split at ok
        · cases ok
          rfl
        · dsimp only at ok
          split at ok <;> cases ok
      · cases ok)

/-- For a concrete (not universally quantified) network, require the
    actual score multiplier. The monomial 1 is *not* this scalar.
    No extra field on sites that do not use a scalar factor leaf. -/
def Link.multiplier (l : Layer) : Option Rat := do
  if (headKind l).isSome && l.g.factor.isSome then
    let [(_,v)] := l.g.fields.filter (·.1 == "adFactor") | none
    (Cert.rat v).toOption
  else
    guard (l.g.fields.lookup "adFactor").isNone
    return 0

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
  | some i => .error (atOp i (b.plan.layer i).g "missing, stray, duplicate or invalid bound adFactor")

def compileBound (c : Cert.Cert) := (compileLinked c).bind bindFactors

end TensorEngine.Core.AdamCompile
