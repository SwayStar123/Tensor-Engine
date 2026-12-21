/- Slot algebra of a scalar program. The linear maps include movement and finite sums; products include
   contractions. A scope is one raw slot, or all slots together (not the union of individual oddness). -/
import TensorEngine.Core.ScalarApi
import TensorEngine.Core.SlotPolynomial

namespace TensorEngine.Core.Slots
open Scalar Protocol

inductive D where
  | fixed | linear | odd | even | unknown
  deriving DecidableEq, Inhabited

def D.negates : D → Bool
  | .linear | .odd => true
  | _ => false

def D.sum : D → D → D
  | .fixed, .fixed => .fixed
  | .linear, .linear => .linear
  | .even, .even | .fixed, .even | .even, .fixed => .even
  | .linear, .odd | .odd, .linear | .odd, .odd => .odd
  | _, _ => .unknown

def D.product : D → D → D
  | .fixed, d | d, .fixed => d
  | .unknown, _ | _, .unknown => .unknown
  | .even, .even => .even
  | .even, _ | _, .even => .odd
  | _, _ => .even

def D.apply (odd : Bool) : D → D
  | .fixed => .fixed
  | .even => .even
  | .linear | .odd => if odd then .odd else .unknown
  | .unknown => .unknown

structure Evidence where
  mapped : Bool
  storageView : Bool
  ids : List Nat
  acts : Array (Bool × Bool × Bool) -- registry contracts: odd, monotone, one-signed
  features : List Nat
  keys : List Nat
  positions : List Nat
  singleton : List Nat
  factors : List Nat
  predicates : List Nat
  cats : List (Nat × Nat)
  sizes : Array Nat
  counts : Array Nat
  boundAxes : List Nat -- an explicit extent or an attribute binding, not a trailing payload axis
  own : List Nat
  inputShapes : List Nat
  rms : Bool
  l2 : Bool
  deriving Inhabited

def node (ns : Array Node) (i : Nat) : Node := ns[i]?.getD ⟨.unsupported, []⟩

def zero (n : Node) : Bool := match n.op with
  | .const q => q == 0
  | _ => false

def leaf (active mapped : Bool) : D :=
  if !active then .fixed else if mapped then .unknown else .linear

def get (st : Array D) (i : Nat) := st[i]?.getD D.unknown

def combine (st : Array D) (f : D → D → D) (args : List Nat) :=
  args.tail.foldl (fun d i => f d (get st i)) (get st (args.headD st.size))

def transfer (ns : Array Node) (e : Evidence) (active : Nat → Bool) (state : D)
    (st : Array D) (n : Node) : D :=
  let i := n.args.headD st.size
  let j := n.args.getD 1 st.size
  let k := n.args.getD 2 st.size
  let x := get st i
  let y := get st j
  let generic := if n.args.length == 1 then D.apply false x
                 else if n.args.all (fun a => get st a == .fixed) then D.fixed else D.unknown
  match n.op with
  | .input a _ => leaf (active a) (e.ids.contains a)
  | .param a _ => leaf (active a) e.mapped
  | .state => state
  | .loop => .unknown -- handled only at the root by scan
  | .alias | .stop | .fold | .copy | .radix | .patch => x
  | .cat => combine st D.sum n.args
  | .ein => combine st D.product n.args
  | .sharedMul => x.product y
  | .co fn =>
    if fn == "add" || fn == "sub" then x.sum y
    else if fn == "mul" then x.product y
    else if fn == "sq" then x.product x
    else if fn == "abs" then .apply false (x.product x)
    else if fn == "div" then (D.apply false y).product x
    else if fn == "where" then
      let z := get st k
      let mask := D.apply false x
      if zero (node ns j) then mask.product z
      else if zero (node ns k) then mask.product y
      else (mask.product y).sum (mask.product z)
    else if fn == "neg" || fn == "identity" then x
    else if n.args.length == 1 then .apply (e.acts[st.size]?.getD default).1 x
    else generic
  | .red how .. => if how == "sum" || how == "mean" then x else generic
  | .unsupported => if n.args.length == 1 then .apply false x else .unknown
  | .sel .. | .partialSel .. | .clamp .. => .apply false x
  | .const .. | .mask | .epsilon | .draw | .leaf .. | .relation .. => .fixed

/-- Each state hypothesis costs one linear sweep, never a recursive traversal of shared operands. -/
def sweep (ns : Array Node) (e : Evidence) (a : Nat → Bool) (state : D) (nodes : List Node) :=
  nodes.foldl (fun st n => st.push (transfer ns e a state st n)) #[]

def run (p : Program) (e : Evidence) (a : Nat → Bool) (s : D) :=
  sweep p.nodes.toArray e a s p.nodes

def scan (p : Program) (e : Evidence) (a : Nat → Bool) (next out : Nat) : D :=
  let f := run p e a .fixed
  let l := run p e a .linear
  if get f next == .fixed then get f out
  else if get l next == .linear then get l out else .unknown

def degree (p : Program) (e : Evidence) (a : Nat → Bool) : D :=
  match p.nodes.getLast? with
  | some ⟨.loop, [next, out]⟩ => scan p e a next out
  | _ => get (run p e a .unknown) (p.nodes.length - 1)

def individual (p : Program) (e : Evidence) (i : Nat) := degree p e (· == i)

def joint (p : Program) (e : Evidence) := degree p e (fun _ => true) == .linear


/-- A common numbering for the input slots and the parameter (index arity). -/
structure Diagram where
  p : Program
  e : Evidence
  ns : Array Node
  deriving Inhabited

def diagram (p : Program) (e : Evidence) : Diagram := ⟨p, e, p.nodes.toArray⟩

namespace Diagram
variable (t : Diagram)
def atN (i : Nat) := node t.ns i
def ls (i : Nat) := t.p.labels[i]?.getD []
def root := t.ns.size - 1
def arg (q j : Nat) := (t.atN q).args.getD j t.ns.size
def input (q : Nat) : Option Nat := match (t.atN q).op with
  | .input a _ => some a
  | _ => none
def param (q : Nat) : Bool := match (t.atN q).op with
  | .param .. => true
  | _ => false
def co (q : Nat) (fn : String) : Bool := match (t.atN q).op with
  | .co f => f == fn
  | _ => false
def product (q : Nat) : Bool := match (t.atN q).op with
  | .co "mul" | .sharedMul => true
  | _ => false
def ein (q : Nat) : Bool := match (t.atN q).op with
  | .ein => true
  | _ => false
/-- Axis of a normalized exponential, with identical numerator and summand. -/
def normalizer (n : Node) : Option Nat :=
  match n with
  | ⟨.co "div", [i,j]⟩ =>
    match t.atN j with
    | ⟨.red "sum" [l] .., [k]⟩ => if i == k && t.co i "exp" then some l else none
    | _ => none
  | _ => none

def unitWeight (n : Node) := (t.normalizer n).any t.e.singleton.contains

def sources (st : Array (List Nat)) (n : Node) : List Nat :=
  if t.unitWeight n then [] else match n.op with
  | .input i _ | .param i _ => [i]
  | _ => (n.args.flatMap (fun j => st[j]?.getD [])).eraseDups

def support (ns : List Node) : Array (List Nat) := ns.foldl (fun st n => st.push (t.sources st n)) #[]

/-- A coefficient incidence between two operands. Mode determines whether the parameter
    multiplies the value entrywise or contributes to the weights of a mixture. -/
inductive Mode where
  | point | weighted | selection | recurrent
  deriving DecidableEq

structure Link where
  site : Nat
  value : Nat
  weight : Nat
  mode : Mode

def carries (q i : Nat) :=
  ((t.ls q).filter t.e.features.contains).getLast?.any (t.ls i).contains

/-- The value carries the payload rather than the normalized or selected weight. If
    indistinguishable both directions are retained. -/
def orientations (q i j : Nat) (m : Mode) : List Link :=
  let ij := Link.mk q i j m
  let ji := Link.mk q j i m
  let target := fun a b => (t.ls q).any fun l =>
    t.e.features.contains l && t.e.boundAxes.contains l && (t.ls a).contains l && !(t.ls b).contains l
  if (t.normalizer (t.atN i)).isSome then [ji]
  else if (t.normalizer (t.atN j)).isSome then [ij]
  else if t.ein q && target i j && !target j i then [ji]
  else if t.ein q && target j i && !target i j then [ij]
  else if t.carries q i && !t.carries q j then [ij]
  else if t.carries q j && !t.carries q i then [ji]
  else if t.ein q && (t.ls i).any t.e.positions.contains && !(t.ls j).any t.e.positions.contains then [ji]
  else if t.ein q && (t.ls j).any t.e.positions.contains && !(t.ls i).any t.e.positions.contains then [ij]
  else [ij,ji]

def links (q : Nat) : List Link :=
  match t.atN q with
  | ⟨.co "where", [c,i,j]⟩ => [⟨q,i,c,.selection⟩, ⟨q,j,c,.selection⟩]
  | ⟨.co "mul", [i,j]⟩ | ⟨.sharedMul, [i,j]⟩ => t.orientations q i j .point
  | ⟨.ein, [i,j]⟩ => t.orientations q i j .weighted
  | _ => []

abbrev Support := Array (List Nat)
def src (s : Support) (q : Nat) := s[q]?.getD []

def candidates (s : Support) : List Link :=
  let qs := List.range t.ns.size
  match t.atN t.root with
  | ⟨.loop, [step, out]⟩ => qs.filterMap fun i => match (t.atN i).op with
    | .alias => if t.ls i == t.ls out && (src s step).any (src s i).contains then
        some ⟨t.root,i,t.root,.recurrent⟩ else none
    | _ => none
  | _ => qs.flatMap t.links

def gatesAt (s : Support) (l : Link) : List Nat :=
  if l.mode == .point && src s l.weight == [t.p.arity] then
    (src s l.value).filter (· != t.p.arity)
  else []

def pairsAt (s : Support) (l : Link) : List (Nat × Nat) :=
  let fs := src s l.weight
  if fs == [t.p.arity] then [] else
  match src s l.value with
  | [v] => if v == t.p.arity || (l.mode != .recurrent && fs.contains v) then []
    else (fs.filter (· != v)).map (v, ·)
  | _ => []

def stripped :=
  let q := t.root
  if t.product q && t.e.factors.contains (t.arg q 1) then t.arg q 0 else q

def score :=
  let q := t.stripped
  let i := t.arg q 0
  let j := t.arg q 1
  let free := t.ls q
  t.p.arity == 2 && t.ein q && (t.atN q).args.length == 2 &&
    (t.input i).isSome && (t.input j).isSome && t.input i != t.input j &&
    free.any (fun l => t.e.positions.contains l && (t.ls i).contains l && !(t.ls j).contains l) &&
    free.any (fun l => t.e.keys.contains l && (t.ls j).contains l && !(t.ls i).contains l) &&
    (t.ls i).any (fun l => t.e.features.contains l && (t.ls j).contains l && !free.contains l) &&
    (List.range t.p.arity).all (fun a => individual t.p t.e a == .linear)

def gates :=
  let s := t.support t.p.nodes
  ((t.candidates s).flatMap (t.gatesAt s)).eraseDups

def pairs :=
  let s := t.support t.p.nodes
  if t.score then [] else ((t.candidates s).flatMap (t.pairsAt s)).eraseDups

/-- A direct parameter, its zero-filled linear crop, or a coordinate predicate
    selecting a table row. Excludes random coefficients, gains and value maps. -/
def image (j : Nat) :=
  let w := t.arg j 0
  match (t.atN j).op with
  | .param .. => true
  | .patch | .copy => t.param w
  | .ein => (t.atN j).args.length == 2 && t.e.predicates.contains w && t.param (t.arg j 1)
  | _ => false

def adds :=
  let q := t.root
  let i := t.arg q 0
  let j := t.arg q 1
  t.co q "add" && (t.ls i == t.ls q) && !t.e.mapped && t.image j && (t.input i).any fun a =>
    t.p.arity == 1 && get (run t.p t.e (· == a) .unknown) j == .fixed &&
    get (run t.p t.e (· == t.p.arity) .unknown) j == .linear

/-- The parameter uses output coordinates directly, not through a view or a gather. -/
def rawPorts (i j : Nat) :=
  t.input i == some 0 && t.ls i == t.ls t.root && t.param j && (t.ls j).all (t.ls t.root).contains

def rawShift :=
  let i := t.arg t.root 0
  let j := t.arg t.root 1
  t.co t.root "add" && t.p.arity == 1 && !t.e.storageView &&
    (t.rawPorts i j || t.rawPorts j i)

/-- Only a pointwise sum in the very same coordinates can carry the common
    slice without a separate transport proof. -/
def plain :=
  let q := t.root
  let i := t.arg q 0
  let j := t.arg q 1
  t.co q "add" && t.p.arity == 2 && (t.input i).isSome && (t.input j).isSome &&
    t.input i != t.input j && t.ls i == t.ls q && t.ls j == t.ls q && joint t.p t.e

/-- Recognize a single parameter action through linear gathers and packing. -/
def view (q : Nat) : Bool :=
  match (t.atN q).op with
  | .patch | .copy | .radix => true
  | _ => false

def base (q : Nat) : Nat :=
  (List.range t.ns.size).foldl (fun i _ => if t.view i then t.arg i 0 else i) q

def matrix :=
  let q := t.base t.stripped
  let a := t.arg q 0
  let w := t.arg q 1
  !t.e.mapped && t.ein q && (t.atN q).args.length == 2 && t.param w &&
    (t.input (t.base a)).isSome &&
    (t.ls w).any (fun l => (t.ls a).contains l && !(t.ls q).contains l) &&
    (t.ls w).any (fun l => !(t.ls a).contains l && (t.ls q).contains l)

def shift := t.plain || t.adds

def activation :=
  match t.atN t.root with
  | ⟨.co _, [a]⟩ => (t.input a).isSome
  | _ => false

def keepsSign (own : Bool) :=
  let laws := t.e.acts[t.root]?.getD default
  (!own && (t.matrix || t.shift)) || (t.activation && laws.2.1 && (!own || laws.2.2))

/-- The two certified radial laws require the very same numerator, without centring or groups. -/
def scalarConst (q : Nat) :=
  match (t.atN q).op with
  | .const _ | .epsilon => (t.ls q).isEmpty
  | _ => false

def stripGain (q : Nat) :=
  let b := t.arg q 1
  if t.product q && (t.param b || t.scalarConst b) then t.arg q 0 else q

def radial : List Nat :=
  let q := t.stripGain (t.stripGain t.root)
  let a := t.arg q 0
  let r := t.arg q 1
  let u := t.arg r 0
  let sum := t.arg u 0
  let sq := t.arg sum 0
  if t.product q && (t.input a).isSome && t.p.arity == 1 && t.scalarConst (t.arg u 1) &&
     t.co r "rsqrt" && t.co u "add" && t.co sq "sq" && t.arg sq 0 == a then
    match (t.atN sum).op with
    | .red how axes true _ 1 _ =>
      if (how == "sum" && t.e.l2 || how == "mean" && t.e.rms) && axes.all t.e.features.contains then axes else []
    | _ => []
  else []

inductive Action where
  | none | same | transpose | blocks (dimension : Nat)
  deriving DecidableEq

def symmetricCounts :=
  let q := t.stripped
  let i := t.arg q 0
  let j := t.arg q 1
  let left := (t.ls i).filter fun l => !(t.ls j).contains l
  let right := (t.ls j).filter fun l => !(t.ls i).contains l
  match left, right with
  | [a], [b] => !t.e.boundAxes.contains a && !t.e.boundAxes.contains b && t.e.counts[a]? == t.e.counts[b]? &&
    t.e.own.eraseDups.length ≤ 1 && (t.ls i).map (fun l => if l == a then b else l) == t.ls j
  | _, _ => false

def exchange : Action :=
  let q := t.root
  let i := t.arg q 0
  let j := t.arg q 1
  if t.p.arity == 2 && (t.product q || t.co q "add") && (t.input i).isSome &&
     (t.input j).isSome && t.input i != t.input j && t.ls i == t.ls j then .same
  else if t.score && t.symmetricCounts then .transpose
  else match (t.atN q).op, t.e.cats.lookup q with
    | .cat, some axis =>
      if t.e.features.contains axis && t.e.inputShapes.eraseDups.length == 1 &&
          (t.atN q).args.map t.input == (List.range t.p.arity).map some then
        .blocks (t.e.sizes[axis]?.getD 0)
      else .none
    | _, _ => .none

def occurrences (q dim : Nat) := (t.ls q).filter fun l => t.e.sizes[l]? == some dim

def absorbs (dim : Nat) :=
  let q := t.base t.stripped
  let i := t.arg q 0
  let w := t.arg q 1
  t.matrix && t.p.arity == 1 && q == t.stripped && (t.input i).isSome && dim != 0 &&
    (t.occurrences i dim).length == 1 &&
    (t.occurrences i dim).any (fun l => (t.ls w).contains l && !(t.ls q).contains l)

structure Reader where
  term : Diagram
  tied : Bool
  pretrained : Bool
  mapped : Bool

def allowed (rs : List Reader) : Bool :=
  match t.exchange with
  | .none => false
  | .same => true
  | .blocks dim => (t.occurrences t.root dim).length == 1 && rs.all fun r => !r.tied && !r.pretrained && !r.mapped && r.term.absorbs dim
  | .transpose => rs.isEmpty

end Diagram

def read : Parser Diagram := do
  let p ← ScalarApi.program
  let mapped ← flag
  let storageView ← flag
  let ids_ ← ids
  let acts ← repeatP (Prod.mk <$> flag <*> (Prod.mk <$> flag <*> flag)) p.nodes.length
  let features ← ids
  let keys ← ids
  let positions ← ids
  let singleton ← ids
  let factors ← ids
  let predicates ← ids
  let cats ← repeatP (Prod.mk <$> nat <*> nat) (← nat)
  let e ← Evidence.mk mapped storageView ids_ acts.toArray features keys positions singleton factors predicates cats <$>
    (List.toArray <$> ids) <*> (List.toArray <$> ids) <*>
    ids <*> ids <*> ids <*> flag <*> flag
  return diagram p e

def answer : Parser String := do
  let t ← read
  let readers ← repeatP (Diagram.Reader.mk <$> read <*> flag <*> flag <*> flag) (← nat)
  if !(← MonadState.get).isEmpty then throw "trailing slot evidence"
  let slots := (List.range (t.p.arity + 1)).map fun i => match individual t.p t.e i with
    | .linear => "l"
    | .odd => "o"
    | .even => "e"
    | _ => "-"
  let (gates, pairs) ← if t.p.nodes.all Poly.supported then do
      let some f := Poly.output t.p | throw "slot polynomial exceeds the exact expansion budget"
      if !Poly.witnessed f t.p.arity then throw "unwitnessed mixed coefficient in slot polynomial"
      pure (Poly.gates f t.p.arity, Poly.pairs f t.p.arity)
    else pure (t.gates, t.pairs)
  let flags := [joint t.p t.e, t.adds, t.score, t.allowed readers, t.plain, t.shift,
    t.keepsSign false, t.keepsSign true, t.activation, t.rawShift]
  let numbers := fun (xs : List Nat) => ",".intercalate (xs.map toString)
  return "|".intercalate [String.join slots, String.join (flags.map ScalarApi.bit), numbers gates,
    ",".intercalate (pairs.map fun (a,b) => s!"{a}:{b}"), numbers t.radial]

end TensorEngine.Core.Slots
