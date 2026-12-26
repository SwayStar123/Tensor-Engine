/- The tensors that cannot vary (`tensor_engine/constancy.py` sends the graph's same-place region): per node, whether
   its value is the same at every value of the region's atoms (its inputs, parameters' outputs and every op it does
   not read), and a closed interval holding its entries. Three readings, each sound alone:
   * an exact linear form over the atoms whose atom terms cancel (h + (1 - h));
   * an exponential of such a form, a product of exponentials adding their forms (exp(u) exp(-u));
   * entry intervals per sign of one shared root node (relu(h) relu(-h) is zero), an activation on a declared flat
     piece taking its value there.
   Soundness: `Proofs/Core/Constancy.lean` (`constant_sound`, `hull_sound`). Trusted: the nodes are the graph's ops
   entry by entry, each node's declared range and each activation's flat pieces and sign. Lean core only. -/

namespace TensorEngine.Core.Constancy

/-- A closed interval; an end `none` is unbounded. -/
structure Ival where
  lo : Option Rat
  hi : Option Rat
deriving BEq, Inhabited

/-- An interval or none, the entries of a sign branch the root never takes. -/
abbrev Branch := Option Ival

def top : Ival := ⟨none, none⟩

def point (q : Rat) : Ival := ⟨some q, some q⟩

def Ival.neg (a : Ival) : Ival := ⟨a.hi.map (- ·), a.lo.map (- ·)⟩

def addEnd : Option Rat → Option Rat → Option Rat
  | some a, some b => some (a + b)
  | _, _ => none

def Ival.add (a b : Ival) : Ival := ⟨addEnd a.lo b.lo, addEnd a.hi b.hi⟩

/-- Nonnegative (`lo ≥ 0`) or nonpositive (`hi ≤ 0`) throughout. -/
def Ival.nonneg (a : Ival) : Bool := a.lo.any (0 ≤ ·)
def Ival.nonpos (a : Ival) : Bool := a.hi.any (· ≤ 0)

def Ival.isZero (a : Ival) : Bool := a.lo == some 0 && a.hi == some 0

def Ival.mul (a b : Ival) : Ival :=
  if a.isZero || b.isZero then point 0 else
  match a.lo, a.hi, b.lo, b.hi with
  | some p, some q, some r, some s =>
    let xs := [p * r, p * s, q * r, q * s]
    ⟨some (xs.foldl min (p * r)), some (xs.foldl max (p * r))⟩
  | _, _, _, _ =>
    if (a.nonneg && b.nonneg) || (a.nonpos && b.nonpos) then ⟨some 0, none⟩
    else if (a.nonneg && b.nonpos) || (a.nonpos && b.nonneg) then ⟨none, some 0⟩
    else top

def maxEnd : Option Rat → Option Rat → Option Rat
  | some a, some b => some (max a b)
  | some a, none | none, some a => some a
  | none, none => none

def minEnd : Option Rat → Option Rat → Option Rat
  | some a, some b => some (min a b)
  | some a, none | none, some a => some a
  | none, none => none

/-- The intersection; none where it is empty. -/
def meet (a b : Ival) : Branch :=
  let lo := maxEnd a.lo b.lo
  let hi := minEnd a.hi b.hi
  match lo, hi with
  | some l, some h => if h < l then none else some ⟨lo, hi⟩
  | _, _ => some ⟨lo, hi⟩

def Ival.join (a b : Ival) : Ival :=
  ⟨if a.lo.isNone || b.lo.isNone then none else minEnd a.lo b.lo,
   if a.hi.isNone || b.hi.isNone then none else maxEnd a.hi b.hi⟩

def join : Branch → Branch → Branch
  | none, b => b
  | a, none => a
  | some a, some b => some (a.join b)

def meetB : Branch → Ival → Branch
  | none, _ => none
  | some a, b => Constancy.meet a b

def lift1 (f : Ival → Ival) : Branch → Branch := Option.map f

def lift2 (f : Ival → Ival → Ival) : Branch → Branch → Branch
  | some a, some b => some (f a b)
  | _, _ => none

/-- An activation's flat piece: on it (each end included where its flag is set) it takes `value`. -/
structure Flat where
  lo : Option Rat
  loIn : Bool
  hi : Option Rat
  hiIn : Bool
  value : Rat

/-- Whether every entry of `a` lies on the piece. -/
def Flat.covers (f : Flat) (a : Ival) : Bool :=
  (match f.lo, a.lo with
    | none, _ => true
    | some l, some x => l < x || (f.loIn && l == x)
    | some _, none => false) &&
  (match f.hi, a.hi with
    | none, _ => true
    | some h, some x => x < h || (f.hiIn && h == x)
    | some _, none => false)

def activation (nonneg : Bool) (flats : List Flat) (a : Ival) : Ival :=
  match flats.find? (·.covers a) with
  | some f => point f.value
  | none => if nonneg then ⟨some 0, none⟩ else top

/-- A node; arguments are indices of earlier nodes. -/
inductive Kind
  | atom
  | const (q : Rat)
  | scale (q : Rat) (powers : List String) (i : Nat)   -- q · ∏ powers · x_i (a power: a size factor, by name)
  | add (i j : Nat)
  | sub (i j : Nat)
  | mul (i j : Nat)
  | neg (i : Nat)
  | act (nonneg : Bool) (flats : List Flat) (i : Nat)
  | exp (i : Nat)

structure Node where
  kind : Kind
  range : Ival     -- declared: its entries lie in it

def Kind.args : Kind → List Nat
  | .atom | .const _ => []
  | .scale _ _ i | .neg i | .act _ _ i | .exp i => [i]
  | .add i j | .sub i j | .mul i j => [i, j]

/-- A form's key: an atom node (none: the constant term) and the size factors multiplying it. -/
abbrev Key := Option Nat × List String

/-- Σ coefficient · (∏ powers) · value of the key's node (1 for none). -/
abbrev Form := List (Key × Rat)

def insertTerm (x : Key × Rat) : Form → Form
  | [] => [x]
  | y :: ys => if x.1 = y.1 then (x.1, x.2 + y.2) :: ys else y :: insertTerm x ys

def Form.add (f g : Form) : Form := (g.foldr insertTerm f).filter (·.2 != 0)

def Form.scale (q : Rat) (ps : List String) (f : Form) : Form :=
  if q = 0 then [] else f.map fun t => ((t.1.1, (t.1.2 ++ ps).mergeSort (fun a b => decide (a ≤ b))), t.2 * q)

def Form.fixed (f : Form) : Bool := f.all (·.1.1.isNone)

/-- What the analysis holds of a node. -/
structure Info where
  form : Form
  expo : Option Form      -- the node is exp of this form
  root : Option Nat       -- none: `pos` and `neg` both hold everywhere
  pos : Branch            -- its entries where the root's are ≥ 0
  neg : Branch            -- its entries where the root's are ≤ 0
deriving Inhabited

def Info.hull (I : Info) : Branch := join I.pos I.neg

def Ival.point? (a : Ival) : Option Rat :=
  match a.lo, a.hi with
  | some l, some h => if l = h then some l else none
  | _, _ => none

/-- The branches of input `i` (info `I`) read per sign of `r`. -/
def rooted (r i : Nat) (I : Info) : Branch × Branch :=
  if I.root = some r then (I.pos, I.neg)
  else if i = r then (meetB I.hull ⟨some 0, none⟩, meetB I.hull ⟨none, some 0⟩)
  else (I.hull, I.hull)

/-- The root of a node over inputs `xs`: the one shared root of those not pinned to a point. -/
def pickRoot (xs : List (Nat × Info)) : Option Nat :=
  match (xs.filter fun x => (x.2.hull.bind Ival.point?).isNone).map fun x => x.2.root.getD x.1 with
  | r :: rs => if rs.all (· == r) then some r else none
  | [] => none

/-- The interval map of a node's kind, over its inputs' branches in argument order. -/
def Kind.ival : Kind → List Branch → Branch
  | .atom, _ => some top
  | .const q, _ => some (point q)
  | .scale q [] _, [a] => lift1 (·.mul (point q)) a
  | .scale _ _ _, [a] => lift1 (fun _ => top) a
  | .add _ _, [a, b] => lift2 Ival.add a b
  | .sub _ _, [a, b] => lift2 (fun x y => x.add y.neg) a b
  | .mul _ _, [a, b] => lift2 Ival.mul a b
  | .neg _, [a] => lift1 Ival.neg a
  | .act nn fs _, [a] => lift1 (activation nn fs) a
  | .exp _, [a] => lift1 (fun _ => ⟨some 0, none⟩) a
  | _, _ => some top

def get (infos : List Info) (i : Nat) : Info := infos.getD i default

/-- Node `k`'s form: an atom of its own where it is not linear in its inputs. -/
def stepForm (infos : List Info) (k : Nat) : Kind → Form
  | .atom | .mul _ _ | .act _ _ _ | .exp _ => [((some k, []), 1)]
  | .const q => if q = 0 then [] else [((none, []), q)]
  | .scale q ps i => (get infos i).form.scale q ps
  | .add i j => (get infos i).form.add (get infos j).form
  | .sub i j => (get infos i).form.add ((get infos j).form.scale (-1) [])
  | .neg i => (get infos i).form.scale (-1) []

def stepExpo (infos : List Info) : Kind → Option Form
  | .exp i => some (get infos i).form
  | .mul i j => match (get infos i).expo, (get infos j).expo with
    | some f, some g => some (f.add g)
    | _, _ => none
  | _ => none

/-- The info of node `k` from those of the nodes before it. -/
def step (infos : List Info) (k : Nat) (n : Node) : Info :=
  let xs := n.kind.args.map fun i => (i, get infos i)
  match pickRoot xs with
  | some r =>
    let bs := xs.map fun x => rooted r x.1 x.2
    ⟨stepForm infos k n.kind, stepExpo infos n.kind, some r, meetB (n.kind.ival (bs.map (·.1))) n.range,
      meetB (n.kind.ival (bs.map (·.2))) n.range⟩
  | none =>
    let b := meetB (n.kind.ival (xs.map (·.2.hull))) n.range
    ⟨stepForm infos k n.kind, stepExpo infos n.kind, none, b, b⟩

def analyse (ns : List Node) : List Info := ns.foldl (fun acc n => acc ++ [step acc acc.length n]) []

/-- Whether the branches pin the node to one point. -/
def Info.pinned (I : Info) : Bool :=
  match I.pos, I.neg with
  | some a, some b => a.point?.isSome && a.point? == b.point?
  | some a, none | none, some a => a.point?.isSome
  | none, none => false

/-- Whether the node cannot vary: a fixed form, an exponential of one, or its range pinned to one point. -/
def Info.constant (I : Info) : Bool := I.form.fixed || I.expo.any Form.fixed || I.pinned

/-- Every argument names an earlier node. -/
def wellFormed (ns : List Node) : Bool :=
  (List.range ns.length).all fun k => (ns.getD k ⟨.atom, top⟩).kind.args.all (· < k)

end TensorEngine.Core.Constancy
