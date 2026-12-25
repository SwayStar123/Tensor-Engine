/- An optimizer step's scalar program in normal form (`tensor_engine/step_law.py` reads the law off it): sums of
   rational multiples of products of integer powers of atoms. An atom is a leaf, the root of an atom, the absolute
   value of a sum, a sum standing as one factor (the primitive part of a divisor) or any other function of normal
   forms, read by congruence but for two folds of `pow`. Equal values need not get equal forms; equal forms denote
   equal values wherever the reported premises hold (`Proofs/Core/StepLaw.lean`): every atom in `nonzero` is nonzero
   (it is divided by) and every atom in `nonneg` is nonnegative (a root was distributed over it).
   `steplaw <n> <node>… <k> <output>…` answers `<atoms> <forms> <nonzero> <nonneg>`, `_` past the size bound. -/
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.StepLaw

inductive Node where
  | leaf (i : Nat)
  | lit (q : Rat)
  | add (a b : Nat)
  | mul (a b : Nat)
  | inv (a : Nat)
  | sqrt (a : Nat)
  | abs (a : Nat)
  | app (f : String) (args : List Nat)

abbrev Mono := List (Nat × Int)
abbrev Term := Mono × Rat
abbrev Poly := List Term

inductive Atom where
  | leaf (i : Nat)
  | root (a : Nat)
  | abs (p : Poly)
  | sum (p : Poly)
  | app (f : String) (args : List Poly)
  deriving DecidableEq

structure State where
  atoms : Array Atom := #[]
  forms : Array Poly := #[]
  nonzero : List Nat := []
  nonneg : List Nat := []

def mulMono : Mono → Mono → Mono
  | [], ys => ys
  | xs, [] => xs
  | (a, m) :: xs, (b, n) :: ys =>
    if a < b then (a, m) :: mulMono xs ((b, n) :: ys)
    else if b < a then (b, n) :: mulMono ((a, m) :: xs) ys
    else if m + n == 0 then mulMono xs ys else (a, m + n) :: mulMono xs ys
termination_by xs ys => xs.length + ys.length

def invMono (m : Mono) : Mono := m.map fun x => (x.1, -x.2)

def monoLe : Mono → Mono → Bool
  | [], _ => true
  | _ :: _, [] => false
  | (a, m) :: xs, (b, n) :: ys => if a != b then a < b else if m != n then m < n else monoLe xs ys

def insert (x : Term) : Poly → Poly
  | [] => [x]
  | y :: ys => if x.1 == y.1 then (x.1, x.2 + y.2) :: ys else y :: insert x ys

/-- Like monomials combined, zero terms dropped, in `monoLe` order. -/
def collect (p : Poly) : Poly :=
  ((p.foldr insert []).filter (·.2 != 0)).mergeSort fun x y => monoLe x.1 y.1

def addPoly (p q : Poly) : Poly := collect (p ++ q)

def mulPoly (p q : Poly) : Poly :=
  collect (p.flatMap fun x => q.map fun y => (mulMono x.1 y.1, x.2 * y.2))

def scale (c : Rat) (m : Mono) (p : Poly) : Poly := p.map fun x => (mulMono m x.1, c * x.2)

def atomPoly (k : Nat) : Poly := [([(k, 1)], 1)]

def intern (a : Atom) (s : State) : Nat × State :=
  match s.atoms.findIdx? (· == a) with
  | some k => (k, s)
  | none => (s.atoms.size, { s with atoms := s.atoms.push a })

/-- The lowest exponent of atom `a` over the terms of `p`, 0 where a term lacks it. -/
def lowest (a : Nat) (p : Poly) : Int :=
  let es := p.map fun x => ((x.1.find? (·.1 == a)).map (·.2)).getD 0
  es.foldl min (es.headD 0)

/-- The monomial every term of `p` is a multiple of with nonnegative exponents left, one of them 0: per atom of
    `p`, its lowest exponent. -/
def common (p : Poly) : Mono :=
  let atoms := (p.flatMap fun x => x.1.map (·.1)).eraseDups.mergeSort
  (atoms.map fun a => (a, lowest a p)).filter (·.2 != 0)

/-- The rational square root of a nonnegative rational square. -/
def squareRoot (c : Rat) : Option Rat :=
  let n := c.num.natAbs.sqrt
  let d := c.den.sqrt
  if 0 ≤ c.num && n * n == c.num.natAbs && d * d == c.den then some (mkRat n d) else none

def negatives (p : Poly) : List Nat := p.flatMap fun x => (x.1.filter (·.2 < 0)).map (·.1)

def inverse (p : Poly) (s : State) : Option (Poly × State) :=
  match p with
  | [] => none
  | [(m, c)] => some ([(invMono m, 1 / c)], s)
  | (_, c) :: _ =>
    let m := common p
    let (k, s) := intern (.sum (collect (scale (1 / c) (invMono m) p))) s
    some ([(mulMono (invMono m) [(k, -1)], 1 / c)], { s with nonzero := m.map (·.1) ++ s.nonzero })

/-- The root of one factor: |a|^(n/2) at an even power, else root(a)^n with a nonnegative. -/
def rootFactor (f : Nat × Int) (s : State) : Mono × State :=
  if f.2 % 2 == 0 then
    let (k, s) := intern (.abs (atomPoly f.1)) s
    ([(k, f.2 / 2)], s)
  else
    let (k, s) := intern (.root f.1) s
    ([(k, f.2)], { s with nonneg := f.1 :: s.nonneg })

def root (p : Poly) (s : State) : Poly × State :=
  let whole := fun (s : State) =>
    let (k, s) := intern (.sum p) s
    let (r, s) := intern (.root k) s
    (atomPoly r, s)
  match p with
  | [] => ([], s)
  | [(m, c)] => match squareRoot c with
    | some r =>
      let (out, s) := m.foldl (fun (acc : Mono × State) f =>
        let (g, s) := rootFactor f acc.2
        (mulMono acc.1 g, s)) (([] : Mono), s)
      ([(out, r)], s)
    | none => whole s
  | _ => whole s

def absolute (p : Poly) (s : State) : Poly × State :=
  match p with
  | [] => ([], s)
  | [([], c)] => ([([], if c < 0 then -c else c)], s)
  | (_, c) :: _ =>
    let (k, s) := intern (.abs (if c < 0 then scale (-1) [] p else p)) s
    (atomPoly k, s)

/-- The literal natural number, at most 8, that `p` is. -/
def literalNat : Poly → Option Nat
  | [] => some 0
  | [([], q)] => if q.den == 1 && 0 ≤ q.num && q.num ≤ 8 then some q.num.toNat else none
  | _ => none

def powNat (p : Poly) : Nat → Poly
  | 0 => [([], 1)]
  | n + 1 => mulPoly (powNat p n) p

/-- 1 ** y = 1 and x ** n is the product at a literal n ≤ 8; any other application is an atom. -/
def applyFn (f : String) (args : List Poly) (s : State) : Poly × State :=
  let atom : Poly × State :=
    let (k, s) := intern (.app f args) s
    (atomPoly k, s)
  match f, args with
  | "pow", [b, e] =>
    if b == [([], 1)] then ([([], 1)], s)
    else match literalNat e with
      | some n => (powNat b n, s)
      | none => atom
  | _, _ => atom

def termLimit := 4096

def step (s : State) (n : Node) : Option State := do
  let read := fun (i : Nat) => s.forms[i]?
  let (p, s) ← match n with
    | .leaf i => let (k, s) := intern (.leaf i) s; pure (atomPoly k, s)
    | .lit q => pure (if q == 0 then [] else [([], q)], s)
    | .add a b => pure (addPoly (← read a) (← read b), s)
    | .mul a b => pure (mulPoly (← read a) (← read b), s)
    | .inv a => inverse (← read a) s
    | .sqrt a => pure (root (← read a) s)
    | .abs a => pure (absolute (← read a) s)
    | .app f args => pure (applyFn f (← args.mapM read) s)
  guard (p.length ≤ termLimit)
  return { s with forms := s.forms.push p, nonzero := negatives p ++ s.nonzero }

def run (ns : List Node) : Option State := ns.foldlM step {}

open Protocol

def node : Parser Node := do
  match ← token with
  | "l" => return .leaf (← nat)
  | "q" => return .lit (← rat)
  | "+" => return .add (← nat) (← nat)
  | "*" => return .mul (← nat) (← nat)
  | "/" => return .inv (← nat)
  | "r" => return .sqrt (← nat)
  | "a" => return .abs (← nat)
  | "f" => return .app (← token) (← ids)
  | t => throw s!"expected a step-law node, got '{t}'"

def showRat (q : Rat) : String := s!"{q.num} {q.den}"

def showList {α : Type} (f : α → String) (xs : List α) : String :=
  " ".intercalate (toString xs.length :: xs.map f)

def showPoly (p : Poly) : String :=
  showList (fun x => s!"{showRat x.2} {showList (fun f => s!"{f.1} {f.2}") x.1}") p

def showAtom : Atom → String
  | .leaf i => s!"l {i}"
  | .root a => s!"r {a}"
  | .abs p => s!"a {showPoly p}"
  | .sum p => s!"s {showPoly p}"
  | .app f args => s!"f {f} {showList showPoly args}"

def query : Parser String := do
  let ns ← repeatP node (← nat)
  let outs ← ids
  return match run ns with
    | none => "_"
    | some s => match outs.mapM (s.forms[·]?) with
      | none => "_"
      | some forms =>
        let unique := fun (xs : List Nat) => showList toString xs.eraseDups
        s!"{showList showAtom s.atoms.toList} {showList showPoly forms} {unique s.nonzero} {unique s.nonneg}"

end TensorEngine.Core.StepLaw
