/- Refusal-only init lineage. Read the leading coefficient after projection onto a ray,
   strongly (RMS) or weakly (mean or stream pairing). See Proofs/Core/Lineage. -/
import TensorEngine.Core.Scale

namespace TensorEngine.Core.Lineage

open TensorEngine.Rules

/-- Source and coordinate map. (0,0) is the uniform unit, (1,0) the attained stream. -/
abbrev Key := Nat × Nat

inductive Term where
  | source (key : Key) (size : Scale) (orthogonal : Bool)
  | mul (c : Rat) (power : Exp) (x : Term)
  | add (x y : Term)
  | bend (left right : Rat) (x : Term)

def rate (w : Ray) (s : Scale) := Scale.atOn (Scale.axes s) w s

def shift (w : Ray) (m : Exp) := rate w [[m]]

def branch (l r c : Rat) := (if c < 0 then l else r) * c

/-- At scale p, every summand must be bounded. Only weak reads may discard a tie
    orthogonal to the observable. Through a kink we need strong convergence. -/
def read (w : Ray) (target : Key) : Term → Rat → Bool → Option Rat
  | .source k s orth, p, strong =>
    if rate w s < p then some 0
    else if rate w s ≠ p then none
    else if k = target then some 1
    else if !strong && orth then some 0 else none
  | .mul c m x, p, strong => (read w target x (p - shift w m) strong).map (c * ·)
  | .add x y, p, strong => do
    let a ← read w target x p strong
    let b ← read w target y p strong
    pure (a + b)
  | .bend l r x, p, _ =>
    if target = (0,0) then (read w target x p true).map (branch l r) else none

/-- Candidate orders, not trusted by the checker. -/
def powers : Term → List (Key × Scale)
  | .source k s _ => [(k,s)]
  | .add x y => powers x ++ powers y
  | .mul _ m x => (powers x).map fun (k,s) => (k, Scale.add [[m]] s)
  | .bend _ _ x => powers x

/-- A nonzero nonnegative ray with every row nonnegative is a Gordan certificate
    on the negative transpose. This also finds ties confined to a face. -/
def weakRay (axes : List String) (rows : List Exp) : Option Ray := do
  let cols := rows.zipIdx.map fun (m,i) => (m,toString i)
  let dual := axes.map fun a => Exp.normalize (cols.map fun (m,i) => (i, -m.get a))
  let some (.cert y) := Scale.propose dual | none
  return (axes.zip y).filter (·.2 != 0)

def rays (s : Scale) (rest : Scale) (size : Exp) : List Ray :=
  let axes := Exp.sortAxes (s.axes ++ rest.axes ++ size.axes)
  if axes.isEmpty then [[]] else
  let basic := (axes.map fun a => [(a,1)]) ++ [axes.map (·,1)]
  if rest.isEmpty then basic else
  let strict := (Scale.violation s rest).toOption.join
  basic ++ strict.toList ++ (Scale.sub s rest).filterMap (weakRay axes)

inductive Failure where
  | share | mean | write
  deriving DecidableEq

def Failure.strong (f : Failure) := decide (f = .share)

def Failure.target (f : Failure) : Key := if f = .write then (1,0) else (0,0)

structure Witness where
  failure : Failure
  ray : Ray
  order : Rat

def accepts (t : Term) (size : Exp) (v : Witness) : Bool :=
  v.ray.all (0 ≤ ·.2) && (v.failure != .mean || 0 < shift v.ray size) &&
    (read v.ray v.failure.target t v.order v.failure.strong).any (· != 0)

def candidates (t : Term) (size : Exp) (f : Failure) : List Witness :=
  let ps := (powers t).eraseDups
  (ps.filter (·.1 == f.target)).flatMap fun (_,s) =>
    let rest := (ps.filter (·.2 != s)).flatMap Prod.snd
    (rays s rest size).map fun w => ⟨f, w, rate w s⟩

def refute (t : Term) (size : Exp) (write : Bool) : Option Witness :=
  let fs := if write then [Failure.write] else [.share, .mean]
  fs.findSome? fun f => (candidates t size f).find? (accepts t size)

end TensorEngine.Core.Lineage
