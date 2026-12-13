/- Refusal-only init lineage. Read the leading coefficient after projection onto a ray,
   strongly (RMS) or weakly (mean or stream pairing). See Proofs/Core/Lineage. -/
import TensorEngine.Core.Scale

namespace TensorEngine.Core.Lineage

open TensorEngine.Rules

/-- Source and coordinate map. (0,0) is the uniform unit, (1,0) the attained stream. -/
abbrev Key := Nat × Nat

inductive Term where
  | opaque (key : Key) -- no size bound, only identical occurrences can cancel
  | source (key : Key) (size : Scale) (orthogonal white : Bool)
  | mul (c : Rat) (power : Exp) (x : Term)
  | add (x y : Term)
  | bend (left right : Rat) (x : Term)
  deriving DecidableEq

/-- Collect the coefficient of an atom at a given power *before* asking what
    dominates. A bend starts a new affine region, normalized recursively. -/
abbrev Part := (Term × Exp) × Rat

def insert (k : Term × Exp) (c : Rat) : List Part → List Part
  | [] => if c = 0 then [] else [(k,c)]
  | (j,d) :: xs =>
    if k = j then (if c + d = 0 then xs else (j,c+d) :: xs)
    else (j,d) :: insert k c xs

def combine (xs ys : List Part) :=
  xs.foldr (fun p acc => insert p.1 p.2 acc) ys

def rebuild : List Part → Term
  | [] => .mul 0 [] (.source (0,0) [[[]]] false false)
  | [((x,m),c)] => .mul c m x
  | ((x,m),c) :: y :: ys => .add (.mul c m x) (rebuild (y :: ys))

def collect : Term → List Part
  | .opaque k => [((.opaque k, []), 1)]
  | .source k s o h => [((.source k s o h, []), 1)]
  | .add x y => combine (collect x) (collect y)
  | .mul c m x => (collect x).map fun ((y,n),d) => ((y, Exp.add m n), c*d)
  | .bend l r x => [((.bend l r (rebuild (collect x)), []), 1)]

def normal (x : Term) := rebuild (collect x)

/-- At a copied read, require the collected expression to be a nonzero
    multiple of a source with an independently certified positive moment. -/
def energy (t : Term) (live : List Nat) : Bool :=
  match normal t with
  | .mul c _ (.source k _ _ _) => c != 0 && live.contains k.1
  | _ => false

def Term.isOpaque : Term → Bool
  | .opaque _ => true
  | _ => false

def Term.uniform : Term → Bool
  | .source (0,0) .. => true
  | _ => false

/-- Refuses (true) when an atom may cancel in a sum: an opaque atom, or a non-uniform atom
    with opposite coefficients at one power in the two collected forms. -/
def opposed (a b : Term) : Bool :=
  (collect a ++ collect b).any (·.1.1.isOpaque) ||
  (collect a).any fun ((x,m),c) =>
    !x.uniform &&
      (collect b).any fun ((y,n),d) => x == y && m == n && c * d < 0

/-- A fixed statistic can use a certified centred, pairwise uncorrelated source.
    Two individually certified sources need not be mutually uncorrelated. -/
def basis : Term → Option Key
  | .opaque _ => none
  | .source k _ _ white => if k == (0,0) || white then some k else none
  | .mul _ _ x => basis x
  | .bend .. => none
  | .add x y => do
    let i ← basis x
    let j ← basis y
    if i = (0,0) then some j else if j = (0,0) ∨ i = j then some i else none

def rate (w : Ray) (s : Scale) := Scale.atOn (Scale.axes s) w s

def shift (w : Ray) (m : Exp) := Scale.dotOn (Exp.axes w) w m

def branch (l r c : Rat) := (if c < 0 then l else r) * c

/-- At scale p, every summand must be bounded. Only weak reads may discard a tie
    orthogonal to the observable. Through a kink we need strong convergence. -/
def read (w : Ray) (target : Key) : Term → Rat → Bool → Option Rat
  | .opaque _, _, _ => none
  | .source k s orth _, p, strong =>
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

/-- Every path's upper scale and whether its coefficient can be read on a tie. -/
def powers (k : Key) : Term → Bool → List (Key × Scale × Bool)
  | .opaque _, _ => []
  | .source i s o _, strong => [(i,s,i == k || (!strong && o))]
  | .add x y, b => powers k x b ++ powers k y b
  | .mul _ m x, b => (powers k x b).map fun (i,s,o) => (i, Scale.add [[m]] s, o)
  | .bend _ _ x, _ => powers k x true

/-- Homogeneous strict and weak constraints share one feasibility problem:
    scale the ray until every strict gap is ≥ 1. Fourier elimination is
    proposal only; every answer is re-read by 'accepts'. -/
abbrev Bound := Exp × Rat

private def budget := 4096

def feasible : List String → List Bound → Option Ray
  | [], rows => if rows.all (·.2 ≤ 0) then some [] else none
  | a :: axes, rows => do
    let pos := rows.filter fun (m,_) => 0 < m.get a
    let neg := rows.filter fun (m,_) => m.get a < 0
    if pos.length * neg.length > budget then failure
    let pairs := pos.flatMap fun (m,b) => neg.map fun (n,d) =>
      (Exp.sub (Exp.smul (m.get a) n) (Exp.smul (n.get a) m), m.get a * d - n.get a * b)
    let w ← feasible axes ((rows.filter fun (m,_) => m.get a == 0) ++ pairs).eraseDups
    let r := pos.foldl (fun lo (m,b) => max lo ((b - shift w m) / m.get a)) 0
    return if r = 0 then w else (a,r) :: w

inductive Failure where
  | share | mean | write
  deriving DecidableEq

/-- Without growth or a certified white basis a shift must dominate in RMS. -/
def Failure.strong (f : Failure) (t : Term) (fixed : Nat) :=
  f == .share || (f == .mean && 2 ≤ fixed && (basis t).isNone)

def Failure.target (f : Failure) : Key := if f = .write then (1,0) else (0,0)

structure Witness where
  failure : Failure
  ray : Ray
  order : Rat

def accepts (t : Term) (size : Exp) (fixed : Nat) (v : Witness) : Bool :=
  v.ray.all (0 ≤ ·.2) &&
    (v.failure != .mean || 0 < shift v.ray size || 2 ≤ fixed) &&
    (read v.ray v.failure.target t v.order (v.failure.strong t fixed)).any (· != 0)

def candidates (t : Term) (size : Exp) (fixed : Nat) (f : Failure) : List Witness :=
  let ps := (powers f.target t (f.strong t fixed)).eraseDups
  let grow := f == .mean && fixed < 2
  let axes := Exp.sortAxes ((if grow then size.axes else []) ++ ps.flatMap fun p => p.2.1.axes)
  let units := axes.map fun a => ([(a, (1 : Rat))], (0 : Rat))
  let req := if grow then [(size, (1 : Rat))] else
    if axes.isEmpty then [] else [(axes.map (·,1), (1 : Rat))]
  (ps.filter (·.1 == f.target)).flatMap fun (_,s,_) =>
    let gaps := ps.filter (fun (i,u,_) => i != f.target || u != s)
    let modes := if gaps.any (·.1 == f.target) then [true,false] else [false]
    modes.flatMap fun unique =>
      let systems := gaps.foldl (fun cases (i,u,tie) =>
        let gap : Rat := if !tie || (unique && i == f.target) then 1 else 0
        -- Bound the product before materializing even one exponential Scale.neg.
        let count := u.foldl (fun n g => min (budget + 1) (n * g.length)) (cases.length * s.length)
        if count == 0 || count > budget then [] else
          let groups := Scale.sub s u
          cases.flatMap fun rows => groups.map fun g => rows ++ g.map (·,gap)) [units ++ req]
      systems.filterMap fun rows => (feasible axes rows).map fun w => ⟨f,w,rate w s⟩

def refute (input : Term) (size : Exp) (fixed : Nat) (write : Bool) : List Witness :=
  let t := normal input
  let fs := if write then [Failure.write] else [.share, .mean]
  fs.filterMap fun f => (candidates t size fixed f).find? (accepts t size fixed)

end TensorEngine.Core.Lineage
