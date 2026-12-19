/- One point in the declared build domain. The binding does not predict unobserved builds.
   Each instruction retains its operands (including auxiliary reads), result layout and
   external address. Internal operations are opaque: we substitute in their environment,
   not in their arithmetic. Function vs Defn is a separate differential boundary. -/
namespace TensorEngine.Core.SurfaceMatch

structure Axis where
  role : String
  dim : String
  extent : Nat
  deriving DecidableEq, Inhabited

abbrev Layout := List Axis

/-- The physical layout in executor order. Paired calls store the last two axes after batch. -/
def place (pair : Bool) (xs : Layout) : Layout :=
  if pair then match xs with
    | b :: rest => b :: rest.drop (rest.length - 2) ++ rest.take (rest.length - 2)
    | [] => []
  else xs

def count (xs : Layout) : Nat :=
  ((xs.filter (·.role != "feat")).map Axis.extent).prod

structure Port where
  address : String  -- input ordinal, parameter with ordered storage slots, draw law or buffer mode
  observed : String -- identity (incl. view) of the actual argument
  bound : String    -- identity in the proposed graph
  axes : Layout
  pair : Bool
  deriving DecidableEq, Inhabited

structure Node where
  opcode : String
  args : List Nat
  axes : Layout
  source : String   -- "-" internal; literal nodes carry their exact value in opcode
  deriving Inhabited

/-- A positive monomial at one point, expressed without roots: ratio n/d
    has degree q, each entry (x,y,k) contributes (x/y)^k to its q-th power.
    Negative powers exchange the two bases in the encoding. -/
structure Law where
  n : Nat
  d : Nat
  q : Nat
  factors : List (Nat × Nat × Nat)
  deriving Inhabited

def Law.product (l : Law) (side : Nat × Nat × Nat → Nat) :=
  (l.factors.map fun f => side f ^ f.2.2).prod

def Law.valid (l : Law) : Bool :=
  l.q > 0 && l.q ≤ 64 && l.n > 0 && l.d > 0 &&
  (l.factors.all fun (x,y,k) => x > 0 && y > 0 && k ≤ 1024) &&
  l.n ^ l.q * l.product (·.2.1) == l.d ^ l.q * l.product (·.1)

inductive Guard where
  | equal (actual required : String)
  | even (n : Nat)
  | positive (n : Nat)
  | rate (n d : Nat) (training active : Bool)
  | law (l : Law)
  | literals (codes : List String)
  | draws (addresses : List String)
  | passthrough
  deriving Inhabited

structure Call where
  ports : List Port
  output : Port
  nodes : List Node
  guards : List Guard
  useAt : String
  uses : Nat

def lookup (ps : List Port) (s : String) := ps.find? (·.address == s)

def Guard.holds (ns : List Node) : Guard → Bool
  | .equal x y => x == y
  | .even n => n % 2 == 0
  | .positive n => n > 0
  | .rate n d training active => n < d && (training && decide (0 < n)) == active
  | .law l => l.valid
  | .literals vs => (ns.filter (·.opcode.startsWith "lit:")).map Node.opcode ==
      vs.map ("lit:" ++ ·)
  | .draws ds => (ns.filter (·.opcode == "Draw")).map Node.source == ds
  | .passthrough => ns.map Node.opcode == ["Input"] && ns.map Node.source == ["i0"]

def fits (ps : List Port) (n : Node) : Bool :=
  n.source == "-" || (lookup ps n.source).any fun p =>
    decide (place p.pair p.axes = n.axes)

def accepts (c : Call) : Bool :=
  let ps := c.ports
  let ns := c.nodes
  let uses := if c.useAt == "-" then some 0 else
    (lookup (c.output :: ps) c.useAt).map fun p => count p.axes
  (ps.all fun p => p.address != "-" && p.address != "out" &&
    decide (lookup ps p.address = some p) && p.observed == p.bound &&
    ns.any (·.source == p.address)) &&
  (ns.all (fits ps)) &&
  (ns.zipIdx.all fun (n,i) => n.args.all (· < i)) &&
  (c.output.address == "out" && c.output.observed == c.output.bound) &&
  decide (ns.getLast?.map Node.axes = some (place c.output.pair c.output.axes)) &&
  uses == some c.uses &&
  c.guards.all (Guard.holds ns)

private def fields (s : String) := if s == "" then [] else s.splitOn ","

private def axes (s : String) : Option Layout :=
  (fields s).mapM fun a => do
    let [r,d,n] := a.splitOn ":" | none
    return ⟨r,d,← n.toNat?⟩

private def port (s : String) : Option Port := do
  let [a,x,y,xs,b] := s.splitOn "/" | none
  guard (b == "0" || b == "1")
  return ⟨a,x,y,← axes xs,b == "1"⟩

private def instruction (s : String) : Option Node := do
  let [op,args,xs,a] := s.splitOn "/" | none
  return ⟨op,← (fields args).mapM String.toNat?,← axes xs,a⟩

private def condition (s : String) : Option Guard := do
  match s.splitOn "/" with
  | ["eq",x,y] => return .equal x y
  | ["even",n] => return .even (← n.toNat?)
  | ["pos",n] => return .positive (← n.toNat?)
  | ["rate",n,d,t,b] => return .rate (← n.toNat?) (← d.toNat?) (t == "1") (b == "1")
  | ["law",n,d,q,fs] =>
    let factors ← (fields fs).mapM fun f => do
      let [x,y,k] := f.splitOn ":" | none
      return (← x.toNat?, ← y.toNat?, ← k.toNat?)
    return .law ⟨← n.toNat?,← d.toNat?,← q.toNat?,factors⟩
  | ["lit",vs] => return .literals (fields vs)
  | ["draw",ds] => return .draws (fields ds)
  | ["pass"] => return .passthrough
  | _ => none

private def rows (s : String) := if s == "" then [] else s.splitOn ";"

def parse (s : String) : Option Call := do
  let ["surface.match",ps,o,ns,gs,k,u] := s.splitOn " " | none
  return ⟨← (rows ps).mapM port, ← port o, ← (rows ns).mapM instruction,
    ← (rows gs).mapM condition,k,← u.toNat?⟩

def query (s : String) : String :=
  match parse s with
  | none => "error malformed surface call"
  | some c => if accepts c then "ok bound" else "ok unknown"

end TensorEngine.Core.SurfaceMatch
