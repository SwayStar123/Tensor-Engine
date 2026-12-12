/- A query-row witness is not a witness at a particular key. The graph supplies structural
   classes and transports the results. Only the row calculus decides whether to place the read. -/

namespace TensorEngine.Core.Reads

inductive Life where
  | unknown | live | distinct
  deriving BEq, Inhabited

inductive Zone where
  | clear | raw | masked | joint | weights | lost
  deriving BEq, Inhabited

structure Rows where
  zone : Zone := .clear
  life : Life := .unknown
  one : Option Nat := none
  two : Option Nat := none
  short : Bool := false
  deriving Inhabited

/-- Positive position-preserving rules name their value operands. No inputs is not evidence. -/
def lineage (xs : List Life) : Life :=
  if xs.isEmpty || xs.contains .unknown then .unknown
  else if xs.contains .live then .live else .distinct

inductive Form where
  | other | sum | scores | mask | join | normalize | consume | entry (logits weights : Bool)
  deriving Inhabited

def flow (form : Form) (xs : List Rows) (values : List Life) (caps : Rows) : Rows :=
  let first := xs.headD {}
  let held := xs.any (fun x => x.zone != .clear && x.zone != .raw)
  let life := lineage values
  match form with
  | .sum =>
    -- An additive use with no opposing term retains a live summand. Products need all factors.
    let support := if xs.any (·.life == .distinct) then Life.distinct
      else if xs.any (·.life == .live) then Life.live else Life.unknown
    { life := support, zone := if held then .lost else .clear }
  | .scores => { caps with life := lineage (xs.map (·.life)), zone := .raw }
  | .mask => { caps with life := first.life, zone := .masked }
  | .consume => {}
  | .join => { zone := if held then .joint else .clear
               one := if xs.any (·.one == some 0) then some 0 else none }
  | .normalize => { zone := if held then .weights else .clear, one := first.one }
  | .entry logits weights =>
    if first.zone == .clear then { life }
    else if first.zone == .raw || (logits && first.zone != .weights) || (weights && first.zone == .weights) then first
    else { zone := if held then .lost else .clear }
  | .other => { life, zone := if held then .lost else .clear }

inductive Need where
  | unknown | whole | single | compete | partOne | partTwo
  deriving BEq, Inhabited

inductive Use where
  | stop | whole (values : List Life) | sink | normalize | part | pass | mask | seed
  deriving Inhabited

def commonNeed : List Need → Need
  | [] => .unknown
  | d :: ds => if ds.all (· == d) then d else .unknown

/-- A joint denominator needs a visible sibling with a separate direction.
    Otherwise the part needs its own competition, with no sibling visible earlier. -/
def need (use : Use) (down : Need) (part : Rows) (others : List (Option Nat × Bool)) : Need :=
  match use with
  | .whole values => if lineage values == .unknown then .unknown else .whole
  | .sink => if down == .whole then .single else .unknown
  | .normalize => if down == .whole then .compete else .unknown
  | .pass | .mask | .seed => down
  | .part =>
    if down == .single then .partOne
    else if down != .compete then .unknown
    else if others.contains (some 0, true) then .partOne
    else if part.two.any (fun t => others.all (·.1.any (t ≤ ·))) then .partTwo
    else .unknown
  | .stop => .unknown

def Rows.place (x : Rows) : Need → Option Nat
  | .whole | .single | .partOne => if x.life != .unknown then x.one else none
  | .compete | .partTwo => if x.life == .distinct then x.two else none
  | .unknown => none

def project (use : Use) (x y : Rows) (d : Need) : Option Nat :=
  match use with
  | .mask => y.place d
  | .part => if y.zone == .joint then x.place d else some 0
  | _ =>
    match x.zone with
    | .clear | .raw => some 0
    | .masked => x.place d
    | .joint => if d == .single || d == .compete then some 0 else none
    | .weights => if d == .whole then x.one else none
    | .lost => none

/-- Backward transfer. The unlocated witness stops before an input without a uniform use.
    A full product read is independent evidence, not an unlocated witness. -/
def demand (use : Use) (x y : Rows) (ds : List Need) (others : List (Option Nat × Bool))
    (key inherited full uniform : Bool) : Need × Bool × Option Nat :=
  let d := need use (commonNeed ds) x others
  let someKey := key || (inherited && !full)
  (d, someKey && uniform, if someKey && !uniform then none else project use x y d)

end TensorEngine.Core.Reads
