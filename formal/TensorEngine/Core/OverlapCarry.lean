/- An op's overlap carries (`Overlap.Role`), derived from its valued term (`vt`, bound to the op's function by its term
   witness) and its traced parameter facts, never read from the engine: a plain sum of its inputs at the output's
   labels; an average of row weights over keys against values; a factor times a pairwise contraction of queries
   against keys over feature labels; a factor times an i.i.d. Gaussian parameter contracted with its one input (a
   lookup where the input is ids, all of whose dims it contracts); x / sqrt(mean x^2 [+ eps]) [times a constant
   gain] over feature labels; a softmax over keys of its input, optionally causally masked, whose rows the core decides
   finite and nonempty (`hidden`, `withCarries`); a stopped or identity copy of its input. Anything else carries
   nothing. A carry's axes index the input's (or the output's) feature dims as the term lists them (`Term.Dims`).
   Soundness (each carry has its shape in the term): `Proofs/Core/OverlapCarry.lean`. Lean core only. -/
import TensorEngine.Core.Overlap
import TensorEngine.Core.TermEval

namespace TensorEngine.Core.Overlap

open Term

/-- What a carry reads beyond the term, off the op's traced fields. -/
structure Traced where
  factor : Bool := false      -- a multiplier of the op's own (`factor` sent)
  iid : Bool := false         -- its parameter: an unviewed, unmapped, ungrouped, unshared i.i.d. Gaussian draw, used
                              -- untransposed and unrouted
  ids : Bool := false         -- its first input is declared ids (a lookup encoding)
  gain : Bool := false        -- its parameter starts at a known nonzero constant (`store=const`)
  epsilon : Bool := false     -- its program reads a machine epsilon (positive)

section
variable (t : Valued)

def sortOf (l : Nat) : Kind := (labelOf t.term l).sort

/-- Node `a`'s labels where it is input `i`. -/
def inputAt (i a : Nat) : Option (List Nat) :=
  match t.nd a with
  | .input j ls => if j == i then some ls else none
  | _ => none

/-- Node `a`'s labels where it is a leaf of value `v`. -/
def leafAt (v : Val) (a : Nat) : Option (List Nat) :=
  match t.nd a with
  | .leaf ls => if t.val a == v then some ls else none
  | _ => none

/-- A scalar factor leaf. -/
def factorAt (a : Nat) : Bool := leafAt t .factor a == some []

/-- The position of label `l` among dims `ds`. -/
def axisOf (ds : Dims) (l : Nat) : Option Nat := ds.findIdx? (·.2 == l)

/-- A plain sum: an `add` of inputs at the root's labels, every input among them. -/
def plainSum (arity : Nat) : Bool :=
  match t.nd t.term.root with
  | .co ls "add" args =>
    let ins := args.filterMap fun a => match t.nd a with
      | .input i xs => if xs == ls then some i else none
      | _ => none
    ins.length == args.length && (List.range arity).all ins.contains
  | _ => false

/-- `w[b,q,k,h..] v[b,k,h..,d..] -> y[b,q,h..,d..]`: an average of input 0's weights over keys against input 1's
    values, its heads and value coordinates feature labels. -/
def average : Bool :=
  match t.nd t.term.root with
  | .ein ls [a, b] => match inputAt t 0 a, inputAt t 1 b with
    | some (bl :: q :: k :: heads), some vl =>
      sortOf t bl == .batch && sortOf t q == .position && sortOf t k == .key &&
        vl.take (2 + heads.length) == bl :: k :: heads && ls == bl :: q :: vl.drop 2 &&
        (vl.drop 2).all (sortOf t · == .feature)
    | _, _ => false
  | _ => false

/-- `f * q[b,p,r..,o..] k[b,k,r..,o..] -> s[b,p,k,r..]`: a factor times input 0 at the query positions contracted
    with input 1 at the keys over the feature labels `o`; their axes among each input's dims. -/
def pairwise (xs : List Dims) : Option (List Nat × List Nat) := do
  let .co _ "mul" [d, f] := t.nd t.term.root | none
  guard (factorAt t f)
  let .ein dl [a, b] := t.nd d | none
  let bd :: q :: k :: rest := dl | none
  let b0 :: q' :: qr ← inputAt t 0 a | none
  let b1 :: k' :: kr ← inputAt t 1 b | none
  let over := t.summed dl [a, b]
  guard (!over.isEmpty && sortOf t bd == .batch && sortOf t q == .position && sortOf t k == .key &&
    b0 == bd && b1 == bd && q' == q && k' == k && qr == rest ++ over && kr == rest ++ over &&
    over.all (sortOf t · == .feature))
  return (← over.mapM (axisOf (xs.getD 0 [])), ← over.mapM (axisOf (xs.getD 1 [])))

/-- `f * x[..] w[..]`: a factor times input 0 contracted with the parameter leaf, all feature labels, over the labels
    they share (returned), the product's labels the rest. -/
def matrix : Option (List Nat) := do
  let .co _ "mul" [p, f] := t.nd t.term.root | none
  guard (factorAt t f)
  let .ein pl [a, w] := t.nd p | none
  let al ← inputAt t 0 a
  let wl ← leafAt t .param w
  let side := t.summed pl [a, w]
  let rest := (al ++ wl).eraseDups.filter (!side.contains ·)
  guard (!side.isEmpty && wl.all (sortOf t · == .feature) && side.all wl.contains && side.all al.contains &&
    wl.all (fun l => side.contains l || !al.contains l) && pl.all rest.contains && rest.all pl.contains)
  return side

/-- The map or lookup carry of `matrix`'s contracted labels over input dims `x` and output dims `y`. -/
def mapRole (x y : Dims) (ids : Bool) (side : List Nat) : Option Role :=
  if ids then
    if x.all (side.contains ·.2) then some .lookup else none
  else
    (side.mapM (axisOf x)).map fun axes => .map axes (y.map fun (_, l) => axisOf x l)

/-- A norm's scalar stabilizer leaf: a positive constant, or a buffer where the op's program reads a machine epsilon
    (`eps`; that the buffer is that epsilon is trusted, as the program is). Its size is the norm law's premise. -/
def stabilizer (eps : Bool) (c : Nat) : Bool :=
  match t.nd c, t.val c with
  | .leaf [], .lit q => 0 < q
  | .leaf [], .buffer => eps
  | _, _ => false

/-- `x^2` as `sq x` or `x * x`. -/
def square (x sq : Nat) : Bool :=
  match t.nd sq with
  | .co _ "sq" [y] => y == x
  | .co _ "mul" [y, z] => y == x && z == x
  | _ => false

/-- `x * rsqrt(mean_over x^2 [+ c])`, either product order, `c` a stabilizer, `x` input 0 at the node's labels:
    the reduced labels. -/
def radial (eps : Bool) (n : Nat) : Option (List Nat) := do
  let .co ls "mul" [u, v] := t.nd n | none
  let (x, r) ← if inputAt t 0 u == some ls then pure (u, v) else
    if inputAt t 0 v == some ls then pure (v, u) else none
  let .co _ "rsqrt" [s] := t.nd r | none
  let m ← match t.nd s with
    | .co _ "add" [m, c] => if stabilizer t eps c then pure m else if stabilizer t eps m then pure c else none
    | _ => pure s
  let .red rl over sq _ := t.nd m | none
  guard (t.val m == .how .mean && square t x sq && rl.all ls.contains && over.all ls.contains &&
    ls.all (fun l => rl.contains l || over.contains l) && !over.isEmpty && over.all (sortOf t · == .feature) &&
    over.all (!rl.contains ·))
  return over

/-- `radial` at the root, or times a parameter leaf (either order) where its start is a nonzero constant. -/
def norm (gain eps : Bool) : Option (List Nat) :=
  radial t eps t.term.root <|> do
    let .co _ "mul" [u, v] := t.nd t.term.root | none
    guard gain
    if (leafAt t .param v).isSome then radial t eps u else
      if (leafAt t .param u).isSome then radial t eps v else none

/-- A softmax of input 0 over a key label `k` (`exp(z - stop(max_k z)) / sum_k exp(..)`), `z` the input at the root's
    labels or it causally masked (`where(k <= q, x, masked)`, `q` a position). -/
def rows : Bool := Option.isSome do
  let .co ls "div" [e, s] := t.nd t.term.root | none
  let .red _ [k] e' _ := t.nd s | none
  let .co _ "exp" [d] := t.nd e | none
  let .co _ "sub" [z, st] := t.nd d | none
  let .stop _ mx := t.nd st | none
  let .red _ [k'] z' _ := t.nd mx | none
  guard (e' == e && k' == k && z' == z && t.val s == .how .sum && t.val mx == .how .max && sortOf t k == .key)
  match t.nd z with
  | .input 0 xs => guard (xs == ls)
  | .co _ "where" [p, x, h] =>
    let .pred _ (.le k'' q) := t.nd p | none
    let .masked := t.nd h | none
    guard (inputAt t 0 x == some ls && k'' == k && sortOf t q == .position)
  | _ => none

/-- A stopped or identity copy of input 0 at the root's labels. -/
def copy : Bool :=
  match t.nd t.term.root with
  | .stop ls a | .co ls "identity" [a] => inputAt t 0 a == some ls
  | _ => false

/-- Each input's carry (none: none derived), and the dims whose sizes a norm's or a pairwise contraction's axes index
    (the output's, the first operand's). -/
def carries (arity : Nat) (xs : List Dims) (y : Dims) (tr : Traced) : List (Option Role) × Dims :=
  let nothing := (List.replicate arity none, [])
  if !tr.factor && plainSum t arity then (List.replicate arity (some .sum), []) else
  if arity == 2 then
    if average t then ([some .weights, some .values], []) else
    match pairwise t xs with
    | some (qa, ka) => ([some (.queries qa), some (.keys ka)], xs.getD 0 [])
    | none => nothing
  else if arity != 1 then nothing else
  let x := xs.getD 0 []
  match matrix t with
  | some side => if tr.iid then ([mapRole x y tr.ids side], []) else nothing
  | none =>
    if copy t then ([some .same], []) else
    if rows t then ([some .rows], []) else
    match (norm t tr.gain tr.epsilon).bind fun over => over.mapM (axisOf y) with
    | some axes => ([some (.norm axes)], y)
    | none => nothing

end

end TensorEngine.Core.Overlap
