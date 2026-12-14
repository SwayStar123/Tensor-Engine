/- The solver's checkers, executable and Mathlib-free: pruning traces, retained union searches, envelope rules,
   uniqueness data and the previous-solve fixed point, with the LP checker `check` (`Core/Lp.lean`). The verified core runs them on a derivation's
   solves (`Core/SolverData.lean`); `Proofs/Solver/` states what each accepted datum means over the reals
   (`Proofs/Core/Solver.lean`: `answer_sound`). -/
import TensorEngine.Core.Lp

namespace TensorEngine.Solver

/-! ### Desiderata-pruning trace -/

/-- One desideratum is a disjunction of rows. -/
abbrev PruningDesideratum := List Row

/-- The four rewrites performed by `solve._pruned`.  Indices refer to the state immediately before the step.
Implication duals may use only the paired LP's rows followed by the indicated source row. -/
inductive PruningStep where
  | duplicate (position remove keep : Nat)
  | alternative (position source target : Nat) (dual : List (Nat × Rat))
  | always (position target : Nat) (dual : List (Nat × Rat))
  | desideratum (position source : Nat) (targets : List Nat) (duals : List (List (Nat × Rat)))

structure PruningTrace where
  before : List PruningDesideratum
  after : List PruningDesideratum
  steps : List PruningStep

/-- A Farkas decomposition using exactly the paired LP rows, and optionally one source row (the forms compared
term by term whatever their order: `Σ y_r row_r - target` cleans to nothing). -/
def implicationOk (rows : List Row) (source : Option Row) (target : Row)
    (dual : List (Nat × Rat)) : Bool :=
  let assumptions := rows ++ source.toList
  dual.all (fun d => decide (0 ≤ d.2)) &&
    (clean (combine assumptions dual ++ target.form.map fun e => (e.1, -1 * e.2))).isEmpty &&
    decide (dualBound assumptions dual ≤ target.bound)

/-- Check one indexed rewrite and return its resulting state. -/
def pruningStep (rows : List Row) (state : List PruningDesideratum) : PruningStep →
    Option (List PruningDesideratum)
  | .duplicate position remove keep => do
      let d ← state[position]?
      let removed ← d[remove]?
      let kept ← d[keep]?
      if remove != keep && decide (removed = kept) then
        some (state.set position (d.eraseIdx remove))
      else none
  | .alternative position source target dual => do
      let d ← state[position]?
      let sourceRow ← d[source]?
      let targetRow ← d[target]?
      if source != target && implicationOk rows (some sourceRow) targetRow dual then
        some (state.set position (d.eraseIdx source))
      else none
  | .always position target dual => do
      let d ← state[position]?
      let targetRow ← d[target]?
      if implicationOk rows none targetRow dual then some (state.eraseIdx position) else none
  | .desideratum position source targets duals => do
      let removed ← state[position]?
      let premise ← state[source]?
      if position != source && targets.length == premise.length && duals.length == premise.length &&
          (List.range premise.length).all (fun i =>
            match premise[i]?, targets[i]?, duals[i]? with
            | some sourceRow, some target, some dual =>
                match removed[target]? with
                | some targetRow => implicationOk rows (some sourceRow) targetRow dual
                | none => false
            | _, _, _ => false) then
        some (state.eraseIdx position)
      else none

def pruningReplay (rows : List Row) : List PruningDesideratum → List PruningStep →
    Option (List PruningDesideratum)
  | state, [] => some state
  | state, step :: rest => pruningStep rows state step >>= fun next => pruningReplay rows next rest

/-- Replay the complete ordered trace and require its declared final state exactly. -/
def pruningCheck (baseRows : List Row) (lp : Certificate) (trace : PruningTrace) : Bool :=
  lp.baseRowCount == baseRows.length && lp.rows.take lp.baseRowCount == baseRows &&
    decide (pruningReplay baseRows trace.before trace.steps = some trace.after)

/-! ### Retained exhaustive searches

An enforced desideratum is a union of polyhedra.  The runtime retains the adaptive split tree: each leaf is either
an ordinary lexicographic certificate for the rows on its path, or a Farkas certificate that the path is empty.
A split is on a group of disjunctions whose `k`-th alternatives differ by one row for every `k` (`shiftedOk`): its
`k`-th child adds every member's `k`-th alternative, since all members hold exactly where one `k` has all of theirs
hold (the `k` of least common part). -/

inductive SearchTree where
  | leaf (certificate : Certificate)
  | split (group : List Nat) (children : List SearchTree)

structure SearchCertificate where
  rows : List Row
  pins : List Nat
  pinValues : List (Nat × Rat)
  objectives : List Nat
  disjunctions : List (List Row)
  tree : SearchTree
  result : Option (List Rat)

/-- A nonnegative combination of the path rows gives `0 ≤ b` with `b < 0`, after pinned coordinates are moved
to the right-hand side. -/
def infeasibleOk (rows : List Row) (pins : List Nat) (x : Nat → Rat)
    (dual : List (Nat × Rat)) : Bool :=
  let f := normalize (combine rows dual)
  dual.all (fun d => decide (0 ≤ d.2)) &&
    f.all (fun e => pins.contains e.1 || e.2 == 0) &&
    decide (dualBound rows dual - eval f x < 0)

def lexLE (order : List Nat) (x y : Nat → Rat) : Bool :=
  match order with
  | [] => true
  | i :: rest => x i < y i || (x i == y i && lexLE rest x y)

/-- `a - b`: its form takes `a`'s value less `b`'s, its bound `a`'s less `b`'s. -/
def rowShift (a b : Row) : Row := ⟨a.form ++ b.form.map (fun e => (e.1, -e.2)), a.bound - b.bound⟩

/-- Two rows of equal value and bound everywhere. -/
def sameRow (a b : Row) : Bool := clean (rowShift a b).form == [] && a.bound == b.bound

/-- The group is nonempty without repeats, and every member's alternatives are its first member's shifted by one
row. -/
def shiftedOk (ds : List (List Row)) : List Nat → Bool
  | [] => false
  | g :: group =>
      decide (g :: group).Nodup &&
      match ds[g]? with
      | none => false
      | some base => group.all fun d =>
          match ds[d]? with
          | none => false
          | some alts => alts.length == base.length &&
              (List.zipWith rowShift alts base).all (sameRow · ((List.zipWith rowShift alts base).headD ⟨[], 0⟩))

/-- The `k`-th alternative of disjunction `d` (a missing one reads as the valid row `0 ≤ 0`). -/
def altRow (ds : List (List Row)) (d k : Nat) : Row := (ds.getD d []).getD k ⟨[], 0⟩

/-- Check the shape of every split and reconstruct every leaf's rows from its root-to-leaf path. -/
def searchTreeOk (ds : List (List Row)) (pins : List Nat) (pinValues : List (Nat × Rat))
    (objectives : List Nat) :
    Nat → Nat → List Nat → List Row → SearchTree → Bool
  | 0, _, _, _, _ => false
  | _ + 1, baseRowCount, _, rows, .leaf c =>
      c.rows == rows && c.baseRowCount == baseRowCount && c.pins == pins && c.pins == pinValues.map (·.1) &&
        pinValues.all (fun p => c.at p.1 == p.2) &&
        if c.infeasible.isEmpty then c.order == objectives && check c
        else c.steps.isEmpty && infeasibleOk rows pins c.at c.infeasible
  | fuel + 1, baseRowCount, remaining, rows, .split group children =>
      shiftedOk ds group && group.all remaining.contains &&
        children.length == (ds.getD (group.headD 0) []).length &&
          (List.range children.length).all fun k =>
            match children[k]? with
            | some child =>
                searchTreeOk ds pins pinValues objectives fuel baseRowCount (remaining.filter (!group.contains ·))
                  (rows ++ group.map (altRow ds · k)) child
            | none => false

def searchHoldsAt (r : Row) (x : Nat → Rat) : Bool := decide (eval r.form x ≤ r.bound)

def searchDisjOk (ds : List (List Row)) (x : Nat → Rat) : Bool :=
  ds.all fun d => d.any (searchHoldsAt · x)

def leavesLE (objectives : List Nat) (result : Nat → Rat) : Nat → SearchTree → Bool
  | 0, _ => false
  | _ + 1, .leaf c => !c.infeasible.isEmpty || lexLE objectives c.at result
  | fuel + 1, .split _ children => children.all (leavesLE objectives result fuel)

def noFeasibleLeaves : Nat → SearchTree → Bool
  | 0, _ => false
  | _ + 1, .leaf c => !c.infeasible.isEmpty
  | fuel + 1, .split _ children => children.all (noFeasibleLeaves fuel)

/-- Kernel checker for an exhaustive union search: the result is in the requested union and is lexicographically
at least every feasible leaf optimum. -/
def searchCheck (s : SearchCertificate) : Bool :=
  s.pins == s.pinValues.map (·.1) &&
    searchTreeOk s.disjunctions s.pins s.pinValues s.objectives 1000
      s.rows.length (List.range s.disjunctions.length) s.rows s.tree &&
    match s.result with
    | none => noFeasibleLeaves 1000 s.tree
    | some result =>
        s.rows.all (searchHoldsAt · (result.getD · 0)) &&
        searchDisjOk s.disjunctions (result.getD · 0) &&
        s.pinValues.all (fun p => result.getD p.1 0 == p.2) &&
        leavesLE s.objectives (result.getD · 0) 1000 s.tree

/-! ### Envelope rules (`solve._couplings`)

Where axes couple, the engine reports a variable's exponent as the min (or max) of power laws, `pieces`
(exponents per axis, in a fixed axis order), fitted to the solves along sampled rays. A sample is
(certificate index, variable index, the ray's rate per axis). -/

structure EnvelopeRule where
  isMin : Bool
  pieces : List (List Rat)
  samples : List (Nat × Nat × List Rat)

/-- `Σ_a p_a w_a`. -/
def dotQ (p w : List Rat) : Rat := (List.zipWith (· * ·) p w).sum

/-- The rule's exponent along the ray `w`: min (or max) over its pieces. -/
def envValue (e : EnvelopeRule) (w : List Rat) : Rat :=
  match e.pieces.map (dotQ · w) with
  | [] => 0
  | v :: vs => vs.foldl (if e.isMin then min else max) v

/-- Every sample's variable is maximised in its certificate, at exactly the rule's value along its ray. -/
def envelopeOk (cs : List Certificate) (e : EnvelopeRule) : Bool :=
  e.samples.all fun s =>
    match cs[s.1]? with
    | some c => c.order.contains s.2.1 && envValue e s.2.2 == c.at s.2.1
    | none => false

/-! ### Uniqueness (`claims.solver_certificates`: fixed-pivot bounds, gauges, choices, face uniqueness)

The engine's priority order picks `x*` among the points of one solve (`lp`), a feasible set `S` that is the rows and
the desiderata (`disjunctions`: at least one alternative of each holds; the single-alternative desiderata are rows).
Does the order matter? Some objectives are at their maximum over `S` with only the pins fixed (`bounds` with no
`extra`): no order can change them. The others are tied to each other by *gauge* symmetries: a layer's scale raised
while its neighbour's is lowered. `pivots` fix the gauge (one objective per direction): with the pivots fixed at `x*`
every other objective is at its maximum (`bounds` with `extra = pivots`), and each pivot is at its maximum given the
pivots before it. A pivot is *moved by a symmetry* (`gauge`: a direction that lowers it, keeps every row, every row of
two or more variables exactly, and the desiderata), or is *determined both ways* by the earlier pivots (a lower bound),
or is a *trade-off* (`tradeoffs`: lowering it lets a later objective rise, a point of `S` shows it): the order decides
those. No all-orders conclusion follows from the absence of a reported trade-off. `face`: bounds on linear forms over
the lexicographic optimal face (the pins and every objective fixed at `x*`), two per reported quantity (its form and the negation): min = max
there. Soundness: `uniqueness_certificate_identity_holds` (Proofs/Solver.lean). -/

/-- An upper bound on a linear form, certified by dual multipliers (row index, `y_r ≥ 0`). -/
structure Bound where
  form : Form
  dual : List (Nat × Rat)

/-- A point given as a list, as a function of the variable index. -/
def pointAt (p : List Rat) (i : Nat) : Rat := p.getD i 0

/-- `Σ y_r row_r - form` vanishes off `fixed`, and the resulting bound on the form is at most its value at `x`. -/
def boundOk (rows : List Row) (fixed : List Nat) (x : Nat → Rat) (b : Bound) : Bool :=
  let f := normalize (combine rows b.dual ++ b.form.map fun e => (e.1, -e.2))
  b.dual.all (fun d => decide (0 ≤ d.2)) &&
    f.all (fun e => fixed.contains e.1 || e.2 == 0) &&
    decide (dualBound rows b.dual - eval f x ≤ eval b.form x)

/-- The row holds at the rational point `x`. -/
def holdsAt (r : Row) (x : Nat → Rat) : Bool := decide (eval r.form x ≤ r.bound)

/-- Some alternative of every disjunction holds at `x`. -/
def disjOk (ds : List (List Row)) (x : Nat → Rat) : Bool := ds.all fun d => d.any (holdsAt · x)

/-- A bound proof: multipliers over the rows reached so far (`leaf`), an inconsistency of them (`empty`: the case
is impossible), or a case split over the alternatives of a disjunction (`split`: one child per alternative, each with
that alternative's row added). -/
inductive Proof where
  | leaf (dual : List (Nat × Rat))
  | empty (dual : List (Nat × Rat))
  | split (disj : Nat) (children : List Proof)

/-- `Σ y_r row_r` has zero coefficients off `fixed` and its bound is below its value at `x`: no point of the rows
agrees with `x` on `fixed`. -/
def emptyOk (rows : List Row) (fixed : List Nat) (x : Nat → Rat) (dual : List (Nat × Rat)) : Bool :=
  let f := normalize (combine rows dual)
  dual.all (fun d => decide (0 ≤ d.2)) &&
    f.all (fun e => fixed.contains e.1 || e.2 == 0) &&
    decide (dualBound rows dual - eval f x < 0)

/-- The proof bounds ``form`` by its value at `x` over the points of the rows (grown by the alternatives the
splits chose) that agree with `x` on `fixed`, with ``fuel`` levels of splits. -/
def proofOk (ds : List (List Row)) (x : Nat → Rat) (fixed : List Nat) (form : Form) :
    Nat → List Row → Proof → Bool
  | 0, _, _ => false
  | _ + 1, rows, .leaf dual => boundOk rows fixed x ⟨form, dual⟩
  | _ + 1, rows, .empty dual => emptyOk rows fixed x dual
  | fuel + 1, rows, .split d children =>
    match ds[d]? with
    | none => false
    | some alts => children.length == alts.length &&
        (List.range alts.length).all fun i =>
          match alts[i]?, children[i]? with
          | some a, some c => proofOk ds x fixed form fuel (rows ++ [a]) c
          | _, _ => false

/-- Over the points of `S` that agree with `x*` on the pins and `extra`, `form` is at most its value at `x*`. -/
structure Bnd where
  form : Form
  extra : List Nat
  proof : Proof

/-- A symmetry that lowers `pivot`: a direction (by variable index; missing entries are 0). -/
structure Gauge where
  pivot : Nat
  dir : List Rat

/-- Lowering `pivot` lets `partner` rise: a point of `S` (by variable index; missing entries are 0). -/
structure Tradeoff where
  pivot : Nat
  partner : Nat
  point : List Rat

/-- The uniqueness data of one lexicographic solve. -/
structure Uniqueness where
  lp : Certificate
  disjunctions : List (List Row)
  /-- Per objective, in the engine's order: it is at most its value at `x*` over the points of `S` agreeing with `x*` on
  the pins and the earlier objectives (`x*` is the lexicographic maximum over `S`, whether `S` is the rows alone or a
  union the desiderata make). -/
  lex : List Bnd
  pivots : List Nat
  bounds : List Bnd
  gauge : List Gauge
  tradeoffs : List Tradeoff
  face : List Bound

/-- A point of `n` variables from its non-zero entries `(index, value)` (directions and points have a handful of
non-zero entries among hundreds of variables). -/
def dense (n : Nat) (entries : List (Nat × Rat)) : List Rat :=
  (List.range n).map fun i => (entries.lookup i).getD 0

/-- The bound's proof checks, with the pins and `extra` fixed. -/
def bndOk (u : Uniqueness) (b : Bnd) : Bool :=
  proofOk u.disjunctions u.lp.at (u.lp.pins ++ b.extra) b.form (u.disjunctions.length + 2) u.lp.rows b.proof

/-- The direction keeps every row (`form · d ≤ 0`, exactly `= 0` for a row of two or more variables that is not
`frozen`), moves no pin, no other pivot and none of the tensors the loss reads (`loss`), lowers its pivot and raises some objective (it is compensated), and keeps every alternative of every disjunction
that holds at `x*` (so every nonnegative combination of the directions stays in `S`). -/
def gaugeOk (u : Uniqueness) (g : Gauge) : Bool :=
  (List.range u.lp.rows.length).all (fun i =>
      decide (eval (row u.lp.rows i).form (pointAt g.dir) ≤ 0) &&
      (decide ((row u.lp.rows i).form.length < 2) || u.lp.frozen.contains i ||
        decide (eval (row u.lp.rows i).form (pointAt g.dir) = 0))) &&
    u.lp.pins.all (fun j => pointAt g.dir j == 0) && u.lp.loss.all (fun j => pointAt g.dir j == 0) &&
    u.pivots.all (fun j => j == g.pivot || pointAt g.dir j == 0) &&
    decide (pointAt g.dir g.pivot < 0) &&
    u.lp.order.any (fun i => decide (0 < pointAt g.dir i)) &&
    u.disjunctions.all (fun d => d.all (fun r => !holdsAt r u.lp.at || decide (eval r.form (pointAt g.dir) ≤ 0)))

/-- The point is in `S`, agrees with `x*` on the pins and the other pivots, raises `partner` and lowers `pivot`. -/
def tradeoffOk (u : Uniqueness) (w : Tradeoff) : Bool :=
  u.lp.rows.all (fun r => holdsAt r (pointAt w.point)) && disjOk u.disjunctions (pointAt w.point) &&
    u.lp.pins.all (fun j => pointAt w.point j == u.lp.at j) &&
    u.pivots.all (fun j => j == w.pivot || pointAt w.point j == u.lp.at j) &&
    decide (u.lp.at w.partner < pointAt w.point w.partner) &&
    decide (pointAt w.point w.pivot < u.lp.at w.pivot)

/-- `x*` is the lexicographic maximum over `S`: one bound per objective, in the engine's order, with the pins and the
earlier objectives fixed. -/
def lexOk (u : Uniqueness) : Bool :=
  u.lex.length == u.lp.order.length &&
    (List.range u.lex.length).all fun k =>
      match u.lex[k]?, u.lp.order[k]? with
      | some b, some t => b.form == [(t, 1)] && b.extra == u.lp.order.take k && bndOk u b
      | _, _ => false

/-- The pivots are distinct (each is at its own position). -/
def pivotsOk (u : Uniqueness) : Bool :=
  (List.range u.pivots.length).all fun k => u.pivots.idxOf (u.pivots.getD k 0) == k

/-- `x*` satisfies every row and the desiderata; it is the lexicographic maximum over `S` (`lex`); every bound proves;
every objective has its bound (with no extra fixing, or with the pivots before it fixed: all of them for a non-pivot);
every pivot is moved by a symmetry, has a lower bound too, or is a trade-off; the symmetries and trade-offs check; the
face bounds check. -/
def uniqueOk (u : Uniqueness) : Bool :=
  u.lp.rows.all (holdsAt · u.lp.at) && disjOk u.disjunctions u.lp.at && lexOk u && pivotsOk u &&
    u.bounds.all (bndOk u) &&
    u.lp.order.all (fun t => u.bounds.any (fun b => b.form == [(t, 1)] &&
      (b.extra == [] || b.extra == u.pivots.take (u.pivots.idxOf t)))) &&
    u.pivots.all (fun p => u.lp.order.contains p) &&
    u.pivots.all (fun p => u.gauge.any (·.pivot == p) ||
      u.bounds.any (fun b => b.form == [(p, -1)] && b.extra == u.pivots.take (u.pivots.idxOf p)) ||
      u.tradeoffs.any (·.pivot == p)) &&
    u.gauge.all (gaugeOk u) && u.tradeoffs.all (tradeoffOk u) &&
    u.face.all (boundOk u.lp.rows (u.lp.pins ++ u.lp.order) u.lp.at)

/-- An exponent row `form · x + base · w + reads · t + kappa · κ ≤ 0`: `x` the LP variables, `w` the scaling axes'
weights (a ray), `t` the formal read axes, `κ` the constants the checker does not interpret (an envelope's value on the
ray), read as given. -/
structure FRow where
  form : Form
  base : Form
  reads : Form
  kappa : Form
deriving DecidableEq

/-- `k · f`. -/
def smul (k : Rat) (f : Form) : Form := f.map fun e => (e.1, k * e.2)

/-- `a - k · b`. -/
def FRow.sub (a : FRow) (k : Rat) (b : FRow) : FRow :=
  ⟨a.form ++ smul (-k) b.form, a.base ++ smul (-k) b.base, a.reads ++ smul (-k) b.reads,
    a.kappa ++ smul (-k) b.kappa⟩

/-- `-r`: a piece row `x_m - p` as the case `p - x_m ≤ 0` that the minimum attains. -/
def FRow.neg (r : FRow) : FRow := ⟨smul (-1) r.form, smul (-1) r.base, smul (-1) r.reads, smul (-1) r.kappa⟩

/-- An exact minimum whose pieces read the formal axes: its variable and its piece rows `x_var - p_i` (the variable is
at most every piece and at least one of them). `substituted`: the final solve has no variable for it and reads its
first piece instead. -/
structure Minimum where
  var : Nat
  pieces : List FRow
  substituted : Bool

/-- The formal system (`rows`, `splits`, `minima`) and the final solve's (`solvedRows`, each with the index of its
formal row in `formalRows`, none where it is nonpositive; `solvedSplits`). `bounds`: variables with a formal row
`x_i ≤ 0`. `names` documents the indices (the checker ignores it). -/
structure FixedPoint where
  names : List String
  rows : List FRow
  splits : List (List FRow)
  minima : List Minimum
  bounds : List Nat
  solvedRows : List (FRow × Option Nat)
  solvedSplits : List (List FRow)

/-! ### The checker (exact rational arithmetic; evaluated by the kernel) -/

/-- The total coefficient of variable `i` in `f`. -/
def coeffOn (f : Form) (i : Nat) : Rat := ((f.filter (·.1 == i)).map (·.2)).sum

def FixedPoint.vars (c : FixedPoint) : List Nat := c.minima.map (·.var)

/-- No looser as the reads fall (`t` grows), and no higher where a minimum falls. -/
def tightens (vars : List Nat) (r : FRow) : Bool :=
  r.reads.all (fun e => decide (0 ≤ e.2)) && r.form.all (fun e => !vars.contains e.1 || decide (0 ≤ e.2))

/-- The piece `p = x_m - q` only grows as the reads fall, and reads no other minimum. -/
def grows (vars : List Nat) (m : Minimum) (q : FRow) : Bool :=
  q.reads.all (fun e => decide (e.2 ≤ 0)) && q.form.all (fun e => e.1 == m.var || !vars.contains e.1) &&
    coeffOn q.form m.var == 1

/-- `frozen_reads._monotone`'s sign table. -/
def signsOk (c : FixedPoint) : Bool :=
  decide c.vars.Nodup && c.rows.all (tightens c.vars) && c.splits.all (·.all (tightens c.vars)) &&
    c.minima.all fun m => m.pieces.all (grows c.vars m)

/-- Equal at `t = 0` (`clean` drops cancelled terms). -/
def sameAt0 (a b : FRow) : Bool :=
  let d := a.sub 1 b
  clean d.form == [] && clean d.base == [] && clean d.kappa == []

/-- Nonpositive at `t = 0` on every ray, at every point with `x_i ≤ 0` on `bounds` (`solve.nonpositive`). -/
def nonpositive (bounds : List Nat) (r : FRow) : Bool :=
  (clean r.form).all (fun e => decide (0 ≤ e.2) && bounds.contains e.1) &&
    (clean r.base).all (fun e => decide (e.2 ≤ 0)) && clean r.kappa == []

/-- `r` with each substituted minimum replaced by its first piece. -/
def FixedPoint.substitute (c : FixedPoint) (r : FRow) : FRow :=
  c.minima.foldl (fun acc m => match m.substituted, m.pieces with
    | true, q :: _ => acc.sub (coeffOn r.form m.var) q
    | _, _ => acc) r

def FixedPoint.formalRows (c : FixedPoint) : List FRow := c.rows ++ c.minima.flatMap (·.pieces)

def FixedPoint.formalSplits (c : FixedPoint) : List (List FRow) :=
  c.splits ++ c.minima.map fun m => m.pieces.map FRow.neg

/-- Each bound has its row; a substituted minimum's first piece is its least at `t = 0`; every solved constraint is a
formal one at `t = 0` (or nonpositive). -/
def containsOk (c : FixedPoint) : Bool :=
  c.bounds.all (fun i => c.rows.any fun r => sameAt0 r ⟨[(i, 1)], [], [], []⟩) &&
    c.minima.all (fun m => !m.substituted || match m.pieces with
      | q :: qs => qs.all fun p => nonpositive c.bounds (p.sub 1 q)
      | [] => false) &&
    c.solvedRows.all (fun s => match s.2 with
      | none => nonpositive c.bounds s.1
      | some k => match c.formalRows[k]? with
        | some r => sameAt0 s.1 (c.substitute r)
        | none => false) &&
    c.solvedSplits.all fun d => d.any (nonpositive c.bounds) ||
      c.formalSplits.any fun D => D.all fun a => d.any fun b => sameAt0 b (c.substitute a)

def fixedPointCheck (c : FixedPoint) : Bool := signsOk c && containsOk c

end TensorEngine.Solver
