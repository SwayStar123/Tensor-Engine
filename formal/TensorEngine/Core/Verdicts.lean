/- Per-objective verdicts of one lexicographic solve, decided by the verified core from certificates the engine finds
   (`uniqueness.verdicts`). The sound kinds only: a stage dual's sign is no verdict (a coefficient whose dual is clean
   can still move under another order; findings 2026-12-25). Every kind is a claim over S (the relaxation the solve's
   rows and desiderata make) with the solve's pins fixed at x*'s values.

   * `free`: x* dominates S on the objectives with the coordinates `R` replaced by x*'s (`dominatedOk`), so every
     strictly monotone criterion's maximiser, and every priority order's lexicographic maximum, takes x*'s value on each
     objective of `R`, and x* is S's greatest point on `R`'s objectives. `greatest` where `R` is closed too (no row or
     alternative couples it to the rest: S is a product over `R` and the rest).
   * `max`: at its maximum over S with only the pins fixed (a bound with no extra fixing, proved on every leaf).
   * `dependent`: another priority order's lexicographic maximum over S cut by the term splits (`Verdicts.exact`) gives
     it another value (`secondOk`); x* completed is in that set too. The exact set lies inside it, and the engine sends
     only second points its exact check passes (`uniqueness.exact_at`, trusted): each is then the order's maximum over
     the exact set.
   * `exchange`: two rows of the solve hold it at its shipped value (an exchange's midpoint); `symmetric`: two rows tie
     it to another variable (an automorphism's symmetric point). Both are order choices the engine made; the other
     verdicts are about the S that holds those rows, i.e. against the shipped point.

   Soundness: `Proofs/Solver/Verdicts.lean`. -/
import TensorEngine.Core.Solver

namespace TensorEngine.Solver

/-- Another priority order's lexicographic maximum: its point and one bound per position (proved at the point, over S
with the exact splits). -/
structure Second where
  order : List Nat
  point : List Rat
  lex : List Bnd

/-- An objective two rows pin at its value (row indices). -/
structure Pinned where
  var : Nat
  upper : Nat
  lower : Nat

/-- An objective two rows tie to another variable: `var - other ≤ 0` and `other - var ≤ 0` (row indices). -/
structure Tie where
  var : Nat
  other : Nat
  upper : Nat
  lower : Nat

structure Verdicts where
  replaced : List (List Nat) := []
  exact : List (List Row) := []
  completed : List Rat := []
  seconds : List Second := []
  pinned : List Pinned := []
  ties : List Tie := []

/-- `i` is at its maximum over S with only the pins fixed (`uniqueOk` checks the bound). -/
def atMax (u : Uniqueness) (i : Nat) : Bool := u.bounds.any fun b => b.form == [(i, 1)] && b.extra == []

/-- The form reads only `R` and the pins. -/
def internal (u : Uniqueness) (R : List Nat) (f : Form) : Bool :=
  f.all fun e => e.2 == 0 || R.contains e.1 || u.lp.pins.contains e.1

/-- Raising `R` to x*'s values cannot raise the form: every entry on `R` is negative on a variable at its maximum. -/
def safe (u : Uniqueness) (R : List Nat) (f : Form) : Bool :=
  f.all fun e => !R.contains e.1 || e.2 == 0 || (decide (e.2 < 0) && atMax u e.1)

/-- Every point of S, its `R` coordinates replaced by x*'s, stays in S, and every objective of `R` is at its maximum:
the replaced point dominates it on the objectives. -/
def dominatedOk (u : Uniqueness) (R : List Nat) : Bool :=
  u.lp.rows.all (fun r => internal u R r.form || safe u R r.form) &&
    u.disjunctions.all (fun d => d.any (fun r => internal u R r.form && holdsAt r u.lp.at) ||
      d.all (fun r => safe u R r.form)) &&
    R.all fun i => !u.lp.order.contains i || atMax u i

/-- The form reads nothing of `R`. -/
def avoids (R : List Nat) (f : Form) : Bool := f.all fun e => e.2 == 0 || !R.contains e.1

/-- No row or desideratum couples `R` to the other variables (the pins aside): S is a product over `R` and the rest. -/
def closedOk (u : Uniqueness) (R : List Nat) : Bool :=
  u.lp.rows.all (fun r => internal u R r.form || avoids R r.form) &&
    u.disjunctions.all fun d => d.all (fun r => internal u R r.form) || d.all (fun r => avoids R r.form)

/-- S with the exact splits. -/
def Verdicts.exactS (u : Uniqueness) (v : Verdicts) : Uniqueness :=
  { u with disjunctions := u.disjunctions ++ v.exact }

/-- `q` is a point of the exact set agreeing with x* on the pins and `agree`. -/
def exactAt (u : Uniqueness) (v : Verdicts) (q : Nat → Rat) (agree : List Nat) : Bool :=
  u.lp.rows.all (holdsAt · q) && disjOk (u.disjunctions ++ v.exact) q &&
    (u.lp.pins ++ agree).all fun j => q j == u.lp.at j

/-- The point is the lexicographic maximum over the exact set of an order of the same objectives. -/
def secondOk (u : Uniqueness) (v : Verdicts) (s : Second) : Bool :=
  let ds := u.disjunctions ++ v.exact
  exactAt u v (pointAt s.point) [] && s.order.isPerm u.lp.order && s.lex.length == s.order.length &&
    (List.range s.lex.length).all fun k =>
      match s.lex[k]?, s.order[k]? with
      | some b, some t => b.form == [(t, 1)] && b.extra == s.order.take k &&
          proofOk ds (pointAt s.point) (u.lp.pins ++ b.extra) b.form (ds.length + 2) u.lp.rows b.proof
      | _, _ => false

/-- The two rows read `var ≤ x*_var` and `-var ≤ -x*_var`. -/
def pinnedOk (u : Uniqueness) (p : Pinned) : Bool :=
  u.lp.order.contains p.var && decide (p.upper < u.lp.rows.length) && decide (p.lower < u.lp.rows.length) &&
    row u.lp.rows p.upper == ⟨[(p.var, 1)], u.lp.at p.var⟩ &&
    row u.lp.rows p.lower == ⟨[(p.var, -1)], -u.lp.at p.var⟩

/-- The two rows read `var - other ≤ 0` and `other - var ≤ 0`. -/
def tieOk (u : Uniqueness) (p : Tie) : Bool :=
  u.lp.order.contains p.var && p.var != p.other && decide (p.upper < u.lp.rows.length) &&
    decide (p.lower < u.lp.rows.length) && sameRow (row u.lp.rows p.upper) ⟨[(p.var, 1), (p.other, -1)], 0⟩ &&
    sameRow (row u.lp.rows p.lower) ⟨[(p.other, 1), (p.var, -1)], 0⟩

def verdictsOk (u : Uniqueness) (v : Verdicts) : Bool :=
  v.replaced.all (dominatedOk u) && v.pinned.all (pinnedOk u) && v.ties.all (tieOk u) &&
    (v.seconds.isEmpty || exactAt u v (pointAt v.completed) u.lp.order && v.seconds.all (secondOk u v))

inductive Kind where
  | exchange | symmetric | greatest | free | dependent | max | open
deriving BEq, DecidableEq, Repr

def Kind.name : Kind → String
  | .exchange => "exchange" | .symmetric => "symmetric" | .greatest => "greatest" | .free => "free"
  | .dependent => "dependent" | .max => "max" | .open => "open"

/-- One objective's verdict, in this precedence (the data checked by `verdictsOk`). -/
def kindOf (u : Uniqueness) (v : Verdicts) (t : Nat) : Kind :=
  if v.pinned.any (·.var == t) then .exchange
  else if v.ties.any (·.var == t) then .symmetric
  else if v.replaced.any (fun R => R.contains t && closedOk u R) then .greatest
  else if v.replaced.any (·.contains t) then .free
  else if v.seconds.any (fun s => pointAt s.point t != u.lp.at t) then .dependent
  else if atMax u t then .max
  else .open

def kinds (u : Uniqueness) (v : Verdicts) : List Kind := u.lp.order.map (kindOf u v)

end TensorEngine.Solver
