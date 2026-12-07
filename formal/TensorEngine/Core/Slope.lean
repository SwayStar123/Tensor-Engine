/- The verified core's whole-row slope decision (P442; Lean core only, so it compiles into the core library).

   A measured row is a sum of terms. `certify` reads which sides of its finite-window log-log slope the terms
   certify: both, at the least and greatest term exponent, when every term has a derived exponent and either all
   share one exponent or the caller certifies the energy cross terms between different exponents nonnegative (a
   complete nonnegative power expansion of the row's square); else neither, naming the first term without a law, an
   empty row, or the unsigned cross terms. `judgeLower` / `judgeUpper` give one side's verdict on a measured slope's
   enclosure at a tolerance and an error bound. `reply` is `certify`'s request (`tensor_engine.core.certify`); the
   core's dispatcher routes the op `certify` to it. Soundness: `Proofs/Core/Slope.lean`; the parser is not proved. -/

namespace TensorEngine.Core.Slope

/-- One side of a row's slope: a certified bound, or why none. -/
inductive Side where
  | bound (value : Rat)
  | missing (term : Nat)    -- the first term without a derived exponent
  | empty                   -- no term: a structural zero has no slope
  | signs                   -- terms of different exponents whose energy cross terms are not certified nonnegative
  deriving Repr, DecidableEq

/-- The least of `a` and `es`. -/
def least (a : Rat) : List Rat → Rat
  | [] => a
  | e :: es => least (if e < a then e else a) es

/-- The greatest of `a` and `es`. -/
def greatest (a : Rat) : List Rat → Rat
  | [] => a
  | e :: es => greatest (if a < e then e else a) es

/-- The index of the first term without an exponent, counting from `i`. -/
def firstMissing : List (Option Rat) → Nat → Option Nat
  | [], _ => none
  | none :: _, i => some i
  | some _ :: ts, i => firstMissing ts (i + 1)

/-- (lower, upper) of a row whose terms have exponents `ts` (none: not derived); `nonneg`: the caller certifies every
    energy cross term between terms of different exponents nonnegative and width-fixed. -/
def certify (ts : List (Option Rat)) (nonneg : Bool) : Side × Side :=
  match firstMissing ts 0 with
  | some i => (.missing i, .missing i)
  | none =>
    match ts.filterMap id with
    | [] => (.empty, .empty)
    | e :: es =>
      if nonneg || es.all (· == e) then (.bound (least e es), .bound (greatest e es)) else (.signs, .signs)

/-- One side's verdict on a measured slope. -/
inductive Verdict where
  | open (side : Side)      -- no certified bound on this side
  | rejects
  | unresolved              -- the enclosure straddles the threshold
  | noRejection
  deriving Repr, DecidableEq

/-- The lower side's verdict on a slope enclosed in `[lo, hi]`, at tolerance `tol` and error bound `err`. -/
def judgeLower (s : Side) (lo hi tol err : Rat) : Verdict :=
  match s with
  | .bound L => if hi < L - tol - err then .rejects else if L - tol - err ≤ lo then .noRejection else .unresolved
  | s => .open s

/-- The upper side's verdict, as `judgeLower`. -/
def judgeUpper (s : Side) (lo hi tol err : Rat) : Verdict :=
  match s with
  | .bound U => if U + tol + err < lo then .rejects else if hi ≤ U + tol + err then .noRejection else .unresolved
  | s => .open s

def sideText : Side → String
  | .bound v => s!"bound {v.num} {v.den}"
  | .missing i => s!"missing {i}"
  | .empty => "empty"
  | .signs => "signs"

/-- One exponent's tokens: `none`, or `<num> <den>` with `den > 0`. -/
def exponent : List String → Except String (Option Rat × List String)
  | "none" :: rest => .ok (none, rest)
  | n :: d :: rest =>
    match n.toInt?, d.toNat? with
    | some n, some (d + 1) => .ok (some ((n : Rat) / ((d + 1 : Nat) : Rat)), rest)
    | _, _ => .error s!"expected an exponent, got '{n} {d}'"
  | _ => .error "unexpected end of input"

def exponents : Nat → List String → Except String (List (Option Rat) × List String)
  | 0, rest => .ok ([], rest)
  | k + 1, rest => do
    let (e, rest) ← exponent rest
    let (es, rest) ← exponents k rest
    pure (e :: es, rest)

/-- `certify`'s request after its op name: `<n>`, `n` exponents, then `0` / `1` for `nonneg`; the reply is the two
    sides (`sideText`). -/
def reply : List String → Except String String
  | [] => .error "unexpected end of input"
  | n :: rest =>
    match n.toNat? with
    | none => .error s!"expected a term count, got '{n}'"
    | some k => do
      let (ts, rest) ← exponents k rest
      let nonneg ← match rest with
        | ["0"] => pure false
        | ["1"] => pure true
        | _ => throw "expected one flag, 0 or 1, after the exponents"
      let (lower, upper) := certify ts nonneg
      pure s!"{sideText lower} {sideText upper}"

end TensorEngine.Core.Slope
