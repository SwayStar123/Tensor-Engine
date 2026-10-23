/- Rational numbers from their decimal strings (`rules._effective_count` reads a `how` such as `"1/2"`).
   Structural, so the kernel evaluates it. Lean core only. -/

namespace TensorEngine.Rules

/-- Digits to a natural number (`none`: empty or a non-digit); structural, so the kernel evaluates it. -/
def parseNatChars : List Char → Option Nat
  | [] => none
  | cs => cs.foldl (fun acc c => acc.bind fun n =>
      if c.isDigit then some (10 * n + (c.toNat - '0'.toNat)) else none) (some 0)

def parseIntChars : List Char → Option Int
  | '-' :: cs => (parseNatChars cs).map fun n => -(n : Int)
  | cs => (parseNatChars cs).map fun n => (n : Int)

/-- Split at the first '/'. -/
def splitSlash : List Char → List Char × Option (List Char)
  | [] => ([], none)
  | '/' :: cs => ([], some cs)
  | c :: cs => let (a, b) := splitSlash cs; (c :: a, b)

/-- `Fraction(s)` for the coherence strings ("1/2", "1", "-3"): an optional '-', digits, optionally '/' and
    nonzero digits (structural recursion over the characters). -/
def parseRat (s : String) : Option Rat :=
  match splitSlash s.toList with
  | (n, none) => (parseIntChars n).map fun n => (n : Rat)
  | (n, some d) => match parseIntChars n, parseNatChars d with
    | some n, some d => if d == 0 then none else some (mkRat n d)
    | _, _ => none

end TensorEngine.Rules
