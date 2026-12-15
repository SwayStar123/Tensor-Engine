/- The text functions the verified core parses with, structural over `List Char` so the kernel evaluates them (Lean's
   `String.splitOn`, `toNat?`, `toInt?` and `contains` do not reduce in it). Lean core only. -/
import TensorEngine.Rules.Parse

namespace TensorEngine.Text

open TensorEngine.Rules

/-- `cs` cut after each occurrence of the separator whose reverse is `rev` (nonempty), left to right; `cur` holds the
    current piece reversed. -/
def cut (rev : List Char) : List Char → List Char → List (List Char)
  | [], cur => [cur.reverse]
  | c :: cs, cur =>
    if rev.isPrefixOf (c :: cur) then ((c :: cur).drop rev.length).reverse :: cut rev cs []
    else cut rev cs (c :: cur)

/-- `s.splitOn sep`: the pieces between the occurrences of `sep` (`[s]` for an empty `sep`). -/
def splitOn (s sep : String) : List String :=
  if sep.isEmpty then [s] else (cut sep.toList.reverse s.toList []).map String.ofList

def toNat? (s : String) : Option Nat := parseNatChars s.toList

def toInt? (s : String) : Option Int := parseIntChars s.toList

def contains (s : String) (c : Char) : Bool := s.toList.contains c

end TensorEngine.Text
