/- The Mehler tail op's protocol (`Core/Queries.lean` dispatches `mehler` here; `Core/Mehler.lean` checks).

   `mehler <ρ> <na> (<lo> <hi>)… <nm> (<lo> <hi>)… <nc> (<up> <K> <r> <nj> <c_0> … <c_(nj-1)>)…`, each rational as
   `<num> <den>`: the interval coefficients a_k (k < na), the interval totals M_j (j < nm), and `nc` certificates
   (`up` 1 above, 0 below; cutoff K; tail order r; coefficients c_j of φ in the falling factorials k^(j)). Answers
   `<lo_num> <lo_den> <hi_num> <hi_den>`: an enclosure of Σ_k a_k ρ^k (`sound`). Numbers are read in decimal or `0x`
   uppercase hex and written in hex, which has no conversion limit in Python. -/
import TensorEngine.Core.Mehler
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.MehlerApi

open TensorEngine.Core.Protocol TensorEngine.Core.Mehler

def interval : Parser (Rat × Rat) := do pure (← rat, ← rat)

def cert : Parser Cert := do
  let up ← flag
  let cutoff ← nat
  let order ← nat
  pure ⟨up, cutoff, order, ← boundedList rat⟩

/-- `n` as `w` uppercase hex digits, split in halves so that a large operand costs a few shifts, not a division per
    digit. -/
def digits (n w : Nat) : String :=
  if w ≤ 8 then
    let s := (String.ofList (Nat.toDigits 16 n)).toUpper
    "".pushn '0' (w - s.length) ++ s
  else digits (n >>> (4 * (w / 2))) (w - w / 2) ++ digits (n &&& ((1 <<< (4 * (w / 2))) - 1)) (w / 2)
termination_by w
decreasing_by all_goals omega

def showInt (n : Int) : String :=
  (if n < 0 then "-0x" else "0x") ++ digits n.natAbs (n.natAbs.log2 / 4 + 1)

def showRat (q : Rat) : String := s!"{showInt q.num} {showInt q.den}"

def run : Parser String := do
  let op ← token
  if op != "mehler" then throw s!"unknown op '{op}'"
  let ρ ← rat
  let as ← boundedList interval
  let ms ← boundedList interval
  let certs ← boundedList cert
  if !(← get).isEmpty then throw "trailing input"
  let (lo, hi) ← answer ρ as ms certs
  pure s!"{showRat lo} {showRat hi}"

end TensorEngine.Core.MehlerApi
