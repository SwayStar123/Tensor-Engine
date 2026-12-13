/- time.clock <mono> gives the gap class and max(gap, 1/K), or why not.
   time.filter <mono> <mono> <base> <heads> <tails> gives Filter.Report, with refusals tagged by cause.
   Monomials use ScaleCodec. Base: two rationals or _. Heads: list of gap functions; tails: list of pairs
   (coefficient, ratio). Each function is two polynomials, each a list of (degree, degree, rational).
   Lists start with their length.
   time.stepbound <g1> <g2> <numerator filter> <denominator filter> gives `bounded <c>`, `unsupported <k>`,
   `growing <r> <rho>`, `undecided` (rationals as `<num> <den>`), or `pole` where a function has no value at the gaps. -/
import TensorEngine.Core.ScaleCodec
import TensorEngine.Core.StepBound
import TensorEngine.Core.TimeFilter

namespace TensorEngine.Core.TimeFilterApi

open TensorEngine.Rules TensorEngine.Core.Protocol TensorEngine.Core.ScaleCodec TensorEngine.Core.Time

def clock : Parser Order := do
  let m ← mono
  if m.any fun (a, _) => a != "batch" && a != "tokens" then throw "a clock may scale only with batch and tokens"
  let s := Exp.get m "tokens"
  return ⟨Exp.get m "batch" + s, s⟩

def showOrder (x : Order) : String :=
  showMono (Exp.normalize [("batch", x.batch - x.steps), ("tokens", x.steps)])

def poly : Parser Poly := do repeatP (do return ((← nat, ← nat), ← rat)) (← nat)

def gaps : Parser Gaps := do return ⟨← poly, ← poly⟩

def intersection (x y : Order) : String :=
  s!"{showOrder x} {showOrder y} {Exp.ratToString (x.meeting y)}"

def refusal : Refusal → String
  | .crossing x y => "crossing " ++ intersection x y
  | .growing i => s!"growing {i}"
  | .pole => "pole"
  | .ratio j => s!"ratio {j}"
  | .cancels x => s!"cancels {showOrder x}"
  | .empty => "empty"

def showResult {α : Type} (write : α → String) : Except Refusal α → String
  | .ok x => "ok " ++ write x
  | .error e => refusal e

def showLead (x : Lead) : String :=
  let sign := match x.sign with
    | .pos => "pos"
    | .neg => "neg"
    | .nonneg => "nonneg"
    | .unknown => "unknown"
  s!"{sign} {showOrder x.order}"

def showFlag (x : Option Bool) : String := (x.map toString).getD "_"

def showReport (r : Filter.Report) : String :=
  let ratio := showResult (fun o => s!"{showOrder o} {o.le .zero}") r.ratio
  " ".intercalate ([showResult showLead r.total, ratio, showFlag r.nonneg, showResult toString r.carried,
    toString r.moves.length] ++ r.moves.map showFlag)

def filter : Parser Filter := do
  let heads ← repeatP gaps (← nat)
  if heads.isEmpty then throw "a filter needs a leading tap"
  let tails ← repeatP (do return (← gaps, ← gaps)) (← nat)
  return ⟨heads, tails⟩

def run : Parser String := do
  let first ← clock
  let second ← clock
  let base ← match ← get with
    | "_" :: ts => do
      set ts
      pure none
    | _ => do pure (some (← rat, ← rat))
  return showResult showReport (Filter.report ⟨first, second, base⟩ (← filter))

def showRat (q : Rat) : String := s!"{q.num} {q.den}"

def showStep : StepBound → String
  | .bounded c => "bounded " ++ showRat c
  | .unsupported k => s!"unsupported {k}"
  | .growing r rho => s!"growing {showRat r} {showRat rho}"
  | .undecided => "undecided"

def stepBound : Parser String := do
  let g := (← rat, ← rat)
  let a ← filter
  let b ← filter
  match a.atBase g, b.atBase g with
  | some a, some b => return showStep (Time.stepBound a b)
  | _, _ => return "pole"

def classify : Parser String := do
  let x ← clock
  match Time.classify x with
  | .growing => return "growing"
  | .crossing => return refusal (.crossing x .horizon)
  | .batch => return "batch " ++ intersection x .horizon
  | .read kind o =>
    let name := match kind with
      | .fixed => "fixed"
      | .fast => "fast"
      | .slow => "slow"
      | .beyond => "beyond"
    return s!"{name} {showOrder o}"

end TensorEngine.Core.TimeFilterApi
