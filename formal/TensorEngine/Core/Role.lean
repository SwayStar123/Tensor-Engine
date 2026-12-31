/- An attainment role: the product a term of a rule's value is, over the op's operands and scales
   (`Core/Attained.lean`'s `directRoutes` builds them from a rule, `Generated/Readings.lean` lists the table's). Its
   factors are a multiset: two roles are the same when they have the same channel, slot and factors, in any order
   (`Proofs/Core/Attained.lean`). Lean core only. -/

namespace TensorEngine.Core

/-- An operand as the attainment table names it (`attainment.operand_names`): an input by its slot, else by position. -/
inductive Operand
  | slot (name : String)
  | pos (i : Nat)
  deriving DecidableEq, Repr

/-- A factor of a role, over operands named by `α`: an operand's value, change or copy deviation, the output gradient,
    the op's factor, its parameter's scales, a gain helper's value, a profile, or `unknown` (a term with no role: it
    matches no row). -/
inductive Atom (α : Type)
  | input (o : α)
  | change (o : α)
  | dev (o : α)
  | grad
  | factor
  | mu
  | sigma
  | grown
  | gain
  | profile
  | unknown
  deriving DecidableEq, Repr

/-- A term's role: the channel it is emitted to (`none`: the result), the input whose gradient it is (backward), and its
    factors, each an atom with its power. No factor: the unit. -/
structure Role (α : Type) where
  channel : Option String := none
  slot : Option α := none
  factors : List (Atom α × Rat) := []

/-- How a table row is attained: a direct term (a passthrough: its own value, no claim to credit), from below by a
    claim (the row's own exact claim, or the lower or conditional claim the table names), or not (an upper bound
    only). -/
inductive Attain
  | direct
  | lower (claim : String)
  | upper
  deriving DecidableEq, Repr

namespace Atom

def resolve {α β : Type} (f : α → Option β) : Atom α → Option (Atom β)
  | input o => (f o).map input
  | change o => (f o).map change
  | dev o => (f o).map dev
  | grad => some grad
  | factor => some factor
  | mu => some mu
  | sigma => some sigma
  | grown => some grown
  | gain => some gain
  | profile => some profile
  | unknown => some unknown

/-- `positivity.render_role`'s name of the atom. -/
def render {α : Type} (name : α → String) : Atom α → String
  | input o => "x" ++ name o
  | change o => "dx" ++ name o
  | dev o => "dev" ++ name o
  | grad => "g"
  | factor => "factor"
  | mu => "mu"
  | sigma => "sigma"
  | grown => "grown"
  | gain => "gain"
  | profile => "profile"
  | unknown => "?"

end Atom

namespace Role

variable {α : Type} [DecidableEq α]

def of (a : Atom α) : Role α := { factors := [(a, 1)] }

/-- The role of a term with no role name. -/
def unknown : Role α := of .unknown

/-- No factor is `unknown`. -/
def known (r : Role α) : Bool := r.factors.all (·.1 != .unknown)

/-- The same channel, slot and factors as a multiset. -/
def same (r s : Role α) : Bool := r.channel == s.channel && r.slot == s.slot && r.factors.isPerm s.factors

instance : BEq (Role α) := ⟨same⟩

/-- A product's role: the factors of both; one channel or slot each side claims differently is `unknown`. -/
def join (x y : Role α) : Role α :=
  let clash := x.channel.isSome && y.channel.isSome || x.slot.isSome && y.slot.isSome
  { channel := x.channel <|> y.channel, slot := x.slot <|> y.slot,
    factors := x.factors ++ y.factors ++ if clash then [(.unknown, 1)] else [] }

/-- `r` emitted to channel `ch` (an emitted role again: `unknown`). -/
def sentTo (ch : String) (r : Role α) : Role α :=
  { r with channel := some ch, factors := r.factors ++ if r.channel.isSome then [(.unknown, 1)] else [] }

/-- A known `r` of `whole`'s channel and slot, each of its factors among `whole`'s, as often. -/
def within (r whole : Role α) : Bool :=
  r.known && r.channel == whole.channel && r.slot == whole.slot &&
    r.factors.all fun f => r.factors.count f ≤ whole.factors.count f

/-- `r` is known and the same as one of `rs`. -/
def among (r : Role α) (rs : List (Role α)) : Bool := r.known && rs.any r.same

/-- `r` with its operands renamed by `f` (`none`: one has no name). -/
def resolve {β : Type} (f : α → Option β) (r : Role α) : Option (Role β) := do
  let slot ← match r.slot with
    | none => pure none
    | some o => some <$> f o
  let factors ← r.factors.mapM fun (a, p) => (a.resolve f).map (·, p)
  pure { channel := r.channel, slot, factors }

/-- `positivity.render_role`'s text of one factor, its `+` left out for the first. -/
def factorText (name : α → String) (first : Bool) : Atom α × Rat → String
  | (a, p) =>
    let n := a.render name
    let plus := if first then "" else "+"
    if p == 1 then plus ++ n else if p == -1 then "-" ++ n else (if 0 ≤ p then plus else "") ++ s!"{p}*{n}"

/-- `positivity.render_role`'s text, after its slot (`in<name>: `) and channel (`emit <channel>: `). -/
def render (name : α → String) (r : Role α) : String :=
  let body := match r.factors with
    | [] => "1"
    | f :: fs => factorText name true f ++ String.join (fs.map (factorText name false))
  (r.slot.elim "" fun o => s!"in{name o}: ") ++ (r.channel.elim "" fun ch => s!"emit {ch}: ") ++ body

end Role

def Operand.render : Operand → String
  | .slot s => "_" ++ s
  | .pos i => toString i

end TensorEngine.Core
