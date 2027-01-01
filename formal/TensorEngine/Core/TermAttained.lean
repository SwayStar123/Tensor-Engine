/- Per-term attainment of a rule call's terms (`tensor_engine.solve`'s attained re-run keeps the attained ones): a term,
   as the engine attributes it (`attainment.Attributed`: its role and, per factor, the claims it is read from, a direct
   term's as `passthrough`), is attained where it has a factor and each factor has a claim reached at the term's own
   role (`reached`): some variant of the op lists a row of the claim there and every variant listing one has a row
   the table attains, its structural conditions met and none of its premises decided failing. Each term is decided on
   its own claims, not on the roles other terms of the call leave unattained; a direct term on the table's passthrough
   rows, as the certificate checker reads it (`Core/Attained.lean`, `directPremises`). A claim is read per role,
   whatever its term index (as that checker's `attainment` reads it): a row of one term of a claim at a role attains
   the others there. Trusted: the table (`Generated/Readings.lean`), the engine's attribution and the caller's
   structural conditions met and premises failing. `Proofs/Core/TermAttained.lean` characterizes the reply. -/
import TensorEngine.Core.ScaleCodec
import TensorEngine.Generated.Readings

namespace TensorEngine.Core.TermAttained

open TensorEngine.Core.Protocol

/-- The table variants an op of `kind` with function `fn` reads under: those whose name starts with `fn` for a kind
    with variants, else `""`. -/
def variantsOf (kind fn : String) : List String :=
  if Generated.variantKinds.contains kind then
    ((Generated.readings.filter fun r => r.kind == kind && (r.variant.splitOn " (").head? == some fn).map
      (·.variant)).eraseDups
  else [""]

/-- Where a call's terms are read: the op's kind, the rule's direction, the op's variants, the structural conditions
    it meets and the premises decided failing there. -/
structure Site where
  kind : String
  direction : String
  variants : List String
  meets : List String
  fails : List String

/-- A term as the engine attributes it: its role (result slot included, variant left out) and per factor its claims,
    any one of which gives it. -/
structure Term where
  role : String
  factors : List (List String)

/-- `r` is a row of claim `claim` at `role` in variant `v` of the site's kind and direction. -/
def Site.lists (s : Site) (claim role v : String) (r : Generated.Reading) : Bool :=
  r.kind == s.kind && r.direction == s.direction && r.claim == claim && r.role == role && r.variant == v

/-- `r` is attained at the site: attained in the table, its structural conditions met, none of its premises failing. -/
def Site.grants (s : Site) (r : Generated.Reading) : Bool :=
  r.attained && r.structural.all s.meets.contains && !r.premises.any s.fails.contains

/-- Claim `claim` is reached at `role`: some variant lists a row of it there, and each variant that does has one the
    site grants. -/
def reached (s : Site) (claim role : String) : Bool :=
  let listed := s.variants.filter fun v => Generated.readings.any (s.lists claim role v)
  !listed.isEmpty && listed.all fun v => Generated.readings.any fun r => s.lists claim role v r && s.grants r

/-- `t` has a factor, and each has a claim reached at `t`'s role. -/
def attained (s : Site) (t : Term) : Bool :=
  !t.factors.isEmpty && t.factors.all fun cs => cs.any fun c => reached s c t.role

def names : Parser (List String) := boundedList ScaleCodec.name

def term : Parser Term := do
  let role ← ScaleCodec.name
  pure { role, factors := ← boundedList names }

/-- `attained <kind> <direction> <fn> <meets> <fails> <terms>`, each list its count then its items, a term its role
    then its factors, each factor its claims; names `%XX`-escaped (`ScaleCodec.name`). The reply: `1` or `0` per
    term. -/
def run : Parser String := do
  let kind ← ScaleCodec.name
  let direction ← ScaleCodec.name
  let fn ← ScaleCodec.name
  let site : Site := { kind, direction, variants := variantsOf kind fn, meets := ← names, fails := ← names }
  let terms ← boundedList term
  if !(← get).isEmpty then throw "trailing input"
  pure (" ".intercalate (terms.map fun t => if attained site t then "1" else "0"))

end TensorEngine.Core.TermAttained
