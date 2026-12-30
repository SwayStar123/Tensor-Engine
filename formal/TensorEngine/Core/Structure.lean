/- Update structure (`assumptions.Structure`, the rules' `structure`): how an optimizer's matrix update acts on a
   layer's input (`rules.update_gains`), decided from its transform's descriptor (`calculus.Transform.descriptor`: the
   fields its structure and step read, bound to the executed optimizer by `Core/OptimBind.lean`). The engine's
   `Transform.structure` is this decision (`tensor_engine/core.py` `structure`), and a certificate's replay reads it
   from the `xf` lines in place of the `st` entry (`Core/Cert.lean`).
   Soundness: `Proofs/Core/Structure.lean`. Lean core only. -/
import TensorEngine.Rules.Fields

namespace TensorEngine.Core.Structure

open TensorEngine.Rules

/-- A rank cap (`calculus._rank_cap`): none (R ≥ every fan), a cap's exponent, or an exact rank (`ExactRank`, whose
    value no structure reads). -/
inductive Cap
  | none
  | mono (e : Exp)
  | exact
deriving DecidableEq, Repr

/-- The cap Θ(1). -/
def Cap.one : Cap := .mono Exp.one

/-- How SGD's momentum M <- mu M + c G feeds its step (`calculus.Momentum`). -/
inductive Momentum
  | heavyBall                                       -- M, c = 1
  | nesterov                                        -- G + mu M, c = 1
  | ema                                             -- M, c = 1 - mu
  | nesterovEma                                     -- mu M + (1 - mu) G, c = 1 - mu
deriving DecidableEq, Repr

/-- The Adam family's second-moment estimator (`calculus.SecondMoment`). -/
inductive Moment
  | entry
  | factored
  | rows
  | columns
  | block
deriving DecidableEq, Repr

/-- A transform's descriptor (`calculus.Transform.descriptor`): the fields its structure and its step read. -/
inductive Desc
  | plain                                           -- SGD with no momentum (`Identity(form=None)`)
  | momentum (form : Momentum)                      -- SGD through a momentum filter (`Identity`)
  | elementwise                                     -- an entrywise sign-like step the core does not execute (`Dual`)
  -- the Adam family and Lion (`Elementwise`): estimator, eps on sqrt(V) (1) or g^2 (2), damped (not Lion), amsgrad
  | normalised (moment : Moment) (power : Nat) (damped amsgrad : Bool)
  | spectral (cap : Cap)                            -- orthogonalised (`Orthogonal`, `Kronecker`, `Dual`'s spectral)
  | rotated (left right : Bool) (spreadLeft spreadRight : Rat) (blocked : Bool) (cap : Cap)    -- SOAP (`Rotated`)
  | balanced (rankOne : Bool) (iterations : Nat)    -- Sinkhorn-balanced (`update_norms.Balanced`)
  | wrapped (inner : Desc)                          -- a step of its own over the inner's (`Wrapper`, `Grafted`)
deriving DecidableEq, Repr

inductive Kind
  | aligned
  | flat
  | sign
deriving DecidableEq, Repr

/-- `assumptions.Structure`'s value. -/
def Kind.str : Kind → String
  | .aligned => "aligned"
  | .flat => "flat"
  | .sign => "sign"

/-- `claims.BALANCED_RANK_ONE_SIGN`'s `sign_iterations`. -/
def signIterations : Nat := 3

/-- SOAP's flat regime: two-sided at a rank other than one (`Rotated._flat`). -/
def rotatedFlat (left right : Bool) (cap : Cap) : Bool := left && right && cap != Cap.one

/-- SOAP in the gradient's own eigenbases (both sides, spread 0), unblocked. -/
def ownEigenbases (left right : Bool) (spreadLeft spreadRight : Rat) (blocked : Bool) : Bool :=
  left && right && spreadLeft == 0 && spreadRight == 0 && !blocked

/-- Normalisations that make a rank-one gradient's balanced step its sign outer product: odd (rows first and last),
    at least `signIterations`. -/
def signOuter (iterations : Nat) : Bool := iterations % 2 == 1 && signIterations ≤ iterations

/-- The structure: SGD aligned (every momentum form is a linear filter of the gradients); an orthogonalised step of
    rank one, SOAP's unit rank-one step (`rotated_rank_one`) and the balanced sign outer product
    (`balanced_rank_one_sign`) aligned; an orthogonalised step of more directions, two-sided SOAP
    off rank one and a rank-one gradient's balanced step of too few normalisations (`balanced_diagonal`) flat; an
    entrywise normalised step and the other SOAP and balanced steps sign-like; a wrapped step the inner's. -/
def Desc.decide : Desc → Kind
  | .plain | .momentum _ => .aligned
  | .elementwise | .normalised .. => .sign
  | .spectral cap => if cap == Cap.one then .aligned else .flat
  | .rotated l r sl sr b cap =>
    if rotatedFlat l r cap then .flat else if ownEigenbases l r sl sr b then .aligned else .sign
  | .balanced rankOne n => if !rankOne then .sign else if signOuter n then .aligned else .flat
  | .wrapped d => d.decide

def bool : String → Except String Bool
  | "1" => pure true
  | "0" => pure false
  | t => throw s!"expected 0 or 1, got '{t}'"

/-- `_` none, `exact` an exact rank, else a cap's mono. -/
def cap (t : String) : Except String Cap :=
  if t == "_" then pure .none else if t == "exact" then pure .exact else Cap.mono <$> Protocol.parseMono t

def rat (t : String) : Except String Rat := (parseRat t).elim (throw s!"bad rational '{t}'") pure

def Momentum.parse : String → Except String Momentum
  | "heavy_ball" => pure .heavyBall
  | "nesterov" => pure .nesterov
  | "ema" => pure .ema
  | "nesterov_ema" => pure .nesterovEma
  | t => throw s!"unknown momentum form '{t}'"

def Moment.parse : String → Except String Moment
  | "entry" => pure .entry
  | "factored" => pure .factored
  | "rows" => pure .rows
  | "columns" => pure .columns
  | "block" => pure .block
  | t => throw s!"unknown second moment '{t}'"

/-- A descriptor's tokens: `plain`, `momentum <form>`, `elementwise`, `normalised <moment> <power> <damped>
    <amsgrad>`, `spectral <cap>`, `rotated <left> <right> <spread left> <spread right> <blocked> <cap>`, `balanced
    <rank one> <iterations>` or `wrapped <descriptor>`. -/
def Desc.parse : List String → Except String Desc
  | ["plain"] => pure .plain
  | ["momentum", f] => .momentum <$> Momentum.parse f
  | ["elementwise"] => pure .elementwise
  | ["normalised", m, p, d, a] => do
    let some power := p.toNat? | throw s!"bad eps power '{p}'"
    pure (.normalised (← Moment.parse m) power (← bool d) (← bool a))
  | ["spectral", c] => .spectral <$> cap c
  | ["rotated", l, r, sl, sr, b, c] => do
    pure (.rotated (← bool l) (← bool r) (← rat sl) (← rat sr) (← bool b) (← cap c))
  | ["balanced", one, n] => do
    let some iterations := n.toNat? | throw s!"bad iteration count '{n}'"
    pure (.balanced (← bool one) iterations)
  | "wrapped" :: ts => .wrapped <$> Desc.parse ts
  | ts => throw s!"bad transform descriptor {ts}"

end TensorEngine.Core.Structure
